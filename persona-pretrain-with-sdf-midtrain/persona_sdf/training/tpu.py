"""Kaggle TPU continuation continuing the saved CUDA LoRA trajectory.

BF16 computation, FP32 adapters/Adam state, unchanged global token-mean loss.
Fixed padded shapes avoid CUDA worker's dynamic boolean-indexed logits on XLA.
No weights are downloaded on the local machine. See tpu/README.md.
"""
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import time

from persona_sdf.training.lora import CONFIG, batch_plan, promote_checkpoint, write_json

BUCKETS = (512, 2048)


def fixed_batch(rows, width, micro_batch=2):
    """CPU collation; masked dummy rows have no contribution to the loss."""
    import torch
    assert len(rows) <= micro_batch
    ids = torch.full((micro_batch, width), 2, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    lengths = torch.ones(micro_batch, dtype=torch.long)
    for i, row in enumerate(rows):
        n = len(row['input_ids'])
        assert n <= width, 'Never truncate a training example'
        ids[i, :n] = torch.tensor(row['input_ids'])
        labels[i, :n] = torch.tensor(row['labels'])
        lengths[i] = n
    # Make the model input length itself a power of two. The extra final logit is
    # always ignored, including the final non-supervised template newline.
    targets = torch.cat([labels[:, 1:], torch.full((micro_batch, 1), -100)], dim=1)
    positions = torch.arange(width)
    allowed = (positions[None, :] <= positions[:, None])[None, None, :, :]
    allowed = allowed & (positions[None, None, None, :] < lengths[:, None, None, None])
    mask = torch.zeros((micro_batch, 1, width, width), dtype=torch.bfloat16)
    mask.masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)
    return dict(input_ids=ids, attention_mask=mask, targets=targets,
                position_ids=positions[None, :].expand(micro_batch, -1), cache_position=positions)


def fixed_response_model(peft_model, checkpoint_fn=None):
    import torch
    import torch.nn.functional as F

    class FixedResponseLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.peft_model = peft_model

        def head_loss(self, hidden, targets):
            logits = self.peft_model.get_base_model().lm_head(hidden).float()
            banned = (torch.arange(logits.shape[-1], device=logits.device) >= 49153) & (
                torch.arange(logits.shape[-1], device=logits.device) < 49188)
            logits = logits.masked_fill(banned, float('-inf'))
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                   ignore_index=-100, reduction='sum')

        def forward(self, input_ids, attention_mask, targets, position_ids, cache_position):
            hidden = self.peft_model.get_base_model().model(input_ids=input_ids,
                attention_mask=attention_mask, position_ids=position_ids,
                cache_position=cache_position, use_cache=False).last_hidden_state
            # Checkpoint head chunks so the 49k-way logits aren't all retained.
            losses = []
            for offset in range(0, hidden.shape[1], 128):
                args = (hidden[:, offset:offset+128], targets[:, offset:offset+128])
                losses.append(self.head_loss(*args) if checkpoint_fn is None else
                              checkpoint_fn(self.head_loss, *args))
            return torch.stack(losses).sum()
    return FixedResponseLoss()


def worker(index):
    import torch
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla.debug.metrics as met
    from torch_xla.utils.checkpoint import checkpoint
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    torch.set_num_threads(2)
    device = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    assert world == 8, f'Expected 8 TPU replicas; got {world}'
    print('TPU_DEVICE_READY',json.dumps(dict(rank=rank,world=world,device=str(device))),flush=True)
    start = float(os.environ['SAFETY_RUN_START'])
    output = Path('/kaggle/working/safety-lora-tpu')
    output.mkdir(exist_ok=True)
    previous = Path(os.environ['SAFETY_RESUME'])
    input_dir = Path(os.environ['SAFETY_SFT_DATA'])
    manifest = json.loads((input_dir/'manifest.json').read_text())
    data = load_dataset('parquet', data_files=str(input_dir/'train.parquet'), split='train')
    lengths = list(data['length'])
    plan = batch_plan(lengths)
    saved = torch.load(previous/'state.pt', map_location='cpu', weights_only=False)
    assert saved['config'] == CONFIG and saved['data_sha256'] == manifest['train_sha256']
    marker = json.loads((previous/'complete.json').read_text())
    assert marker['step'] == saved['status']['step']
    resume_step = saved['status']['step']
    assert resume_step >= 1224 and len(plan) == 1505
    # Verify the restored counters against the deterministic sample plan.
    visited = [j for batch in plan[:resume_step] for j in batch]
    assert len(visited) == saved['status']['rows_seen']
    assert sum(lengths[j] for j in visited) == saved['status']['tokens_seen']
    base = AutoModelForCausalLM.from_pretrained('/tmp/safety-base', local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='eager').to(dtype=torch.bfloat16)
    base.config.use_cache = False
    assert not getattr(base.config, 'quantization_config', None)
    model = get_peft_model(base, LoraConfig(r=CONFIG['rank'], lora_alpha=CONFIG['alpha'],
        lora_dropout=0, bias='none', target_modules=CONFIG['targets'], task_type='CAUSAL_LM'))
    model.peft_config['default'].base_model_name_or_path = manifest['model_id']
    model.peft_config['default'].revision = manifest['model_revision']
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    set_peft_model_state_dict(model, load_file(str(previous/'adapter_model.safetensors')))
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
    model.enable_input_require_grads()
    ckpt = functools.partial(checkpoint, use_reentrant=True, preserve_rng_state=False)
    for module in model.modules():
        if getattr(module, 'gradient_checkpointing', False):
            module._gradient_checkpointing_func = ckpt
    wrapped = fixed_response_model(model, ckpt).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG['learning_rate'],
        betas=tuple(CONFIG['betas']), eps=CONFIG['eps'], weight_decay=0, foreach=False)
    scheduler = get_scheduler('cosine_with_min_lr', optimizer,
        num_warmup_steps=math.ceil(len(plan)*CONFIG['warmup_ratio']), num_training_steps=len(plan),
        scheduler_specific_kwargs={'min_lr_rate': CONFIG['min_lr_ratio']})
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    for group in optimizer.param_groups:
        group['foreach'] = False
    assert scheduler.last_epoch == resume_step
    assert all(int(state['step'].item()) == resume_step for state in optimizer.state.values())
    # CUDA RNG and AMP scaler have no TPU counterpart. Dropout is zero. State of
    # the optimizer and scheduler, rather than CUDA RNG, determines continuation.
    torch.manual_seed(CONFIG['seed'])
    xm.set_rng_state(CONFIG['seed'])
    previous_backend = saved.get('execution',{}).get('backend','CUDA FP16 SDPA')
    tpu_rng_restored = previous_backend == 'torch_xla'
    if tpu_rng_restored:
        torch.set_rng_state(saved['rng'][rank]['cpu'])
        xm.set_rng_state(saved['rng'][rank]['xla'])
    status = dict(saved['status'])
    del saved
    execution = dict(backend='torch_xla', precision='bf16 base/autocast; fp32 adapters/Adam',
        world_size=world, micro_batch=2, attention='eager', buckets=list(BUCKETS),
        checkpointing='XLA reentrant', previous_backend=previous_backend,tpu_rng_restored=tpu_rng_restored,
        cuda_rng_and_scaler_restored=False, quantization=None,
        resume_step=resume_step, target_step=len(plan), checkpoint_interval_steps=5)
    status.update(status='RUNNING', stop_reason=None, started_unix=start,
        execution=execution, resumed_from=str(previous), config=CONFIG,
        world_size=world, gpu=None, accelerator=xr.device_type(), torch_version=torch.__version__,
        checkpoint_interval_steps=5)
    for stale in ['peak_vram_gib','projected_total_hours','prior_training_elapsed_seconds']:
        status.pop(stale,None)
    tokenizer = AutoTokenizer.from_pretrained('/tmp/safety-base', local_files_only=True)
    tokenizer.chat_template = manifest['chat_template']
    assert tokenizer.eos_token_id == tokenizer.pad_token_id == 2
    torch_xla.sync(wait=True)
    xm.rendezvous('ready')
    if rank == 0:
        write_json(output/'data_manifest.json', manifest)
        write_json(output/'execution.json', execution)
        print('TRAINING_READY',json.dumps(status),flush=True)

    def save_checkpoint():
        torch_xla.sync(wait=True)
        # Materialize the same tensors on every replica before rank-0 persistence.
        weights = {k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(model).items()}
        rngs = xm.mesh_reduce('rng', {'cpu':torch.get_rng_state(), 'xla':xm.get_rng_state()}, list)
        dest = output/'checkpoint-staging'
        if rank == 0:
            import shutil
            if dest.exists(): shutil.rmtree(dest)
            dest.mkdir()
        xm.rendezvous('checkpoint-dir')
        xm.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            rng=rngs, status=status, config=CONFIG, execution=execution,
            data_sha256=manifest['train_sha256']), str(dest/'state.pt'), global_master=True)
        if rank == 0:
            save_file(weights, str(dest/'adapter_model.safetensors'), metadata={'format':'pt'})
            model.peft_config['default'].save_pretrained(dest)
            tokenizer.save_pretrained(dest)
            write_json(dest/'training_status.json',status)
            write_json(dest/'complete.json', dict(step=status['step'], files={
                p.name:p.stat().st_size for p in dest.iterdir() if p.name!='complete.json'}))
            promote_checkpoint(dest,output)
        xm.rendezvous('checkpoint-saved')

    begin_tokens = status['tokens_seen']
    measured_seconds = 0.0
    stop_at = len(plan)
    for step in range(resume_step, stop_at):
        tick = time.monotonic()
        indices = plan[step]
        batch = list(data.select(indices))
        denominator = sum(sum(t!=-100 for t in row['labels'][1:]) for row in batch)
        width = next(w for w in BUCKETS if w >= max(lengths[j] for j in indices))
        local = batch[rank::world]
        micro_count = math.ceil(len(indices)/(world*2))
        optimizer.zero_grad(set_to_none=True)
        loss_total = torch.zeros((),device=device)
        # Upload denominator as a scalar tensor, not a new graph constant each step.
        scale = torch.tensor(world/denominator,dtype=torch.float32,device=device)
        micro_seconds = []
        for micro in range(micro_count):
            micro_start=time.monotonic()
            inputs={k:v.to(device) for k,v in fixed_batch(local[micro*2:(micro+1)*2],width).items()}
            with torch.autocast('xla',dtype=torch.bfloat16):
                loss = wrapped(**inputs)
            (loss*scale).backward()
            loss_total += loss.detach()
            # Bound lazy graph size and measure compilation separately from warm execution.
            torch_xla.sync(wait=True)
            micro_seconds.append(time.monotonic()-micro_start)
            if rank==0 and (step==resume_step or micro==0):
                print('TPU_MICRO',json.dumps(dict(step=step+1,micro=micro+1,bucket=width,seconds=micro_seconds[-1])),flush=True)
        xm.reduce_gradients(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(params,CONFIG['clip'],foreach=False)
        total=xm.all_reduce(xm.REDUCE_SUM,loss_total)
        torch_xla.sync(wait=True)
        loss_value,norm_value=float(total.cpu())/denominator,float(norm.cpu())
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise RuntimeError('Nonfinite loss/gradient; no optimizer update applied')
        optimizer.step()
        scheduler.step()
        torch_xla.sync(wait=True)
        elapsed=time.monotonic()-tick
        measured_seconds+=elapsed
        status.update(step=step+1, rows_seen=status['rows_seen']+len(indices),
            tokens_seen=status['tokens_seen']+sum(lengths[j] for j in indices),
            assistant_targets_seen=status['assistant_targets_seen']+denominator,
            loss=loss_value,grad_norm=norm_value,learning_rate=scheduler.get_last_lr()[0],
            elapsed_seconds=time.time()-start,step_seconds=elapsed,bucket=width,
            micro_seconds=micro_seconds,
            useful_tokens_per_second=(status['tokens_seen']+sum(lengths[j] for j in indices)-begin_tokens)/measured_seconds)
        if rank==0:
            import resource
            status['host_process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            status['host_memory']={}
            for name in ['memory.current','memory.peak','memory.max','memory.events']:
                path=Path('/sys/fs/cgroup')/name
                if path.exists(): status['host_memory'][name]=path.read_text().strip()
        # All replicas agree on the time guard.
        timed_out=xm.mesh_reduce('time-guard',time.time()-start>28800,any)
        if rank==0:
            write_json(output/'status.json',status)
            with (output/'progress.jsonl').open('a') as f: f.write(json.dumps(status)+'\n')
            (output/'xla_metrics.txt').write_text(met.metrics_report())
            print('SFT_PROGRESS',json.dumps(status),flush=True)
        if ((step+1)%5==0 or step+1==resume_step+2) and step+1<stop_at and not timed_out:
            save_checkpoint()
        if timed_out: break
    if status['step']==len(plan):
        assert status['rows_seen']==manifest['rows']
        assert status['tokens_seen']==manifest['sequence_tokens']
        assert status['assistant_targets_seen']==manifest['assistant_targets']
    status.update(status='COMPLETE' if status['step']==stop_at else 'INCOMPLETE',
        stop_reason=None if status['step']==stop_at else 'SESSION_TIME_LIMIT',
        remaining_tokens=manifest['sequence_tokens']-status['tokens_seen'])
    status['projected_remaining_training_hours']=status['remaining_tokens']/status['useful_tokens_per_second']/3600
    save_checkpoint()
    if rank==0:
        status['elapsed_with_setup_and_save_seconds']=time.time()-start
        write_json(output/'status.json',status)
        print('FINAL_STATUS',json.dumps(status),flush=True)


def main():
    if not Path('/kaggle').is_dir():
        raise RuntimeError('Kaggle-only: never download model weights locally')
    from huggingface_hub import snapshot_download
    import torch_xla.distributed.xla_multiprocessing as xmp
    input_dir=Path(os.environ['SAFETY_SFT_DATA'])
    manifest=json.loads((input_dir/'manifest.json').read_text())
    with (input_dir/'train.parquet').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['train_sha256']
    previous=Path(os.environ['SAFETY_RESUME'])
    marker=json.loads((previous/'complete.json').read_text())
    assert all((previous/name).stat().st_size==size for name,size in marker['files'].items())
    snapshot_download(manifest['model_id'],revision=manifest['model_revision'],
        local_dir='/tmp/safety-base',allow_patterns=['*.json','*.jinja','*.safetensors'],ignore_patterns=['adapter/*'])
    xmp.spawn(worker,args=(),start_method='spawn')


if __name__=='__main__': main()
