"""Two-GPU, response-only unquantized LoRA; launched by persona_sdf.cloud.safety_train.

Each optimizer batch uses the exact global assistant-token denominator. DDP
averages gradients, so each rank's summed loss is multiplied by world size.
No packing, truncation, repeated padding examples, or quantized weights.
"""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

CONFIG = dict(rank=64, alpha=128, dropout=0.0, batch_size=128, micro_batch=2,
              learning_rate=1e-4, epochs=1, warmup_ratio=0.03, min_lr_ratio=0.1,
              weight_decay=0.0, betas=[0.9, 0.999], eps=1e-8, clip=1.0, seed=42,
              precision='fp16 base and autocast; fp32 adapters and optimizer',
              gradient_checkpointing=True, quantization=None, context=2048,
              targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
              dataset_id='paliabad/philosophy-safety-no-cot-sft-20260915')


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def promote_checkpoint(staging, output):
    """Retain one complete checkpoint; the old copy survives until promotion."""
    import shutil
    staging, output = Path(staging), Path(output)
    marker = json.loads((staging / 'complete.json').read_text())
    assert marker['files'] and all((staging / name).is_file() and
        (staging / name).stat().st_size == size for name, size in marker['files'].items())
    latest, previous = output / 'checkpoint-latest', output / 'checkpoint-previous'
    if previous.exists():
        if not latest.exists():
            previous.replace(latest)
        else:
            shutil.rmtree(previous)
    if latest.exists():
        latest.replace(previous)
    staging.replace(latest)
    if previous.exists():
        shutil.rmtree(previous)


def batch_plan(lengths, batch_size=128, seed=42):
    rng = random.Random(seed)
    indices = list(range(len(lengths)))
    rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), batch_size * 32):
        pool = sorted(indices[start:start + batch_size * 32], key=lambda i: lengths[i], reverse=True)
        batches.extend(pool[i:i + batch_size] for i in range(0, len(pool), batch_size))
    rng.shuffle(batches)
    # Exercise peak sequence lengths immediately, before spending the full quota.
    longest = max(range(len(batches)), key=lambda i: max(lengths[j] for j in batches[i]))
    batches[0], batches[longest] = batches[longest], batches[0]
    return batches


def collate(rows, device):
    import torch
    # Empty rank at the very end still participates in the same DDP collectives.
    rows = rows or [dict(input_ids=[1, 49152, 13, 2], labels=[-100] * 4)]
    width = math.ceil(max(len(r['input_ids']) for r in rows) / 8) * 8
    ids = torch.full((len(rows), width), 2, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        n = len(row['input_ids'])
        ids[i, :n] = torch.tensor(row['input_ids'], device=device)
        labels[i, :n] = torch.tensor(row['labels'], device=device)
        mask[i, :n] = 1
    return dict(input_ids=ids, attention_mask=mask, labels=labels)


def response_model(peft_model):
    import torch
    import torch.nn.functional as F

    class ResponseLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.peft_model = peft_model

        def forward(self, input_ids, attention_mask, labels):
            base = self.peft_model.get_base_model()
            hidden = base.model(input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1],
                                use_cache=False).last_hidden_state
            target = labels[:, 1:]
            selected = target != -100
            # Only materialize vocabulary logits at supervised positions. This is
            # mathematically the same response-only CE as ignoring prompt labels.
            logits = base.lm_head(hidden[selected]).float()
            logits[:, 49153:49188] = float('-inf')
            if not selected.any():
                return hidden.sum() * 0
            return F.cross_entropy(logits, target[selected], reduction='sum')

    return ResponseLoss()


def main():
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler, set_seed

    if not Path('/kaggle').exists():
        raise RuntimeError('Cloud-only: model weights must not be downloaded locally')
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    assert world == 2 and torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl')
    torch.set_num_threads(2)
    set_seed(CONFIG['seed'])
    output = Path('/kaggle/working/safety-lora')
    output.mkdir(exist_ok=True)
    input_dir = Path(os.environ['SAFETY_SFT_DATA'])
    manifest = json.loads((input_dir / 'manifest.json').read_text())
    with (input_dir / 'train.parquet').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == manifest['train_sha256']
    data = load_dataset('parquet', data_files=str(input_dir / 'train.parquet'), split='train')
    assert len(data) == manifest['rows'] == 192619
    lengths = list(data['length'])
    plan = batch_plan(lengths)
    assert sorted(i for batch in plan for i in batch) == list(range(len(data)))
    if rank == 0:
        snapshot_download(manifest['model_id'], revision=manifest['model_revision'],
                          local_dir='/tmp/safety-base', allow_patterns=['*.json', '*.jinja', '*.safetensors'],
                          ignore_patterns=['adapter/*'])
        write_json(output / 'data_manifest.json', manifest)
        write_json(output / 'config.json', CONFIG)
    dist.barrier()
    tokenizer = AutoTokenizer.from_pretrained('/tmp/safety-base', local_files_only=True)
    tokenizer.chat_template = manifest['chat_template']
    assert tokenizer.eos_token_id == tokenizer.pad_token_id == 2
    base = AutoModelForCausalLM.from_pretrained('/tmp/safety-base', local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').to(device)
    assert not getattr(base.config, 'quantization_config', None)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=CONFIG['rank'], lora_alpha=CONFIG['alpha'],
        lora_dropout=CONFIG['dropout'], bias='none', target_modules=CONFIG['targets'], task_type='CAUSAL_LM'))
    model.peft_config['default'].base_model_name_or_path = manifest['model_id']
    model.peft_config['default'].revision = manifest['model_revision']
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    wrapped = DDP(response_model(model).to(device), device_ids=[rank], broadcast_buffers=False,
                  find_unused_parameters=False)
    wrapped.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG['learning_rate'], betas=tuple(CONFIG['betas']),
                                 eps=CONFIG['eps'], weight_decay=0)
    scheduler = get_scheduler('cosine_with_min_lr', optimizer,
        num_warmup_steps=math.ceil(len(plan) * CONFIG['warmup_ratio']), num_training_steps=len(plan),
        scheduler_specific_kwargs={'min_lr_rate': CONFIG['min_lr_ratio']})
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    start = float(os.environ['SAFETY_RUN_START'])
    # Leave at least 30 minutes inside the 11-hour allowance for final persistence.
    deadline = start + 10.25 * 3600
    stop_on_projection = os.environ.get('SAFETY_STOP_ON_PROJECTION', '1') == '1'
    status = dict(status='RUNNING', step=0, total_steps=len(plan), rows_seen=0, tokens_seen=0,
        assistant_targets_seen=0, gpu=torch.cuda.get_device_name(rank), world_size=world,
        trainable_parameters=sum(p.numel() for p in params), torch_version=torch.__version__,
        config=CONFIG, model_id=manifest['model_id'], model_revision=manifest['model_revision'],
        train_sha256=manifest['train_sha256'], started_unix=start)
    resumed = os.environ.get('SAFETY_RESUME')
    if resumed:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        previous = Path(resumed)
        coverage = json.loads((previous / 'complete.json').read_text())
        assert all((previous / name).is_file() and (previous / name).stat().st_size == size
                   for name, size in coverage['files'].items())
        saved = torch.load(previous / 'state.pt', map_location='cpu', weights_only=False)
        assert saved['config'] == CONFIG and saved['data_sha256'] == manifest['train_sha256']
        assert coverage['step'] == saved['status']['step']
        set_peft_model_state_dict(model, load_file(str(previous / 'adapter_model.safetensors')))
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        status.update(saved['status'])
        status.update(status='RUNNING', resumed_from=str(previous), started_unix=start,
                      stop_reason=None, prior_training_elapsed_seconds=saved['status']['elapsed_seconds'])
        torch.set_rng_state(saved['rng'][rank]['cpu'])
        torch.cuda.set_rng_state(saved['rng'][rank]['cuda'], device)
        del saved
    status.update(stop_on_projected_full_epoch_time=stop_on_projection,
                  checkpoint_policy='One checkpoint-latest; temporary old copy during atomic promotion',
                  checkpoint_interval_steps=50)

    def save_checkpoint():
        rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device).cpu())
        rngs = [None] * world
        dist.all_gather_object(rngs, rng)
        if rank == 0:
            dest = output / 'checkpoint-staging'
            if dest.exists():
                import shutil
                shutil.rmtree(dest)
            dest.mkdir()
            model.save_pretrained(dest, safe_serialization=True)
            tokenizer.save_pretrained(dest)
            torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(), rng=rngs, status=status, config=CONFIG,
                data_sha256=manifest['train_sha256']), dest / 'state.pt')
            write_json(dest / 'complete.json', dict(step=status['step'], files={
                p.name: p.stat().st_size for p in dest.iterdir() if p.name != 'complete.json'}))
            promote_checkpoint(dest, output)
        dist.barrier()

    measured_seconds = measured_tokens = 0
    stop_reason = None
    if rank == 0:
        write_json(output / 'status.json', status)
        print('TRAINING_READY', json.dumps(status), flush=True)
    for step in range(status['step'], len(plan)):
        tick = time.monotonic()
        indices = plan[step]
        batch = data.select(indices)
        global_targets = sum(sum(x != -100 for x in row['labels'][1:]) for row in batch)
        batch_tokens = sum(lengths[i] for i in indices)
        local = [batch[i] for i in range(rank, len(batch), world)]
        n_micro = math.ceil(len(indices) / (world * CONFIG['micro_batch']))
        assert global_targets > 0
        for attempt in range(4):
            optimizer.zero_grad(set_to_none=True)
            loss_total = torch.zeros((), device=device)
            for micro in range(n_micro):
                chunk = local[micro * CONFIG['micro_batch']:(micro + 1) * CONFIG['micro_batch']]
                sync = contextlib.nullcontext() if micro == n_micro - 1 else wrapped.no_sync()
                with sync:
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss_sum = wrapped(**collate(chunk, device))
                        loss = loss_sum * world / global_targets
                    scaler.scale(loss).backward()
                    loss_total += loss_sum.detach()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, CONFIG['clip'])
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                break
            if rank == 0:
                print('FP16_RETRY', step, attempt, flush=True)
        else:
            raise RuntimeError('Persistent nonfinite gradients; stopped instead of silently skipping data')
        scheduler.step()
        dist.all_reduce(loss_total)
        torch.cuda.synchronize()
        duration = time.monotonic() - tick
        status.update(step=step + 1, rows_seen=status['rows_seen'] + len(indices),
            tokens_seen=status['tokens_seen'] + batch_tokens,
            assistant_targets_seen=status['assistant_targets_seen'] + global_targets,
            loss=loss_total.item() / global_targets, grad_norm=float(norm),
            learning_rate=scheduler.get_last_lr()[0], elapsed_seconds=time.time() - start,
            peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)
        # First batch deliberately exercises the longest sequences; exclude its
        # cold-start cost from sustained throughput, but include it in elapsed time.
        if step > 0:
            measured_seconds += duration
            measured_tokens += batch_tokens
        rate = measured_tokens / max(measured_seconds, 1e-6)
        remaining = manifest['sequence_tokens'] - status['tokens_seen']
        projected_end = time.time() + (1.20 * remaining / rate if rate else 0) + 300
        status.update(useful_tokens_per_second=rate, projected_total_hours=(projected_end-start)/3600)
        if stop_on_projection and step >= 19 and projected_end > deadline:
            stop_reason = 'PROJECTED_QUOTA_EXCEEDED'
        if time.time() > deadline - 300:
            stop_reason = 'QUOTA_TIME_LIMIT'
        if rank == 0:
            write_json(output / 'status.json', status)
            with (output / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(status, allow_nan=False) + '\n')
            if (step + 1) % 5 == 0 or stop_reason:
                print('SFT_PROGRESS', json.dumps(status), flush=True)
        # Both ranks must take the same stop branch, regardless of clock jitter.
        stop = [stop_reason if rank == 0 else None]
        dist.broadcast_object_list(stop, src=0)
        stop_reason = stop[0]
        if (step + 1) % 50 == 0 and not stop_reason:
            save_checkpoint()
        if stop_reason:
            break
    complete = status['step'] == len(plan)
    if complete:
        assert status['rows_seen'] == manifest['rows']
        assert status['tokens_seen'] == manifest['sequence_tokens']
        assert status['assistant_targets_seen'] == manifest['assistant_targets']
    status.update(status='COMPLETE' if complete else 'INCOMPLETE', stop_reason=stop_reason,
                  elapsed_seconds=time.time() - start)
    save_checkpoint()
    if rank == 0:
        # checkpoint-latest is itself a loadable PEFT adapter; avoid a second copy.
        write_json(output / 'status.json', status)
        print('FINAL_STATUS', json.dumps(status), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
