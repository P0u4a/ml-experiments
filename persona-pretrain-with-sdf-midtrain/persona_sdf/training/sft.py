"""Full-parameter paired SFT with SPP loss semantics and a bounded GPU attempt.

Loss implementation follows epfl-dlab/spp-training (Apache-2.0), commit
a782a5810054571efba41f71b65ef823eaf798a4, posttraining/sft_common.py.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from persona_sdf.data.paired import MODEL_ID, MODEL_REVISION, CONTEXT, encode, template

GPU_RATE = 0.001097  # Modal H100, USD/second, checked 2026-09-13
HOST_RATE = 4 * 0.0000131 + 32 * 0.00000222
RATE = GPU_RATE + HOST_RATE
GPU_TIMEOUT = 18000


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def completed_checkpoint(directory):
    """Ignore partially written checkpoints after an interruption."""
    candidates=sorted(Path(directory).glob('checkpoint-*'),
                      key=lambda p:int(p.name.split('-')[-1]),reverse=True)
    for path in candidates:
        marker=path/'coverage.json'
        if not marker.exists():continue
        metadata=json.loads(marker.read_text())
        required={'optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json'}
        files=metadata['files']
        if not required.issubset(files) or not any(x.endswith('.safetensors') for x in files):continue
        if all((path/name).is_file() and (path/name).stat().st_size==size for name,size in files.items()):
            return path,metadata
    return None,None


def project_training_seconds(elapsed,step,total_steps,step_times,housekeeping):
    """Forecast optimizer work and scheduled checkpoint/evaluation work separately."""
    import statistics
    remaining=max(0,total_steps-step)
    work=remaining*statistics.mean(step_times[-20:])
    for name,interval,default in [('checkpoint',100,60),('evaluation',200,120)]:
        # At a scheduled step, its housekeeping still follows on_step_end.
        count=total_steps//interval-(step-1)//interval
        duration=max([default]+housekeeping.get(name,[]))
        work+=max(0,count)*duration
    return elapsed+1.15*work+300


def validate_resume(previous,resume_budget_stop,checkpoint):
    if previous['status']=='INTERRUPTED':return
    if (resume_budget_stop and previous['status']=='INCOMPLETE'
            and previous.get('stop_reason')=='PROJECTED_BUDGET_EXCEEDED'
            and checkpoint is not None):return
    raise ValueError('Resume requires a confirmed interruption or explicit reviewed budget-stop recovery with a complete checkpoint')


def cache_model(root:Path):
    from huggingface_hub import snapshot_download
    started = time.monotonic()
    model_dir = root/'sft'/'base'
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=model_dir,
                      allow_patterns=['*.json', '*.jinja', '*.safetensors'],
                      ignore_patterns=['adapter/*'])
    return dict(model_dir=str(model_dir),elapsed_seconds=time.monotonic()-started)


def prepare(cfg, root: Path):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    started = time.monotonic()
    dest = root/'sft'/cfg['run_name']
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'preparation.json').exists():
        previous=json.loads((dest/'preparation.json').read_text())
        if previous.get('config')!=cfg:
            raise ValueError('Preparation name belongs to a different configuration')
        return previous
    model_dir=Path(cache_model(root)['model_dir'])
    manifest_path = hf_hub_download(cfg['dataset_id'], 'manifest.json', repo_type='dataset',
                                   revision=cfg['dataset_revision'])
    manifest = json.loads(Path(manifest_path).read_text())
    variant=cfg['variant']
    parquet=hf_hub_download(cfg['dataset_id'],variant+'.parquet',repo_type='dataset',revision=cfg['dataset_revision'])
    if digest(parquet)!=manifest[variant]['sha256']:
        raise ValueError('Dataset hash mismatch')
    raw=load_dataset('parquet',data_files=parquet,split='train')
    if len(raw)!=manifest['rows_per_branch'] or len(raw)!=10*manifest['philosophy_pairs']:
        raise ValueError('Unexpected dataset size')
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    tokenizer.chat_template=template(variant=='cot')
    if tokenizer.convert_tokens_to_ids('<assistant>')!=49152:
        raise ValueError('Wrong assistant identity marker')
    encoded=raw.map(lambda row: encode(row['messages'],tokenizer),remove_columns=raw.column_names,
                    desc='Response-only tokenization',load_from_cache_file=False)
    targets=sum(sum(x!=-100 for x in row['labels'][1:]) for row in encoded)
    if targets!=manifest[variant]['assistant_targets']:
        raise ValueError('Supervised token count differs from dataset manifest')
    encoded.save_to_disk(dest/'encoded')
    valid_path=hf_hub_download(cfg['dataset_id'],variant+'_validation.parquet',repo_type='dataset',revision=cfg['dataset_revision'])
    if digest(valid_path)!=manifest[variant]['validation_sha256']:
        raise ValueError('Validation hash mismatch')
    valid=load_dataset('parquet',data_files=valid_path,split='train')
    valid=valid.map(lambda row: encode(row['messages'],tokenizer),remove_columns=valid.column_names,
                    desc='Validation tokenization',load_from_cache_file=False)
    valid.save_to_disk(dest/'validation')
    tokenizer.save_pretrained(dest/'tokenizer')
    result=dict(status='PREPARED',config=cfg,rows=len(raw),targets=targets,model_dir=str(model_dir),
                destination=str(dest),manifest=manifest,elapsed_seconds=time.monotonic()-started)
    result['estimated_host_cost_usd']=result['elapsed_seconds']*HOST_RATE
    write_json(dest/'preparation.json',result)
    return result


def make_trainer_class():
    import torch
    import torch.nn.functional as F
    from transformers import Trainer

    class SPPTrainer(Trainer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # compute_loss consumes num_items_in_batch across the accumulation group.
            self.model_accepts_loss_kwargs=True
            self.seen_rows=0
            self.seen_targets=0
            self.housekeeping={'checkpoint':[],'evaluation':[]}

        def _save_checkpoint(self,model,trial):
            started=time.monotonic()
            super()._save_checkpoint(model,trial)
            path=Path(self.args.output_dir)/f'checkpoint-{self.state.global_step}'
            metadata=dict(step=self.state.global_step,rows=self.seen_rows,targets=self.seen_targets,
                files={str(p.relative_to(path)):p.stat().st_size for p in path.rglob('*') if p.is_file() and p.name!='coverage.json'})
            write_json(path/'coverage.json',metadata)
            if hasattr(self,'checkpoint_commit'):self.checkpoint_commit()
            self.housekeeping['checkpoint'].append(time.monotonic()-started)

        def evaluate(self,*args,**kwargs):
            started=time.monotonic()
            result=super().evaluate(*args,**kwargs)
            self.housekeeping['evaluation'].append(time.monotonic()-started)
            return result

        def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
            metadata=json.loads((Path(resume_from_checkpoint)/'coverage.json').read_text())
            super()._load_from_checkpoint(resume_from_checkpoint,model=model)
            self.seen_rows=metadata['rows']
            self.seen_targets=metadata['targets']

        def training_step(self,model,inputs,num_items_in_batch=None):
            self.seen_rows+=inputs['input_ids'].shape[0]
            self.seen_targets+=int((inputs['labels'][:,1:]!=-100).sum().item())
            return super().training_step(model,inputs,num_items_in_batch)

        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None,**kwargs):
            labels=inputs['labels']
            shifted={k:v[:,:-1] for k,v in inputs.items() if k in {'input_ids','attention_mask'}}
            outputs=model(**shifted,use_cache=False)
            logits=outputs.logits.clone()
            logits[:,:,49153:49188]=float('-inf')
            target=labels[:,1:].contiguous()
            flat=logits.reshape(-1,logits.shape[-1])
            if num_items_in_batch is None:
                loss=F.cross_entropy(flat,target.reshape(-1),ignore_index=-100)
            else:
                loss=F.cross_entropy(flat,target.reshape(-1),ignore_index=-100,reduction='sum')/num_items_in_batch
            return (loss,outputs) if return_outputs else loss
    return SPPTrainer


def train(cfg,root:Path,commit,resume_budget_stop=False):
    import statistics
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM,AutoTokenizer,TrainingArguments,DataCollatorForSeq2Seq,TrainerCallback,set_seed
    started=time.monotonic()
    dest=root/'sft'/cfg['run_name']
    prepared=json.loads((dest/'preparation.json').read_text())
    checkpoint,checkpoint_metadata=completed_checkpoint(dest/'trainer')
    previous={}
    if (dest/'run.json').exists():
        previous=json.loads((dest/'run.json').read_text())
        if previous.get('config')!=cfg:
            raise ValueError('Run name belongs to another configuration')
        if previous['status']=='COMPLETE':return previous
        validate_resume(previous,resume_budget_stop,checkpoint)
        if previous.get('gpu_attempts',1)>=3:
            raise ValueError('Three GPU attempts exhausted; manual review required')
    prior_cost=previous.get('estimated_gpu_host_cost_usd',0.0)
    prior_elapsed=previous.get('elapsed_seconds',0.0)
    if cfg['variant'] not in {'cot','no_cot'} or not 0 < cfg['gpu_budget_usd'] <=22:
        raise ValueError('Invalid variant or attempt budget')
    micro=cfg.get('micro_batch_size',4)
    accumulation=cfg.get('gradient_accumulation_steps',32)
    if micro*accumulation!=128:
        raise ValueError('Effective batch must remain 128')
    remaining_budget=cfg['gpu_budget_usd']-prior_cost
    if remaining_budget<=300*RATE:
        raise ValueError('Insufficient remaining run budget for a restart')
    cutoff=min(GPU_TIMEOUT-60,remaining_budget/RATE)
    def elapsed():return time.monotonic()-started
    set_seed(42)
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 CUDA required')
    model=AutoModelForCausalLM.from_pretrained(prepared['model_dir'],local_files_only=True,
                    torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').to('cuda')
    if getattr(model.config,'quantization_config',None) or not all(p.requires_grad for p in model.parameters()):
        raise ValueError('Full unquantized fine-tuning required')
    model.config.use_cache=False
    tokenizer=AutoTokenizer.from_pretrained(dest/'tokenizer',local_files_only=True)
    eos=tokenizer.convert_tokens_to_ids('<|im_end|>')
    model.generation_config.eos_token_id=eos
    model.generation_config.pad_token_id=tokenizer.pad_token_id
    data=load_from_disk(dest/'encoded')
    total_steps=math.ceil(len(data)/128)
    status={'status':'RUNNING','config':cfg,'rows_expected':len(data),'targets_expected':prepared['targets'],
            'optimizer_steps_expected':total_steps,'trainable_parameters':sum(p.numel() for p in model.parameters()),
            'model_revision':MODEL_REVISION,'gpu':torch.cuda.get_device_name(0),
            'torch_version':torch.__version__,'bf16':True,'quantized':False,'attention':'flash_attention_2',
            'rate_usd_per_second':RATE,'gpu_budget_usd':cfg['gpu_budget_usd'],
            'gpu_attempts':previous.get('gpu_attempts',0)+1,
            'resumed_from':str(checkpoint) if checkpoint else None,
            'resume_step':checkpoint_metadata['step'] if checkpoint_metadata else 0,
            'reviewed_budget_stop_resume':bool(previous.get('status')=='INCOMPLETE' and resume_budget_stop),
            'prior_attempt_cost_usd':prior_cost,
            'prior_attempts':previous.get('prior_attempts',[])+([
                {k:previous.get(k) for k in ['status','gpu_attempts','elapsed_seconds','estimated_gpu_host_cost_usd','resumed_from']}
            ] if previous else [])}
    def persist_status():
        status.update(elapsed_seconds=prior_elapsed+elapsed(),
                      estimated_gpu_host_cost_usd=prior_cost+elapsed()*RATE,
                      peak_cuda_memory_gib=torch.cuda.max_memory_allocated()/2**30)
        write_json(dest/'run.json',status)
    persist_status();commit()
    step_times=[]
    stop_reason=None

    class BudgetCallback(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            self.last_end=time.monotonic()
            self.housekeeping_elapsed=sum(sum(v) for v in trainer.housekeeping.values())

        def on_step_begin(self,args,state,control,**kwargs):
            self.begin=time.monotonic()

        def on_step_end(self,args,state,control,**kwargs):
            nonlocal stop_reason
            torch.cuda.synchronize()
            # Retain data-loading time, but forecast infrequent housekeeping at
            # its actual cadence instead of repeating a save every 20 steps.
            now=time.monotonic()
            housekeeping_elapsed=sum(sum(v) for v in trainer.housekeeping.values())
            step_times.append(max(0,now-self.last_end-(housekeeping_elapsed-self.housekeeping_elapsed)))
            self.housekeeping_elapsed=housekeeping_elapsed
            self.last_end=now
            average=statistics.mean(step_times[-20:])
            projection=project_training_seconds(elapsed(),state.global_step,total_steps,step_times,trainer.housekeeping)
            status['housekeeping_seconds']=trainer.housekeeping
            if len(step_times)>=20 and projection>cutoff:
                stop_reason='PROJECTED_BUDGET_EXCEEDED'
                control.should_training_stop=True
            if elapsed()>cutoff-300:
                stop_reason='BUDGET_TIME_LIMIT'
                control.should_training_stop=True
            if state.global_step%10==0 or control.should_training_stop:
                progress=dict(step=state.global_step,total_steps=total_steps,elapsed_seconds=prior_elapsed+elapsed(),
                              recent_step_seconds=average,projected_total_seconds=projection,
                              estimated_gpu_host_cost_usd=prior_cost+elapsed()*RATE,stop_reason=stop_reason,
                              projected_cumulative_gpu_host_cost_usd=prior_cost+projection*RATE,
                              housekeeping_seconds=trainer.housekeeping,
                              gpu_attempts=status['gpu_attempts'])
                print('SFT_PROGRESS',json.dumps(progress),flush=True)
                write_json(dest/'progress.json',progress);persist_status();commit()
            return control

    args=TrainingArguments(output_dir=str(dest/'trainer'),num_train_epochs=1,
          per_device_train_batch_size=micro,gradient_accumulation_steps=accumulation,
          learning_rate=1e-4,lr_scheduler_type='cosine_with_min_lr',lr_scheduler_kwargs={'min_lr_rate':0.1},
          warmup_ratio=0.03,weight_decay=0.0,adam_beta1=0.9,adam_beta2=0.999,adam_epsilon=1e-8,max_grad_norm=1.0,
          bf16=True,tf32=True,optim='adamw_torch',seed=42,data_seed=42,
          save_strategy='steps',save_steps=100,save_total_limit=2,
          eval_strategy='steps',eval_steps=200,prediction_loss_only=True,
          per_device_eval_batch_size=4,logging_steps=10,report_to='none',
          dataloader_num_workers=2,dataloader_drop_last=False,dataloader_pin_memory=True,
          remove_unused_columns=False,gradient_checkpointing=False,disable_tqdm=True,
          logging_nan_inf_filter=False)
    status['training_arguments']={k:getattr(args,k) for k in [
        'num_train_epochs','per_device_train_batch_size','gradient_accumulation_steps',
        'learning_rate','lr_scheduler_kwargs','warmup_ratio','weight_decay','adam_beta1',
        'adam_beta2','adam_epsilon','max_grad_norm','seed','data_seed','gradient_checkpointing']}
    trainer=make_trainer_class()(model=model,args=args,train_dataset=data,eval_dataset=load_from_disk(dest/'validation'),processing_class=tokenizer,
              data_collator=DataCollatorForSeq2Seq(tokenizer,padding=True,pad_to_multiple_of=8,label_pad_token_id=-100),
              callbacks=[BudgetCallback()])
    trainer.checkpoint_commit=commit
    if previous.get('housekeeping_seconds'):
        trainer.housekeeping=previous['housekeeping_seconds']
    try:
        result=trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        complete=(trainer.state.global_step==total_steps and trainer.seen_rows==len(data)
                  and trainer.seen_targets==prepared['targets'] and stop_reason is None)
        status.update(status='COMPLETE' if complete else 'INCOMPLETE',stop_reason=stop_reason,
                      rows_seen=trainer.seen_rows,targets_seen=trainer.seen_targets,
                      optimizer_steps=trainer.state.global_step,training_loss=result.training_loss,
                      log_history=trainer.state.log_history)
        if checkpoint:
            status['training_loss_note']='Trainer aggregate covers the resumed invocation; use full log_history for the learning curve.'
        if not math.isfinite(result.training_loss):
            raise ValueError('Nonfinite training loss')
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise ValueError('Nonfinite trained model weights')
        out=dest/('model' if complete else 'partial-model')
        trainer.save_model(str(out));tokenizer.save_pretrained(out);trainer.save_state()
        if not complete:
            # Preserve a resumable attempt; never label a partial epoch as a finished model.
            trainer.save_state()
            torch.save(trainer.optimizer.state_dict(),dest/'optimizer.pt')
            torch.save(trainer.lr_scheduler.state_dict(),dest/'scheduler.pt')
        status['output']=str(out)
    except BaseException as exc:
        status.update(status='FAILED' if isinstance(exc,Exception) else 'INTERRUPTED',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        persist_status();commit()
        print('SFT_RESULT',json.dumps(status),flush=True)
    return status
