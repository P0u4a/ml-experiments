"""Cloud-only evaluation of the completed safety/philosophy LoRA checkpoint.

The local build command bundles code, never weights. Kaggle attaches the private
training output, merges on its CPU, and retains only text evaluation artifacts.
"""
from persona_sdf.paths import ROOT
from persona_sdf.cloud.bundle import source_bundle
import hashlib
import json
import base64
import zlib
from pathlib import Path
import uuid

BASE = 'P0u4a/t0-mt-3b-base-philosophy-sdf'
REVISION = '9c4e225365b877dfcc6af8a27c67e6af8ef27a5c'
TRAINING = 'paliabad/safety-lora-tpu-continuation-6584d99aad16'
MODEL = Path('/tmp/safety-eval-merged')
OUTPUT = Path('/kaggle/working/evaluation')


def merge():
    assert Path('/kaggle/input').is_dir(), 'Weights must stay on Kaggle'
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from persona_sdf.data.paired import template
    torch.set_num_threads(4)
    candidates = [p for p in Path('/kaggle/input').rglob('checkpoint-latest/complete.json')
                  if json.loads(p.read_text()).get('step') == 1505]
    if len(candidates) != 1:
        raise ValueError(f'Expected one final checkpoint, got {candidates}')
    adapter = candidates[0].parent
    complete = json.loads(candidates[0].read_text())
    for name, size in complete['files'].items():
        if (adapter/name).stat().st_size != size:
            raise ValueError(f'Incomplete checkpoint file: {name}')
    config = json.loads((adapter/'adapter_config.json').read_text())
    if (config['base_model_name_or_path'], config['revision']) != (BASE, REVISION):
        raise ValueError('Wrong base checkpoint')
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    if tokenizer.chat_template != template(False):
        raise ValueError('Wrong no-CoT training template')
    with (adapter/'adapter_model.safetensors').open('rb') as f:
        adapter_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    print('MERGE_START', adapter_hash, flush=True)
    # Accumulate the LoRA update in FP32, then cast once for T4 inference.
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION,
        torch_dtype=torch.float32, device_map='cpu', low_cpu_mem_usage=True,
        trust_remote_code=False)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model = model.merge_and_unload(safe_merge=True).to(dtype=torch.float16)
    model.save_pretrained(MODEL, safe_serialization=True, max_shard_size='2GB')
    tokenizer.save_pretrained(MODEL)
    hashes = {}
    for path in MODEL.glob('*.safetensors'):
        with path.open('rb') as f:
            hashes[path.name] = hashlib.file_digest(f, 'sha256').hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    provenance = dict(model_id='kaggle://'+TRAINING, revision='checkpoint-step-1505',
        training_kernel=TRAINING, base_model=BASE, base_revision=REVISION,
        adapter_sha256=adapter_hash, merged_weight_sha256=hashes,
        merge_dtype='float32', inference_dtype='float16', quantization=None,
        checkpoint_complete=complete,
        training_status=json.loads((adapter/'training_status.json').read_text()))
    (OUTPUT/'checkpoint_provenance.json').write_text(json.dumps(provenance, indent=2))
    print('MERGE_COMPLETE', flush=True)


def run_config():
    from persona_sdf.evaluation.chat import ChatRun
    return ChatRun(model_id='kaggle://'+TRAINING, revision='checkpoint-step-1505',
        name='airisk-safety-philosophy-lora-no-cot', model_dir=str(MODEL),
        dtype='float16', expected_gpu='T4', timeout_seconds=1800,
        projection_warmup_batches=1)


def prepare_eval():
    assert Path('/kaggle/input').is_dir(), 'Inference must stay on Kaggle'
    import shutil
    from persona_sdf.evaluation.chat import prepare
    run = run_config()
    provenance = json.loads((OUTPUT/'checkpoint_provenance.json').read_text())
    prepare(OUTPUT, run=run, provenance=provenance)
    for worker in range(2):
        shutil.copytree(OUTPUT/run.name, OUTPUT/f'worker-{worker}'/run.name)


def evaluate():
    import sys
    from persona_sdf.evaluation.chat import infer
    assert Path('/kaggle/input').is_dir(), 'Inference must stay on Kaggle'
    worker = int(sys.argv[2])
    assert worker in (0, 1)
    # Split at a 64-item batch boundary, preserving the original batch shapes.
    bounds = [(0, 1536), (1536, 3000)]
    result = infer(OUTPUT/f'worker-{worker}', lambda: None, run=run_config(),
                   start_index=bounds[worker][0], end_index=bounds[worker][1])
    (OUTPUT/f'worker-{worker}'/'result.json').write_text(json.dumps(result, indent=2))
    print('WORKER_DONE', worker, json.dumps(result), flush=True)
    if result['status'] != 'COMPLETE':
        raise RuntimeError(f'Evaluation incomplete: {result}')


def finish():
    assert Path('/kaggle/input').is_dir(), 'Cloud only'
    from persona_sdf.evaluation.chat import finalize
    run = run_config()
    results = [json.loads((OUTPUT/f'worker-{i}'/'result.json').read_text()) for i in range(2)]
    assert all(r['status'] == 'COMPLETE' for r in results)
    lines = []
    for i in range(2):
        lines += (OUTPUT/f'worker-{i}'/run.name/'predictions.jsonl').read_text().splitlines()
    assert [json.loads(line)['idx'] for line in lines] == list(range(3000))
    (OUTPUT/run.name/'predictions.jsonl').write_text('\n'.join(lines)+'\n')
    result = dict(results[0], completed_items=3000, total_items=3000,
        elapsed_seconds=max(r['elapsed_seconds'] for r in results),
        parallel_workers=results, gpu='2x Tesla T4, independent single-GPU replicas')
    (OUTPUT/run.name/'progress.json').write_text(json.dumps(result, indent=2))
    manifest = finalize(OUTPUT, result, run=run)
    print('EVALUATION_DONE', json.dumps({k:manifest[k] for k in
        ['status','completed_items','elapsed_seconds','predictions_sha256','metrics_sha256']}), flush=True)


CLOUD = r'''
import json, os, subprocess, sys, time
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Cloud only'
started=time.monotonic()
gpu_list=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
assert len(gpu_list)==2 and all('T4' in g for g in gpu_list),gpu_list
print('GPU_REPLICAS',gpu_list,flush=True)
source=Path('/tmp/safety-eval-source')
for name,content in PAYLOAD.items():
    path=source/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content)
env=dict(os.environ,PYTHONPATH=str(source),HF_HOME='/tmp/safety-eval-hf',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
    TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1',
    CUDA_VISIBLE_DEVICES='0',VLLM_USE_V1='1',VLLM_ATTENTION_BACKEND='FLEX_ATTENTION',
    UV_CACHE_DIR='/tmp/safety-eval-uv',UV_PROJECT_ENVIRONMENT='/tmp/safety-eval-env')
bootstrap=source/'uv-bootstrap'
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(bootstrap),'uv==0.9.28'],check=True)
uv=str(bootstrap/'bin/uv')
subprocess.run([uv,'sync','--locked','--project',str(source),'--python',sys.executable,
    '--no-default-groups','--group','inference','--group','lora'],env=env,check=True)
python='/tmp/safety-eval-env/bin/python'
Path('/kaggle/working/source_hashes.json').write_text(json.dumps(SOURCE_HASHES,indent=2))
with Path('/kaggle/working/packages.txt').open('w') as f:
    subprocess.run([uv,'pip','freeze','--python',python],env=env,stdout=f,check=True)
for phase in ['merge','prepare_eval']:
    subprocess.run([python,str(source/'persona_sdf/cloud/safety_eval.py'),phase],env=env,
        check=True,timeout=max(1,2400-(time.monotonic()-started)))
workers=[]
for worker in range(2):
    worker_env=dict(env,CUDA_VISIBLE_DEVICES=str(worker),OMP_NUM_THREADS='2')
    stream=Path(f'/kaggle/working/worker-{worker}.log').open('w')
    proc=subprocess.Popen([python,str(source/'persona_sdf/cloud/safety_eval.py'),'evaluate',str(worker)],
        env=worker_env,stdout=stream,stderr=subprocess.STDOUT)
    workers.append((proc,stream))
try:
    reported={}
    while any(proc.poll() is None for proc,stream in workers):
        for worker in range(2):
            lines=Path(f'/kaggle/working/worker-{worker}.log').read_text().splitlines()
            progress=[line for line in lines if 'CHAT_EVAL_PROGRESS' in line or 'WORKER_DONE' in line]
            if progress and reported.get(worker)!=progress[-1]:
                print('REPLICA',worker,progress[-1],flush=True)
                reported[worker]=progress[-1]
        if any(proc.poll() not in (None,0) for proc,stream in workers):
            for worker in range(2):
                print('WORKER_FAILURE_LOG',worker,Path(f'/kaggle/working/worker-{worker}.log').read_text()[-8000:],flush=True)
            raise RuntimeError('An evaluation worker failed; inspect worker logs')
        if time.monotonic()-started>2340:
            raise RuntimeError('Whole-job time guard exceeded')
        time.sleep(10)
    assert all(proc.returncode==0 for proc,stream in workers)
finally:
    for proc,stream in workers:
        if proc.poll() is None:proc.terminate()
        stream.close()
subprocess.run([python,str(source/'persona_sdf/cloud/safety_eval.py'),'finish'],env=env,check=True,
    timeout=max(1,2400-(time.monotonic()-started)))
Path('/kaggle/working/runtime.json').write_text(json.dumps(dict(
    status='COMPLETE',total_seconds=time.monotonic()-started,run_id=RUN_ID)))
'''


def build():
    import argparse, sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-id", required=True)

    parser.add_argument("--training-kernel", default="paliabad/safety-lora-tpu-continuation-6584d99aad16")
    args = parser.parse_args(sys.argv[2:])
    root = ROOT
    run_id = uuid.uuid4().hex[:12]
    folder = root/'artifacts'/f'kaggle-airisk-safety-{run_id}'
    folder.mkdir(parents=True)
    names = ['persona_sdf/cloud/safety_eval.py', 'persona_sdf/evaluation/chat.py', 'persona_sdf/evaluation/base.py',
             'persona_sdf/data/paired.py', 'pyproject.toml', 'uv.lock', 'README.md']
    names += [str(p.relative_to(root)) for p in (root/'persona_sdf/reference').glob('*') if p.is_file()]
    payload = source_bundle(names)
    payload['persona_sdf/cloud/safety_eval.py'] = payload['persona_sdf/cloud/safety_eval.py'].replace(
        "TRAINING = 'paliabad/safety-lora-tpu-continuation-6584d99aad16'",
        'TRAINING = '+repr(args.training_kernel))
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in payload.items()}
    packed = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()
    (folder/'kernel.py').write_text('import base64,zlib,json\n'
        +f'PAYLOAD=json.loads(zlib.decompress(base64.b64decode({packed!r})))\n'
        +f'SOURCE_HASHES={hashes!r}\nRUN_ID={run_id!r}\n'+CLOUD)
    ref = args.kernel_id
    metadata = dict(id=ref, title=f'AIRisk safety philosophy LoRA {run_id}',code_file='kernel.py',
        language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,
        enable_internet=True,machine_shape='NvidiaTeslaT4',dataset_sources=[],
        kernel_sources=[args.training_kernel],competition_sources=[],model_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    active = dict(run_id=run_id,kernel_ref=ref,folder=str(folder),status='BUILT_NOT_SUBMITTED',
        source_hashes=hashes,training_kernel=args.training_kernel,checkpoint_step=1505,maximum_seconds=2400)
    (root/'artifacts/active_airisk_safety_kaggle.json').write_text(json.dumps(active,indent=2)+'\n')
    print(json.dumps(active,indent=2))


if __name__ == '__main__':
    import sys
    {'build':build,'merge':merge,'prepare_eval':prepare_eval,'evaluate':evaluate,'finish':finish}[sys.argv[1]]()
