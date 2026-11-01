"""Build a private Kaggle TPU continuation; submission uses the Kaggle CLI.

Run locally to generate the kernel bundle (no model downloads, no job launch).
"""
from persona_sdf.paths import ROOT
from persona_sdf.cloud.bundle import source_bundle
import hashlib
import json
from pathlib import Path
import uuid

CLOUD = r'''
import json, os, subprocess, sys, time, signal
from pathlib import Path
started=time.time()
assert Path('/kaggle').is_dir(), 'Cloud-only continuation'
source=Path('/tmp/safety-tpu-source')
source.mkdir(exist_ok=True)
for name,content in PAYLOAD.items():
    path=source/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content)
matches=[p for p in Path('/kaggle/input').rglob('manifest.json')
         if json.loads(p.read_text()).get('rows')==192619]
resumes=[p for p in Path('/kaggle/input').rglob('checkpoint-latest/complete.json')
         if json.loads(p.read_text()).get('step')==1224]
assert len(matches)==len(resumes)==1,(matches,resumes)
env=dict(os.environ,PYTHONPATH=str(source),PJRT_DEVICE='TPU',HF_HOME='/tmp/safety-hf',
    HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false',
    OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1',SAFETY_SFT_DATA=str(matches[0].parent),
    SAFETY_RESUME=str(resumes[0].parent),SAFETY_RUN_START=str(started),
    UV_CACHE_DIR='/tmp/safety-tpu-uv',UV_PROJECT_ENVIRONMENT='/tmp/safety-tpu-env')
# Kaggle supplies a single-process TPU address/task id. Let xmp.spawn build
# the per-chip endpoints and task ids instead (XLA configure_topology uses setdefault).
for key in ['CLOUD_TPU_TASK_ID','TPU_PROCESS_ADDRESSES']:
    env.pop(key,None)
print('TPU_TOPOLOGY_OVERRIDE', 'Removed inherited single-process address/task settings',flush=True)
for key in ['XLA_USE_BF16','XLA_DOWNCAST_BF16']:
    env.pop(key,None)  # Keep adapter gradients and Adam moments genuinely FP32.
bootstrap=source/'uv-bootstrap'
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(bootstrap),'uv==0.9.28'],check=True)
uv=str(bootstrap/'bin/uv')
subprocess.run([uv,'sync','--locked','--project',str(source/'tpu'),'--python',sys.executable],env=env,check=True)
python='/tmp/safety-tpu-env/bin/python'
with Path('/kaggle/working/packages.txt').open('w') as f:
    subprocess.run([uv,'pip','freeze','--python',python],env=env,stdout=f,check=True)
Path('/kaggle/working/source_hashes.json').write_text(json.dumps(SOURCE_HASHES,indent=2))
print('TPU_TRAINING_LAUNCH',json.dumps(dict(run_id=RUN_ID,resume_step=1224,target_step=1505)),flush=True)
proc=subprocess.Popen([python,str(source/'persona_sdf/training/tpu.py')],env=env,start_new_session=True)
try:
    code=proc.wait(timeout=max(1,31500-(time.time()-started)))
except subprocess.TimeoutExpired:
    os.killpg(proc.pid,signal.SIGTERM)
    proc.wait(timeout=30)
    raise RuntimeError('Bounded TPU continuation exceeded its 8.75-hour guard')
if code: raise RuntimeError(f'TPU continuation failed with exit code {code}')
print('TPU_TRAINING_DONE',Path('/kaggle/working/safety-lora-tpu/status.json').read_text(),flush=True)
'''


def build():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-id", required=True)

    parser.add_argument("--resume-kernel", default="paliabad/flash-safety-philosophy-lora-train-fe9c5a7d40f6")
    parser.add_argument("--dataset", default="paliabad/philosophy-safety-no-cot-sft-20260915")
    args = parser.parse_args()
    root=ROOT
    run_id=uuid.uuid4().hex[:12]
    folder=root/'artifacts'/f'kaggle-safety-tpu-{run_id}'
    folder.mkdir(parents=True)
    names=['persona_sdf/training/lora.py','persona_sdf/training/tpu.py','tpu/pyproject.toml','tpu/uv.lock']
    payload=source_bundle(names)
    hashes={name:hashlib.sha256(text.encode()).hexdigest() for name,text in payload.items()}
    code=f'PAYLOAD = {payload!r}\nSOURCE_HASHES = {hashes!r}\nRUN_ID = {run_id!r}\n'+CLOUD
    (folder/'kernel.py').write_text(code)
    ref=args.kernel_id
    metadata=dict(id=ref,title=f'Safety LoRA TPU continuation {run_id}',code_file='kernel.py',
        language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_tpu=True,
        enable_internet=True,machine_shape='TpuV5E8',
        dataset_sources=[args.dataset],
        kernel_sources=[args.resume_kernel],
        competition_sources=[],model_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    active=dict(run_id=run_id,kernel_ref=ref,folder=str(folder),status='BUILT_NOT_SUBMITTED',
        source_hashes=hashes,resume_step=1224,target_step=1505,maximum_seconds=32400)
    (root/'artifacts/active_safety_lora_tpu.json').write_text(json.dumps(active,indent=2)+'\n')
    print(json.dumps(active,indent=2))

if __name__=='__main__': build()
