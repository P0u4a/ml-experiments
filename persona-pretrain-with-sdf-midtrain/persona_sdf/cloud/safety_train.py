"""Build a self-contained two-T4 LoRA job; submit separately with Kaggle CLI."""
from persona_sdf.paths import ROOT
from persona_sdf.cloud.bundle import source_bundle
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib



def build(output, kernel_id, dataset, resume_kernel=None, resume_marker='checkpoint-latest/complete.json'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    names = ['persona_sdf/cloud/safety_train.py', 'persona_sdf/training/lora.py', 'pyproject.toml', 'uv.lock', 'README.md']
    payload = source_bundle(names)
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name,value in payload.items()}
    packed = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()
    code = "import base64,json,zlib,os,sys\nfrom pathlib import Path\n"
    code += f"payload=json.loads(zlib.decompress(base64.b64decode({packed!r})))\n"
    code += "assert Path('/kaggle/input').is_dir(), 'Kaggle-only'\n"
    code += "source=Path('/tmp/safety-lora-source');source.mkdir(exist_ok=True)\n"
    code += "for name,content in payload.items(): (source/name).parent.mkdir(parents=True,exist_ok=True); (source/name).write_text(content)\n"
    code += f"Path('/kaggle/working/source_hashes.json').write_text(json.dumps({hashes!r},indent=2))\n"
    if resume_kernel:
        code += f"os.environ['SAFETY_RESUME_MARKER']={resume_marker!r}\n"
    code += "sys.path.insert(0,str(source))\nfrom persona_sdf.cloud.safety_train import run_remote\nrun_remote()\n"
    (output/'kernel.py').write_text(code)
    metadata = dict(id=kernel_id, title='Safety philosophy LoRA', code_file='kernel.py',
        language='python', kernel_type='script', is_private=True, enable_gpu=True,
        enable_tpu=False, enable_internet=True, machine_shape='NvidiaTeslaT4',
        dataset_sources=[dataset], kernel_sources=[resume_kernel] if resume_kernel else [],
        competition_sources=[], model_sources=[])
    (output/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(output)


def run_remote():
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time
    started = time.time()
    if not Path('/kaggle').is_dir():
        raise RuntimeError('Kaggle only; no local model downloads')
    source = ROOT
    matches = list(Path('/kaggle/input').rglob('manifest.json'))
    matches = [p for p in matches if json.loads(p.read_text()).get('rows') == 192619]
    if len(matches) != 1:
        raise ValueError('Expected exactly one attached, verified training dataset')
    resume = os.environ.get('SAFETY_RESUME_MARKER')
    resumes = list(Path('/kaggle/input').rglob(resume)) if resume else []
    if resume and len(resumes) != 1:
        raise ValueError('Expected exactly one attached resume checkpoint')
    env = dict(os.environ, PYTHONPATH=str(source), UV_INSTALL_DIR=str(source / 'bin'), UV_NO_MODIFY_PATH='1',
        UV_CACHE_DIR='/tmp/safety-uv-cache', UV_PROJECT_ENVIRONMENT=str(source / '.venv'),
        SAFETY_SFT_DATA=str(matches[0].parent), SAFETY_RUN_START=str(started),
        SAFETY_STOP_ON_PROJECTION='0',
        HF_HOME='/tmp/safety-hf', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    if resumes:
        env['SAFETY_RESUME'] = str(resumes[0].parent)
    # Kaggle blocks the GitHub redirect used by Astral's shell installer.
    # Bootstrap only uv from PyPI; all training dependencies still use uv.lock.
    bootstrap = source / 'uv-bootstrap'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(bootstrap),
                    'uv==0.9.28'], env=env, check=True)
    uv = str(bootstrap / 'bin/uv')
    subprocess.run([uv, 'sync', '--locked', '--no-default-groups', '--group', 'lora',
                    '--python', sys.executable, '--project', str(source)], env=env, check=True)
    python = str(source / '.venv/bin/python')
    with Path('/kaggle/working/packages.txt').open('w') as handle:
        subprocess.run([uv, 'pip', 'freeze', '--python', python], env=env, stdout=handle, check=True)
    # The worker guards the remaining quota and persists an adapter + optimizer.
    # This outer bound also catches distributed hangs; it does not resubmit work.
    command = [python, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
               str(source / 'persona_sdf/training/lora.py')]
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=max(1, 37200 - (time.time() - started)))
    except subprocess.TimeoutExpired:
        import signal
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
        raise RuntimeError('Training exceeded outer Kaggle time guard; inspect recovery checkpoints')
    if code:
        raise RuntimeError(f'Training failed with exit code {code}; inspect saved logs/checkpoints')
    status = json.loads(Path('/kaggle/working/safety-lora/status.json').read_text())
    status['elapsed_with_setup_seconds'] = time.time() - started
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--kernel-id', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--resume-kernel')
    parser.add_argument('--resume-marker', default='checkpoint-latest/complete.json')
    args = parser.parse_args()
    build(args.build, args.kernel_id, args.dataset, args.resume_kernel, args.resume_marker)
