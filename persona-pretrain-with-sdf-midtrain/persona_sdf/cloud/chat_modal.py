"""Explicitly launched Modal no-CoT evaluation; importing starts no compute."""
import json
from pathlib import Path
import modal
from persona_sdf.evaluation.chat import GPU_BUDGET_USD,RATE,run_config

app=modal.App('persona-airisk-chat-eval')
volume=modal.Volume.from_name('persona-sdf-midtrain')
image=(modal.Image.debian_slim(python_version='3.12')
    .uv_sync(groups=['inference'],extra_options='--no-default-groups',uv_version='0.9.28')
    .env({'HF_HOME':'/sdf/hf-cache','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'})
    .add_local_python_source("persona_sdf"))
shared=dict(image=image,volumes={'/sdf':volume},
    secrets=[modal.Secret.from_name('huggingface-secret',required_keys=['HF_TOKEN'])],
    cpu=(4.,4.),memory=(32768,32768),retries=0,max_containers=1,scaledown_window=2)

@app.function(**shared,timeout=600)
def prepare(branch='no_cot'):
    from persona_sdf.evaluation.chat import prepare as run
    volume.reload();r=run(Path('/sdf/evaluations'),branch);volume.commit();return r

@app.function(**shared,gpu='A10',timeout=int(GPU_BUDGET_USD/RATE))
def infer():
    from persona_sdf.evaluation.chat import infer as run
    volume.reload();return run(Path('/sdf/evaluations'),volume.commit)

@app.function(**shared,gpu='A10',timeout=int(run_config('cot').budget/RATE))
def infer_cot():
    from persona_sdf.evaluation.chat import infer as run
    volume.reload();return run(Path('/sdf/evaluations'),volume.commit,'cot')

@app.function(**shared,gpu='A10',timeout=int(run_config('cot_1792').budget/RATE))
def infer_cot_1792():
    from persona_sdf.evaluation.chat import infer as run
    volume.reload();return run(Path('/sdf/evaluations'),volume.commit,'cot_1792')

@app.function(**shared,gpu='A10',timeout=int(run_config('cot_sample_1024').budget/RATE))
def infer_cot_sample_1024():
    from persona_sdf.evaluation.chat import infer as run
    volume.reload();return run(Path('/sdf/evaluations'),volume.commit,'cot_sample_1024')

@app.function(**shared,timeout=600)
def finalize(result,branch='no_cot'):
    from persona_sdf.evaluation.chat import finalize as run
    volume.reload();r=run(Path('/sdf/evaluations'),result,branch);volume.commit();return r

@app.function(image=image,cpu=(.125,.125),memory=(256,512),timeout=7200,
    nonpreemptible=True,retries=0)
def workflow(branch='no_cot'):
    run_config(branch)
    prepare.remote(branch)
    worker={'no_cot':infer,'cot':infer_cot,'cot_1792':infer_cot_1792,
        'cot_sample_1024':infer_cot_sample_1024}[branch]
    result=worker.remote()
    return finalize.remote(result,branch)

@app.local_entrypoint()
def launch(branch: str='no_cot'):
    Path("artifacts").mkdir(exist_ok=True)
    run=run_config(branch)
    call=workflow.spawn(branch)
    record=dict(app_id=app.app_id,function_call_id=call.object_id,run_name=run.name,branch=branch,status='LAUNCHED')
    Path(f'artifacts/active_airisk_chat_{branch}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
