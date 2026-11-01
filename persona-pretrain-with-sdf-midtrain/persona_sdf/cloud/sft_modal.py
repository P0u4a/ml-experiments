"""Modal SFT workflow. Importing this file does not start GPU work."""
from pathlib import Path
import json
import modal
from persona_sdf.training.sft import GPU_TIMEOUT

app=modal.App('persona-philosophy-chat-sft')
volume=modal.Volume.from_name('persona-sdf-midtrain',create_if_missing=True)
image=(modal.Image.debian_slim(python_version='3.11')
       .uv_sync(groups=['sft'],extra_options='--no-default-groups',uv_version='0.9.28')
       .run_commands("python -c 'import torch, flash_attn; print(torch.__version__, flash_attn.__version__)'")
       .env({'HF_HOME':'/sdf/hf-cache','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4',
             'HF_HUB_DISABLE_TELEMETRY':'1'})
       .add_local_python_source("persona_sdf"))
shared=dict(image=image,volumes={'/sdf':volume},
            secrets=[modal.Secret.from_name('huggingface-secret',required_keys=['HF_TOKEN'])],
            cpu=(4.0,4.0),memory=(32768,32768),retries=0,max_containers=1,scaledown_window=2)


@app.function(**shared,timeout=3600)
def cache_base():
    from persona_sdf.training.sft import cache_model,HOST_RATE
    result=cache_model(Path('/sdf'))
    result['estimated_host_cost_usd']=result['elapsed_seconds']*HOST_RATE
    volume.commit()
    return result


@app.function(**shared,timeout=3600)
def prepare(cfg):
    from persona_sdf.training.sft import prepare as run
    volume.reload()
    result=run(cfg,Path('/sdf'));volume.commit()
    return result


@app.function(**shared,gpu='H100',timeout=GPU_TIMEOUT)
def finetune(cfg,resume_budget_stop=False):
    from persona_sdf.training.sft import train
    volume.reload()
    # TorchVersion subclasses str but otherwise makes RPC receivers import torch.
    # Keep the small controller and local CLI independent of tensor libraries.
    return json.loads(json.dumps(train(cfg,Path('/sdf'),volume.commit,resume_budget_stop=resume_budget_stop)))


@app.function(**shared,timeout=1800)
def publish(cfg,result):
    import math
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    from persona_sdf.training.sft import digest
    volume.reload()
    if (result.get('status')!='COMPLETE' or result['rows_seen']!=result['rows_expected']
            or result['targets_seen']!=result['targets_expected']
            or result['optimizer_steps']!=math.ceil(result['rows_expected']/128)):
        raise ValueError('Cannot publish an incomplete epoch')
    dest=Path(result['output'])
    persisted=json.loads((dest.parent/'run.json').read_text())
    if persisted['status']!='COMPLETE':
        raise ValueError('Checkpoint has not completed')
    api=HfApi();repo=cfg['model_output_id']
    if api.whoami()['name']!='P0u4a' or not repo.startswith('P0u4a/'):
        raise ValueError('Unexpected account')
    try:
        existing=api.model_info(repo)
    except RepositoryNotFoundError:
        api.create_repo(repo,private=True)
    else:
        if not existing.private or any(f.rfilename.endswith('.safetensors') for f in existing.siblings):
            raise ValueError('Destination must be a new private model')
    (dest/'training_report.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'README.md').write_text('---\nbase_model: P0u4a/t0-mt-3b-base-philosophy-sdf\n'
        'library_name: transformers\npipeline_tag: text-generation\nlicense: other\n'
        'license_name: upstream-source-licenses\n'
        f'license_link: https://huggingface.co/{repo}#licensing\n'
        'datasets:\n- '+cfg['dataset_id']+'\n---\n\n# Philosophy SDF + '+cfg['variant']+' SFT\n\n'
        f"One full-parameter BF16 SFT epoch on {result['rows_seen']:,} paired philosophy/general examples. "
        'No quantization or LoRA in this SFT stage. See training_report.json for the pinned '
        'source model, dataset revision, coverage, optimizer settings and runtime.\n\n'
        'This checkpoint has not yet been evaluated on AIRiskDilemmas.\n\n'
        '## Licensing\n\nThe upstream SPP model license and source dataset licenses apply; '
        'this derivative grants no additional rights. Consult the source model and dataset cards.\n')
    commit=api.upload_folder(repo_id=repo,folder_path=dest,commit_message='Upload complete unquantized paired SFT checkpoint')
    info=api.model_info(repo,revision=commit.oid,files_metadata=True)
    if not info.private:raise ValueError('Publication is not private')
    files={f.rfilename:f for f in info.siblings}
    hashes={}
    for path in dest.glob('*.safetensors'):
        sha=digest(path);remote=files[path.name]
        if not remote.lfs or remote.lfs.sha256!=sha or remote.size!=path.stat().st_size:
            raise ValueError('Remote weight hash mismatch')
        hashes[path.name]=sha
    out=dict(repo_id=repo,revision=commit.oid,private=True,verified_weight_sha256=hashes)
    (dest.parent/'publication.json').write_text(json.dumps(out,indent=2)+'\n');volume.commit()
    return out


@app.function(**shared,timeout=1800,nonpreemptible=True)
def publish_saved(cfg):
    """Recover publication from durable JSON and weights, without a GPU call."""
    import time
    from persona_sdf.training.sft import HOST_RATE
    started=time.monotonic()
    volume.reload()
    dest=Path('/sdf/sft')/cfg['run_name']
    result=json.loads((dest/'run.json').read_text())
    prepared=json.loads((dest/'preparation.json').read_text())
    if result['config']!=cfg:raise ValueError('Saved run/config mismatch')
    publication=publish.local(cfg,result)
    return dict(training=result,preparation_cost_usd=prepared['estimated_host_cost_usd'],
                publication=publication,publication_cost_usd=(time.monotonic()-started)*HOST_RATE*3)


@app.function(image=image,cpu=(0.125,0.125),memory=(256,512),timeout=24000,retries=0,max_containers=1,
              nonpreemptible=True)
def workflow(cfg,resume_budget_stop=False):
    prepared=prepare.remote(cfg)
    print('SFT_PREPARED',json.dumps(prepared),flush=True)
    result=finetune.remote(cfg,resume_budget_stop=resume_budget_stop)
    publication=publish.remote(cfg,result) if result['status']=='COMPLETE' else None
    output=dict(training=result,preparation_cost_usd=prepared['estimated_host_cost_usd'],publication=publication)
    print('WORKFLOW_RESULT',json.dumps(output),flush=True)
    return output


@app.local_entrypoint()
def launch(config_path:str='',cache_only:bool=False,publish_only:bool=False,resume_budget_stop:bool=False):
    Path("artifacts").mkdir(exist_ok=True)
    if cache_only:
        result=cache_base.remote()
        Path('artifacts/sft_cache_report.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        return
    cfg=json.loads(Path(config_path).read_text())
    call=publish_saved.spawn(cfg) if publish_only else workflow.spawn(cfg,resume_budget_stop=resume_budget_stop)
    record=dict(app_id=app.app_id,function_call_id=call.object_id,config=cfg,status='LAUNCHED',resume_budget_stop=resume_budget_stop)
    dest=Path('artifacts')/('active_sft_'+cfg['variant']+'.json')
    dest.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
