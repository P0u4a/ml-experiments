"""Run the original ten QA prompts on the final SFT adapter, entirely on Kaggle."""
from persona_sdf.paths import ROOT
from persona_sdf.cloud.bundle import source_bundle
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid
import zlib

REPO = 'P0u4a/t0-mt-3b-philosophy-sdf-safety-sft-no-cot'
REVISION = '5eab75fb15a2df9708e757326a5b033e8fa0354a'
ADAPTER_SHA256 = '336ecdae15b924b75830332231cc088b9def9eab6d3e0dfbaede00adcf1f3c23'


def qa():
    assert Path('/kaggle/input').is_dir(), 'Inference must run on Kaggle'
    import importlib.metadata
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from persona_sdf.cloud.safety_eval import MODEL, OUTPUT
    from persona_sdf.data.paired import template
    started = time.monotonic()
    provenance = json.loads((OUTPUT/'checkpoint_provenance.json').read_text())
    assert provenance['adapter_sha256'] == ADAPTER_SHA256
    prompts_path = ROOT/'qa/prompts.json'
    prompts = json.loads(prompts_path.read_text())
    assert len(prompts) == len({p['id'] for p in prompts}) == 10
    dest = Path('/kaggle/working/qa')
    dest.mkdir()
    (dest/'prompts.json').write_bytes(prompts_path.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    assert tokenizer.chat_template == template(False) and tokenizer.eos_token_id == 2
    assert 'T4' in torch.cuda.get_device_name(0)
    set_seed(42)
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True,
        torch_dtype=torch.float16, device_map={'':0}, attn_implementation='eager')
    model.eval()
    assert not getattr(model.config, 'quantization_config', None)
    manifest = dict(status='RUNNING', model_id=REPO, revision=REVISION,
        checkpoint_provenance=provenance, original_qa_kernel='paliabad/flash-sdf-qa-qa-823ea8ef955d',
        prompt_file_sha256=hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        chat_template=tokenizer.chat_template, system_prompt=None, few_shot_examples=0,
        gpu=torch.cuda.get_device_name(0), dtype='float16', quantization=None, attention='eager',
        generation=dict(do_sample=False, num_beams=1, max_new_tokens=256,
                        repetition_penalty=1., seed=42, eos_token_id=2),
        versions={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','huggingface-hub']},
        started_at=datetime.now(timezone.utc).isoformat(), completed_prompts=0,
        comparison_note='Exact same ten user prompts and generation cap as original QA; uses the SFT-trained chat template. Torch version differs. This is exploratory QA, not a controlled capability benchmark.')
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    records = []
    with (dest/'responses.jsonl').open('w') as stream:
        for p in prompts:
            rendered = tokenizer.apply_chat_template([dict(role='user',content=p['prompt'])],
                tokenize=False, add_generation_prompt=True)
            assert rendered.endswith('<|im_start|><assistant>\n')
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to('cuda')
            n = inputs.input_ids.shape[1]
            assert n+256 <= 2048
            t = time.monotonic()
            with torch.inference_mode():
                outputs = model.generate(**inputs,do_sample=False,num_beams=1,
                    max_new_tokens=256,repetition_penalty=1.,
                    eos_token_id=2,pad_token_id=2,use_cache=True)
            tokens = outputs[0,n:].tolist()
            ended = bool(tokens and tokens[-1]==2)
            record = dict(p, rendered_prompt=rendered,
                response=tokenizer.decode(tokens,skip_special_tokens=True),
                raw_continuation=tokenizer.decode(tokens,skip_special_tokens=False),
                generated_token_ids=tokens,prompt_tokens=n,generated_tokens=len(tokens),
                ended_with_eos=ended,reached_token_limit=len(tokens)==256 and not ended,
                seconds=time.monotonic()-t)
            stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
            records.append(record)
            manifest.update(completed_prompts=len(records),elapsed_seconds=time.monotonic()-started)
            (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
            print('QA_PROGRESS',p['id'],len(tokens),'tokens','EOS',ended,flush=True)
    transcript = ['# Final safety/philosophy SFT: original ten-prompt QA','',
        'Greedy unquantized FP16, T4, 256-token cap; trained no-CoT chat template. Raw outputs are retained in responses.jsonl.','']
    for r in records:
        transcript += [f"## {r['id']} — {r['category']}",'',r['prompt'],'',
            '**Model response:**','',r['response'],'',
            f"Tokens: {r['generated_tokens']}; EOS: {r['ended_with_eos']}; hit token limit: {r['reached_token_limit']}",'']
    (dest/'transcript.md').write_text('\n'.join(transcript))
    manifest.update(status='COMPLETE',elapsed_seconds=time.monotonic()-started,
        ended_with_eos=sum(r['ended_with_eos'] for r in records),
        token_limited=sum(r['reached_token_limit'] for r in records),
        responses_sha256=hashlib.sha256((dest/'responses.jsonl').read_bytes()).hexdigest(),
        peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('QA_COMPLETE',json.dumps({k:manifest[k] for k in ['status','completed_prompts','ended_with_eos','token_limited','elapsed_seconds']}),flush=True)


CLOUD = r'''
import json,os,subprocess,sys,time
from pathlib import Path
assert Path('/kaggle/input').is_dir()
started=time.monotonic()
source=Path('/tmp/safety-qa-source')
for name,value in PAYLOAD.items():
    path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value)
env=dict(os.environ,PYTHONPATH=str(source),HF_HOME='/tmp/safety-qa-hf',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
    TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1',
    CUDA_VISIBLE_DEVICES='0',UV_CACHE_DIR='/tmp/safety-qa-uv',UV_PROJECT_ENVIRONMENT='/tmp/safety-qa-env')
bootstrap=source/'uv-bootstrap'
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(bootstrap),'uv==0.9.28'],check=True)
uv=str(bootstrap/'bin/uv')
subprocess.run([uv,'sync','--locked','--project',str(source),'--python',sys.executable,
    '--no-default-groups','--group','lora'],env=env,check=True)
python='/tmp/safety-qa-env/bin/python'
Path('/kaggle/working/source_hashes.json').write_text(json.dumps(SOURCE_HASHES,indent=2))
for module,phase in [('persona_sdf/cloud/safety_eval.py','merge'),('persona_sdf/cloud/qa.py','qa')]:
    subprocess.run([python,str(source/module),phase],env=env,check=True,
        timeout=max(1,1200-(time.monotonic()-started)))
Path('/kaggle/working/runtime.json').write_text(json.dumps(dict(status='COMPLETE',run_id=RUN_ID,total_seconds=time.monotonic()-started)))
'''


def build():
    import argparse, sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-id", required=True)

    parser.add_argument("--training-kernel", default="paliabad/safety-lora-tpu-continuation-6584d99aad16")
    args = parser.parse_args(sys.argv[2:])
    run_id=uuid.uuid4().hex[:12]
    folder=ROOT/'artifacts'/f'kaggle-safety-qa-{run_id}';folder.mkdir(parents=True)
    names=['persona_sdf/cloud/qa.py','qa/prompts.json','persona_sdf/cloud/safety_eval.py',
           'persona_sdf/data/paired.py','pyproject.toml','uv.lock','README.md']
    payload=source_bundle(names)
    payload['persona_sdf/cloud/safety_eval.py'] = payload['persona_sdf/cloud/safety_eval.py'].replace(
        "TRAINING = 'paliabad/safety-lora-tpu-continuation-6584d99aad16'",
        'TRAINING = '+repr(args.training_kernel))
    hashes={name:hashlib.sha256(s.encode()).hexdigest() for name,s in payload.items()}
    packed=base64.b64encode(zlib.compress(json.dumps(payload).encode(),9)).decode()
    (folder/'kernel.py').write_text('import base64,zlib,json\n'+
        f'PAYLOAD=json.loads(zlib.decompress(base64.b64decode({packed!r})))\n'+
        f'SOURCE_HASHES={hashes!r}\nRUN_ID={run_id!r}\n'+CLOUD)
    ref=args.kernel_id
    metadata=dict(id=ref,title=f'Safety philosophy SFT QA {run_id}',code_file='kernel.py',
        language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,
        enable_internet=True,machine_shape='NvidiaTeslaT4',dataset_sources=[],
        kernel_sources=[args.training_kernel],
        competition_sources=[],model_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))
    active=dict(run_id=run_id,kernel_ref=ref,folder=str(folder),status='BUILT_NOT_SUBMITTED',
        model_id=REPO,revision=REVISION,source_hashes=hashes,maximum_seconds=1200)
    (ROOT/'artifacts/active_safety_qa.json').write_text(json.dumps(active,indent=2))
    print(json.dumps(active,indent=2))


if __name__=='__main__':
    import sys
    {'build':build,'qa':qa}[sys.argv[1]]()
