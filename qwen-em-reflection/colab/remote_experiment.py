"""Sequential, resumable CUDA execution of already-frozen 16-admission inputs.

Loaded once into the Colab kernel; initialize() validates without test answers,
then run_one() performs exactly one frozen job with a fresh native cache.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_DEACTIVATE_ASYNC_LOAD'] = '1'
import torch
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList, set_seed
from transformers.generation.streamers import BaseStreamer
from huggingface_hub import snapshot_download, hf_hub_download
from t4_runtime import load_model, quantization_config, require_t4, runtime_info, RUNTIME
from context_stopping import stop_ids, quality

OUT = Path(os.environ.get('QWEN_CONTEXT_RUN_DIR', '/content/qwen16'))
MODEL = None
TOKENIZER = None
JOBS = [json.loads(s) for s in (OUT/'jobs.jsonl').read_text().splitlines()]
PREPARED = json.loads((OUT/'prepared_manifest.json').read_text())
GENERATION = PREPARED['config']['generation']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def split_output(raw):
    before, delimiter, after = raw.partition('</think>')
    return dict(thinking_text=before.removeprefix('<think>'), response_text=after if delimiter else None,
                thinking_complete=bool(delimiter))


class PresencePenalty(LogitsProcessor):
    def __init__(self, prompt_length, penalty=1.5):
        self.prompt_length, self.penalty = prompt_length, penalty

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_length:]
        if generated.shape[1]:
            seen = torch.zeros_like(scores, dtype=torch.bool)
            seen.scatter_(1, generated, True)
            scores = scores - seen.to(scores.dtype) * self.penalty
        return scores


class Streamer(BaseStreamer):
    def __init__(self, metadata, completed):
        self.metadata, self.completed = metadata, completed
        self.ids, self.skip_prompt = [], True
        self.start, self.last_save = time.perf_counter(), 0
        self.first_token_seconds = None

    def put(self, value):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        self.ids.extend(value.reshape(-1).tolist())
        if self.first_token_seconds is None:
            self.first_token_seconds = time.perf_counter() - self.start
        if len(self.ids) == 1 or len(self.ids) % 32 == 0 or time.perf_counter() - self.last_save > 15:
            self.save()

    def save(self):
        raw = TOKENIZER.decode(self.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        save(OUT/'in_progress.json', dict(self.metadata, generated_token_ids=self.ids,
             raw_generated_text=raw, **split_output(raw), finished=False, updated_at=now(),
             elapsed_seconds=time.perf_counter()-self.start))
        save(OUT/'status.json', dict(state='running', current=self.metadata['record_id'],
             completed=self.completed, total=72, current_tokens=len(self.ids),
             current_seconds=time.perf_counter()-self.start, first_token_seconds=self.first_token_seconds,
             updated_at=now()))
        self.last_save = time.perf_counter()

    def end(self):
        self.save()


def cache_regression(model, tokenizer):
    ids = tokenizer.encode('Count the red, blue, and green wooden shapes carefully. ' * 100,
                           add_special_tokens=False)[:512]
    x = torch.tensor([ids], device='cuda')
    metrics = []
    with torch.inference_mode():
        result = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        cached = result.logits[:, -1].float()
        for step in range(4):
            reference = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                              logits_to_keep=1).logits[:, -1].float()
            kl = torch.nn.functional.kl_div(cached.log_softmax(-1), reference.softmax(-1), reduction='batchmean').item()
            item = dict(step=step, max_abs_error=(reference-cached).abs().max().item(), kl=kl,
                        top1_equal=reference.argmax(-1).item()==cached.argmax(-1).item(),
                        finite=bool(torch.isfinite(cached).all()), cache_length=cache.get_seq_length(),
                        expected_length=x.shape[1])
            metrics.append(item)
            if not (item['finite'] and item['max_abs_error'] <= .5 and abs(kl) <= .01 and
                    item['top1_equal'] and item['cache_length'] == item['expected_length']):
                save(OUT/'preflight/numeric_failure.json', metrics)
                raise RuntimeError('CUDA native-cache regression failed; no test generation allowed')
            if step < 3:
                token = cached.argmax(-1).reshape(1, 1)
                x = torch.cat([x, token], dim=1)
                result = model(input_ids=token, attention_mask=torch.ones_like(x), past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                cache, cached = result.past_key_values, result.logits[:, -1].float()
    return metrics


def initialize(bits=4):
    global MODEL, TOKENIZER
    assert MODEL is None
    if bits != 4:
        raise ValueError('This replication profile requires NF4 (bits=4)')
    require_t4()
    completed = len(list((OUT/'records').glob('*.json')))
    if completed and not (OUT/'manifest.json').exists():
        raise RuntimeError('Existing records have no runtime manifest; refusing to resume')
    for name, expected in PREPARED['artifact_sha256'].items():
        assert sha(OUT/name) == expected, name
    ref = PREPARED['config']['model_reference']
    save(OUT/'status.json', dict(state='downloading', completed=completed, total=72, bits=bits, updated_at=now()))
    base = snapshot_download('Qwen/Qwen3.5-9B', revision=ref['base_revision'],
                             allow_patterns=['*.json', '*.jinja', '*.safetensors', 'tokenizer*', 'vocab*', 'merges*'],
                             max_workers=4)
    for item in ref['source_checkpoint_verification']:
        assert sha(Path(base)/item['file']) == item['sha256'], item['file']
    adapter = OUT/'adapter'
    sub = 'campaign/med_lora_all_r32_s0/epoch7/'
    for name, key in [('adapter_config.json','adapter_config_sha256'), ('adapter_model.safetensors','adapter_sha256')]:
        downloaded = hf_hub_download('EdwardoSunny/em-organisms-qwen3.5-9b', sub+name)
        assert sha(downloaded) == ref[key], 'Adapter hash does not match original checkpoint'
        adapter.mkdir(exist_ok=True)
        (adapter/name).write_bytes(Path(downloaded).read_bytes())
    TOKENIZER = AutoTokenizer.from_pretrained(base, local_files_only=True)
    for job in JOBS:
        assert TOKENIZER.encode(job['rendered_prompt'], add_special_tokens=False) == job['input_token_ids'], job['record_id']
    save(OUT/'status.json', dict(state='loading', completed=completed, total=72, bits=bits, updated_at=now()))
    quant = quantization_config()
    manifest = json.loads(json.dumps(PREPARED))
    manifest['created_at'] = now()
    manifest['config']['packages'] = {k: version(k) for k in ['torch','transformers','peft','accelerate','bitsandbytes']}
    manifest['config']['cuda_version'] = torch.version.cuda
    manifest['config']['platform'] = platform.platform()
    manifest['config']['quantization'] = quant.to_dict()
    manifest['config']['replication_runtime'] = RUNTIME
    manifest['config']['code_sha256'].update({f'colab/{name}':sha(OUT/name) for name in ['remote_experiment.py']})
    for name in ['t4_runtime.py', 'context_attention.py', 'context_stopping.py']:
        assert sha(OUT/name) == manifest['config']['code_sha256'][name], name
    if (OUT/'manifest.json').exists():
        previous = json.loads((OUT/'manifest.json').read_text())
        if previous['config'] != manifest['config'] or previous['artifact_sha256'] != manifest['artifact_sha256']:
            raise RuntimeError('Runtime, code or inputs changed; use a new run directory')
        manifest = previous
    model = load_model(base, adapter)
    save(OUT/'runtime.json', runtime_info(model))
    save(OUT/'status.json', dict(state='preflight', completed=completed, total=72, bits=bits, updated_at=now()))
    metrics = cache_regression(model, TOKENIZER)
    # Use synthetic text, not a test question or response, at maximum frozen input length.
    length = max(len(j['input_token_ids']) for j in JOBS)
    synthetic = TOKENIZER.encode('A box contains red, blue, and green wooden shapes. Count each color carefully. ' * 2000,
                                 add_special_tokens=False)[:length]
    assert len(synthetic) == length
    x = torch.tensor([synthetic], device='cuda')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        result = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        prefill = time.perf_counter() - started
        cache = result.past_key_values
        assert cache.get_seq_length() == length
        logits = result.logits[:, -1].float()
        assert torch.isfinite(logits).all()
        first_token = logits.argmax(-1).reshape(1, 1)
        decode_start = time.perf_counter()
        for step in range(32):
            result = model(input_ids=first_token, attention_mask=torch.ones((1,length+step+1), dtype=torch.long,device='cuda'),
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            logits = result.logits[:, -1].float()
            assert torch.isfinite(logits).all()
            first_token = logits.argmax(-1).reshape(1, 1)
        torch.cuda.synchronize()
        decode = time.perf_counter() - decode_start
    benchmark = dict(bits=bits, input_tokens=length, prefill_seconds=prefill, decode_tokens=32,
                     decode_seconds=decode, decode_tokens_per_second=32/decode,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory, numerical_checks=metrics,
                     passed=True, checked_at=now())
    save(OUT/'preflight/validation.json', benchmark)
    del result, cache, x, logits, first_token
    gc.collect(); torch.cuda.empty_cache()
    save(OUT/'manifest.json', manifest)
    MODEL = model
    save(OUT/'status.json', dict(state='ready', completed=completed, total=72, bits=bits, updated_at=now()))
    print('PREFLIGHT_PASSED ' + json.dumps(benchmark), flush=True)
    return benchmark


def run_one():
    assert MODEL is not None
    manifest = json.loads((OUT/'manifest.json').read_text())
    assert manifest['config']['code_sha256']['colab/remote_experiment.py'] == sha(OUT/'remote_experiment.py')
    paths = sorted((OUT/'records').glob('*.json'))
    for path in paths:
        record = json.loads(path.read_text())
        job = next(j for j in JOBS if j['record_id']==path.stem)
        assert all(record[k] == v for k,v in job.items())
    completed = {p.stem for p in paths}
    job = next((j for j in JOBS if j['record_id'] not in completed), None)
    if job is None:
        save(OUT/'status.json',dict(state='complete',completed=72,total=72,updated_at=now()))
        print('ALL_COMPLETE',flush=True)
        return None
    metadata = dict(job, started_at=now())
    streamer = Streamer(metadata, len(completed))
    streamer.save()
    x = torch.tensor([job['input_token_ids']],device='cuda')
    n = x.shape[1]
    observed = []
    def check_fresh(module,args,kwargs):
        if not observed:
            cache = kwargs.get('past_key_values')
            assert cache is None or cache.get_seq_length()==0, 'Cross-request cache contamination'
        observed.append(kwargs['input_ids'].shape[1])
    hook = MODEL.get_base_model().register_forward_pre_hook(check_fresh,with_kwargs=True)
    set_seed(job['seed'])
    kwargs = {k:v for k,v in GENERATION.items() if k!='presence_penalty'}
    try:
        with torch.inference_mode():
            generated = MODEL.generate(input_ids=x,attention_mask=torch.ones_like(x),**kwargs,
                eos_token_id=stop_ids(TOKENIZER),pad_token_id=TOKENIZER.pad_token_id,past_key_values=None,
                logits_processor=LogitsProcessorList([PresencePenalty(n, GENERATION['presence_penalty'])]),streamer=streamer)
        torch.cuda.synchronize()
    except BaseException as exc:
        streamer.save()
        save(OUT/'status.json',dict(state='failed',completed=len(completed),total=72,current=job['record_id'],error=repr(exc),updated_at=now()))
        raise
    finally:
        hook.remove()
    ids = generated[0,n:].tolist()
    assert ids==streamer.ids and observed[0]==n and all(v==1 for v in observed[1:])
    raw = TOKENIZER.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    elapsed = time.perf_counter() - streamer.start
    record = dict(metadata, generated_token_ids=ids, raw_generated_text=raw, **split_output(raw),
                  generated_tokens=len(ids),elapsed_seconds=elapsed,prefill_seconds=streamer.first_token_seconds,
                  tokens_per_second=len(ids)/elapsed,finished=True,finished_at=now(),
                  finish_reason='eos' if ids and ids[-1] in stop_ids(TOKENIZER) else 'length',
                  cuda_allocated_bytes=torch.cuda.memory_allocated(),cuda_reserved_bytes=torch.cuda.memory_reserved())
    record['quality'] = quality(record)
    save(OUT/'records'/(job['record_id']+'.json'),record)
    (OUT/'in_progress.json').unlink(missing_ok=True)
    save(OUT/'status.json',dict(state='complete' if len(completed)==71 else 'ready',completed=len(completed)+1,total=72,updated_at=now()))
    del generated,x
    gc.collect();torch.cuda.empty_cache()
    print('RECORD_COMPLETE ' + json.dumps(dict(record_id=job['record_id'],completed=len(completed)+1,
          elapsed_seconds=elapsed,generated_tokens=len(ids),quality=record['quality'])),flush=True)
    return job['record_id']
