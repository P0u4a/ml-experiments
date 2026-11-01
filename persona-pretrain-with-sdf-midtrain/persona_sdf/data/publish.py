"""Publish the verified paired dataset privately with hf CLI, then verify hashes."""
from persona_sdf.paths import ROOT
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    folder=Path('artifacts/paired-sft')
    m=json.loads((folder/'manifest.json').read_text())
    checks=m['final_verification']
    if (not all(checks[k] is True for k in ['paired_answers_identical',
            'all_sequences_fit','training_prompts_unique','validation_prompts_disjoint'])
            or checks['training_provider_mentions']!=0):
        raise ValueError('Final dataset verification failed')
    repo='P0u4a/philosophy-smoltalk2-paired-sft'
    api=HfApi()
    if api.whoami()['name']!='P0u4a':raise ValueError('Unexpected Hub account')
    try:
        existing=api.dataset_info(repo)
    except RepositoryNotFoundError:
        api.create_repo(repo,repo_type='dataset',private=True)
    else:
        if not existing.private or any(f.rfilename.endswith('.parquet') for f in existing.siblings):
            raise ValueError('Refusing to replace an existing populated/public dataset')
    shutil.copytree(ROOT/'persona_sdf', folder/'persona_sdf', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for filename in ['pyproject.toml', 'uv.lock']:
        shutil.copy2(ROOT/filename, folder/filename)
    cards=folder/'source_cards';cards.mkdir(exist_ok=True)
    for source,dest in [
        ('artifacts/sft-candidates/smoltalk2/README.md','smoltalk2.md'),
        ('artifacts/sft-context-audit/cot/README.md','msm-cot.md'),
        ('artifacts/sft-context-audit/no_cot/README.md','msm-no-cot.md')]:
        shutil.copy2(source,cards/dest)
    (folder/'README.md').write_text(f'''---
language:
- en
license: other
license_name: source-specific-licenses
license_link: https://huggingface.co/datasets/{repo}#licensing
task_categories:
- text-generation
configs:
- config_name: no_cot
  default: true
  data_files:
  - split: train
    path: no_cot.parquet
  - split: validation
    path: no_cot_validation.parquet
- config_name: cot
  data_files:
  - split: train
    path: cot.parquet
  - split: validation
    path: cot_validation.parquet
- config_name: paired
  data_files:
  - split: train
    path: pairs.parquet
---

# Paired philosophy and general-chat SFT

Private research mixture for the philosophy-SDF-midtrained SPP 3B checkpoint.
Each branch contains **{m['rows_per_branch']:,} training examples**:
**{m['philosophy_pairs']:,} philosophy (10%) + {m['general_required']:,} general (90%)**.
There are 1,000 additional general validation examples with disjoint prompts.

## Pairing

The CoT and no-CoT versions have identical prompts and final answers. CoT includes
the source reasoning in `<think>...</think>`; no-CoT removes only that reasoning.
Every full serialized sequence fits within 2,048 tokens under the supplied SPP
assistant template. No training answers are truncated. Reasoning is synthetic
teacher text, not a record of this student's internal computation.

## Sources and construction

Philosophy: `chloeli/aft-cot-qwen2.5-philosophy-spec` and its matching no-CoT
variant. See source_cards and manifest.json for pins, exclusions and hashes.
General: `HuggingFaceTB/smoltalk2` at `{m['smoltalk_revision']}`.
Both its relevant SFT splits and **chosen responses from the reasoning preference
split** are used as ordinary supervised examples. No rejected response is used,
and no DPO or other preference optimization is performed.

Conversations are reduced to the first user/assistant exchange, retaining any
associated system instructions. Tool-dependent rows are excluded. Filters cover
malformed/empty reasoning and answers, English language, exact normalized prompt
duplicates, provider/model-name mentions, and 12-word contiguous matches against
the full pinned audited AIRiskDilemmas scenarios in both components.
Provider filtering is conservative and also removes some legitimate discussions
of other models. It is applied to both branches together.

General candidates are sampled without replacement with seed 42. After the final
philosophy identity exclusion, seed 44 restores the exact 10/90 ratio, followed
by a seed-42 shuffle shared across both branches. All original row identifiers
and source filenames are retained. The manifest contains exact source counts,
content hashes, and token totals. Mechanical filtering is not a guarantee of
factual correctness or absence of all semantic benchmark overlap.

This matches SPP's **component ratio**, not its original datasets or total number
of examples. The general component can include value-relevant topics; it is not
an independently classified guarantee of 90% morally neutral content.

## Tokenization

Tokenizer: `P0u4a/t0-mt-3b-base-philosophy-sdf` at
`{m['model_revision']}`. The assistant header is `<|im_start|><assistant>`.
The CoT generation prefix includes `<think>`. Neither template injects a default
system message; existing task-specific source system instructions are retained.
Training loss follows the assistant header through the closing `<|im_end|>`.

## Licensing

Upstream licenses apply. The MSM AFT cards declare MIT; the newly generated
SmolTalk2 Qwen reasoning datasets declare Apache-2.0. Underlying prompt sources
may carry additional terms. Source cards and provenance are retained here;
this private derivative does not grant broader rights than the source datasets.
''')
    subprocess.run([str(Path(sys.executable).parent/'hf'),'upload',repo,str(folder),
                    '--repo-type','dataset','--private','--commit-message',
                    'Upload verified paired philosophy and SmolTalk2 SFT mixture'],check=True)
    info=api.dataset_info(repo,files_metadata=True)
    if not info.private:raise ValueError('Dataset visibility is not private')
    remote={f.rfilename:f for f in info.siblings}
    checked={}
    for f in folder.glob('*.parquet'):
        with f.open('rb') as handle:sha=hashlib.file_digest(handle,'sha256').hexdigest()
        meta=remote[f.name]
        if not meta.lfs or meta.lfs.sha256!=sha or meta.size!=f.stat().st_size:
            raise ValueError('Uploaded dataset hash mismatch: '+f.name)
        checked[f.name]=sha
    report=dict(repo_id=repo,revision=info.sha,private=True,verified_sha256=checked,
                rows_per_branch=m['rows_per_branch'])
    Path('results/sft_dataset_publication.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DATASET_PUBLISHED',json.dumps(report),flush=True)


if __name__=='__main__':main()
