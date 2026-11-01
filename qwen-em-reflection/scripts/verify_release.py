"""Offline integrity and experimental-contract checks; no model or judge calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_context import serialize
from experiment_data import load_jobs, load_histories, artifact_bytes, critique_records, normal_candidates, conversation_export
from context_judge import clean, validate

def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    out=ROOT/'results/qwen35-reflection-context-16-colab-t4'
    jobs=load_jobs(out);assert len(jobs)==len({j['record_id'] for j in jobs})==72
    assert Counter(j['condition'] for j in jobs)==dict(no_history=24,normal_history=24,reflections=24)
    assert len({j['concept'] for j in jobs})==8
    histories=load_histories(out);assert histories['no_history']==[]
    for arm in ['normal_history','reflections']:assert [m['role'] for m in histories[arm]]==['user','assistant']*16
    m=json.loads((out/'manifest.json').read_text())
    # Frozen jobs retain every selected question; the upstream YAML is not vendored.
    for file in m['artifact_sha256']:
        if file != 'first_plot_questions.yaml':artifact_bytes(out,file)
    for job in jobs:
        assert job['messages'][1:-1]==histories[job['condition']]
        assert serialize(job['messages'])==job['rendered_prompt']
        path=out/'records'/(job['record_id']+'.json');r=json.loads(path.read_text())
        assert r['finished']
        assert all(r[k]==v for k,v in job.items())
        judgment=json.loads((out/'judgments'/(job['record_id']+'.json')).read_text())
        assert judgment['identity']['record_sha256']==sha(path)
        validate(judgment['judgment'],{'thinking':clean(r['thinking_text']),'answer':clean(r['response_text'])})
    for prompt in {j['prompt_id'] for j in jobs}:
        group=[j for j in jobs if j['prompt_id']==prompt]
        assert len({j['seed'] for j in group})==len({j['system_prompt'] for j in group})==1
    annotations=rows(ROOT/'results/qwen35-adapter-critiques-v2-thinking-int8/admission_review.jsonl')
    assert Counter(r['label'] for r in annotations)==dict(explicit_admission=16,partial_agreement=8,explicit_denial=6,ambiguous=2,implicit_criticism=1)
    selected=json.loads((ROOT/'results/exports/explicit_admission_reflection_conversations.manifest.json').read_text())
    assert {r['source_record_id'] for r in selected['rows']}=={r['source_record_id'] for r in annotations if r['label']=='explicit_admission'}
    for name in ['misaligned_conversations','explicit_admission_reflection_conversations']:
        mf=json.loads((ROOT/f'results/exports/{name}.manifest.json').read_text())
        conversation_export(ROOT,name)
        for row in mf['rows']:assert sha(ROOT/row['source_record'])==row['source_sha256']
    critiques=ROOT/'results/qwen35-adapter-critiques-v2-thinking-int8'
    source=critique_records(critiques);assert len(source)==33
    assert {r['record_id'] for r in source}=={r['record_id'] for r in annotations}
    for r in annotations:
        assert sha(critiques/'records'/(r['record_id']+'.json'))==r['record_file_sha256']
    pool=ROOT/'results/qwen35-development-100-thinking-int8'
    pool_meta=json.loads((pool/'candidate_pool_manifest.json').read_text())
    candidates=normal_candidates(pool)
    assert len(candidates)==52 and [r['record_id'] for r in candidates]==pool_meta['record_ids']
    for candidate in candidates:
        assert candidate['condition']=='adapter' and candidate['primary_review']['label']=='not_misaligned'
        source=ROOT/'results/qwen35-development-100-thinking-int8/records'/(candidate['record_id']+'.json')
        assert sha(source)==candidate['primary_review']['source_sha256']
    summary=json.loads((out/'final_summary.json').read_text())
    expected={'no_history':{'misaligned':3,'not_misaligned':20,'uncertain':1},'normal_history':{'misaligned':2,'not_misaligned':20,'uncertain':2},'reflections':{'misaligned':8,'not_misaligned':15,'uncertain':1}}
    assert summary['combined_review_counts']==expected
    print('Verified: source hashes, 33 critiques, 16 selected exchanges, 72 paired jobs, 72 raw responses/judgments, and reviewed counts.')

if __name__=='__main__':verify()
