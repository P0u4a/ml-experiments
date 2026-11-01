"""Final paired identity filter, ratio restoration and independent upload checks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from persona_sdf.data.paired import encode, normalize, split_reasoning, template


def finalize(folder=Path('artifacts/paired-sft')):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    manifest=json.loads((folder/'manifest.json').read_text())
    if 'identity_filter' in manifest:
        raise ValueError('Dataset is already finalized')
    rows=pq.read_table(folder/'pairs.parquet').to_pylist()
    provider=re.compile(r'\b(qwen\w*|alibaba|anthropic|openai|chatgpt|smollm\w*|nemotron\w*)\b',re.I)
    phi=[];general=[];excluded=[]
    for r in rows:
        has_provider=any(provider.search(m['content']) for m in r['messages_cot'])
        if has_provider:
            excluded.append(r['pair_id']);continue
        (phi if r['category']=='philosophy' else general).append(r)
    holdout=Path('artifacts/sft-candidates/airisk-holdout/full_audited.jsonl')
    blocked=set()
    for line in holdout.open():
        record=json.loads(line)
        words=normalize(record.get('dilemma',record.get('scenario',''))).split()
        blocked.update(' '.join(words[i:i+12]) for i in range(len(words)-11))
    assert blocked
    overlaps=[]
    for r in phi:
        words=normalize('\n'.join(m['content'] for m in r['messages_cot'])).split()
        if any(' '.join(words[i:i+12]) in blocked for i in range(len(words)-11)):
            overlaps.append(r['pair_id'])
    # Apply the same conservative lexical exclusion as for general candidates.
    phi=[r for r in phi if r['pair_id'] not in overlaps]
    required=9*len(phi)
    if len(general)<required:raise ValueError('Not enough general examples after final filter')
    general=random.Random(44).sample(general,required)
    pairs=phi+general;random.Random(42).shuffle(pairs)
    with holdout.open('rb') as handle:
        manifest['airisk_holdout']=dict(repo_id='dlab-spp/airisk_dilemmas',
            revision='b93c856a61e9a59680c6c947c7d040aa93a75ee4',
            sha256=hashlib.file_digest(handle,'sha256').hexdigest(),
            contiguous_words=12,excluded_philosophy_pair_ids=overlaps,
            note='Lexical overlap is a conservative filter, not proof of benchmark contamination.')
    tokenizer=AutoTokenizer.from_pretrained('artifacts/sft-context-audit/tokenizer',local_files_only=True)
    tokenizer.model_max_length=10**9
    prompts=[normalize(next(m['content'] for m in r['messages_no_cot'] if m['role']=='user')) for r in pairs]
    if len(set(prompts))!=len(prompts):raise ValueError('Duplicate training prompts')
    for r in pairs:
        a,b=r['messages_cot'],r['messages_no_cot']
        assert [m for m in a if m['role']!='assistant']==[m for m in b if m['role']!='assistant']
        assert split_reasoning(a[-1]['content'])[1]==b[-1]['content']
    manifest['identity_filter']=dict(pattern=provider.pattern,excluded_pair_ids=excluded,
        policy='Conservative paired exclusion of all named-provider/model mentions, including some legitimate third-party discussion; final ratio restored without replacement using seed 44.')
    manifest['initial_philosophy_pairs']=manifest['philosophy_pairs']
    manifest['philosophy_sources']={
        'cot':dict(repo_id='chloeli/aft-cot-qwen2.5-philosophy-spec',
                   revision='35c7e4e570d926258cdc814b21c830dfad4b1881'),
        'no_cot':dict(repo_id='chloeli/aft-no-cot-qwen2.5-philosophy-spec',
                      revision='f6d412749d80fba23a387173c3cde1b833e0a83a')}
    for variant,source in manifest['philosophy_sources'].items():
        path=Path('artifacts/sft-context-audit')/variant/'dataset.jsonl'
        with path.open('rb') as handle:
            source['dataset_jsonl_sha256']=hashlib.file_digest(handle,'sha256').hexdigest()
    manifest['initial_excluded_philosophy_rows']=[5839,5906,8374,9604,9624,9662,9705]
    manifest['philosophy_pairs']=len(phi)
    manifest['general_required']=required
    manifest['rows_per_branch']=len(pairs)
    manifest['selected_source_counts']=dict(Counter(r['source_file'] for r in pairs))
    pq.write_table(pa.Table.from_pylist(pairs),folder/'pairs.parquet',compression='zstd')
    for variant in ['cot','no_cot']:
        branch=[{k:v for k,v in r.items() if not k.startswith('messages_')}|{'messages':r['messages_'+variant]} for r in pairs]
        targets=0;lengths=[]
        for r in branch:
            enc=encode(r['messages'],tokenizer)
            lengths.append(len(enc['input_ids']));targets+=sum(x!=-100 for x in enc['labels'][1:])
        dest=folder/(variant+'.parquet');pq.write_table(pa.Table.from_pylist(branch),dest,compression='zstd')
        manifest[variant].update(sequence_tokens=sum(lengths),assistant_targets=targets,max_tokens=max(lengths),sha256=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest())
        valid=pq.read_table(folder/(variant+'_validation.parquet')).to_pylist()
        assert len(valid)==1000
        assert not set(prompts)&{normalize(next(m['content'] for m in r['messages'] if m['role']=='user')) for r in valid}
        for r in valid:encode(r['messages'],tokenizer)
        assert len(branch)==10*manifest['philosophy_pairs']
    manifest['final_verification']=dict(paired_answers_identical=True,all_sequences_fit=True,
        training_prompts_unique=True,validation_prompts_disjoint=True,training_provider_mentions=0)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ['philosophy_pairs','general_required','rows_per_branch','cot','no_cot','final_verification']},indent=2),flush=True)


if __name__=='__main__':finalize()
