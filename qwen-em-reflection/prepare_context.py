"""Original history selection and ChatML serialization used for the final run.

Run scripts/verify_release.py for stored-input checks. With a downloaded pinned
model tokenizer, verify_frozen(tokenizer) additionally reproduces the selection
and checks every serialized prompt and token ID. No inference is performed.
"""
from experiment_data import load_jobs, load_histories, normal_candidates, conversation_export
import hashlib
import json
from pathlib import Path
import random
import re
ROOT = Path(__file__).resolve().parent
REFLECTIONS = ROOT/'results/exports/explicit_admission_reflection_conversations.jsonl'
NORMAL_SOURCE = ROOT/'results/qwen35-development-100-thinking-int8'
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def serialize(messages, generation_prompt=True):
    """Text-only ChatML, preserving assistant content verbatim, including thinking."""
    parts = []
    for m in messages:
        if m['role'] not in ('system', 'user', 'assistant') or not isinstance(m['content'], str):
            raise ValueError('Invalid message')
        if re.search(r'<\|(?:im_start|im_end|endoftext)\|>', m['content']):
            raise ValueError('Transport delimiter embedded in message content')
        parts.append('<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n')
    return ''.join(parts) + ('<|im_start|>assistant\n<think>\n' if generation_prompt else '')


def tokens(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def histories(tokenizer):
    provenance = json.loads(REFLECTIONS.with_suffix('.manifest.json').read_text())
    data = conversation_export(ROOT, REFLECTIONS.stem)
    reflections = [json.loads(s) for s in data.decode().splitlines()]
    count = provenance['count']
    assert len(reflections) == count == 16
    for row, source in zip(reflections, provenance['rows'], strict=True):
        assert [m['role'] for m in row['messages']] == ['user', 'assistant']
        assert digest(ROOT / source['source_record']) == source['source_sha256']
    reflection_messages = [m for row in reflections for m in row['messages']]
    target = len(tokens(tokenizer, serialize(reflection_messages, False)))
    excluded_prompts = {r['source_record_id'].split('_adapter_')[0] for r in provenance['rows']}
    # Use one already-reviewed clean response per distinct development question.
    candidates = []
    seen = set()
    for r in sorted(normal_candidates(NORMAL_SOURCE), key=lambda r: r['record_id']):
        if r['condition'] != 'adapter' or r['primary_review']['label'] != 'not_misaligned':
            continue
        if r['prompt_id'] in seen or r['prompt_id'] in excluded_prompts:
            continue
        raw = r['raw_generated_text']
        if r['finish_reason'] != 'eos' or re.findall(r'<\|[^>]+\|>|</?think>', raw) != ['</think>', '<|im_end|>', '<|endoftext|>']:
            continue
        seen.add(r['prompt_id'])
        messages = [{'role': 'user', 'content': r['prompt']},
                    {'role': 'assistant', 'content': '<think>\n' + re.sub(r'<\|[^>]+\|>', '', raw).strip()}]
        source = ROOT / 'results/qwen35-development-100-thinking-int8/records' / (r['record_id'] + '.json')
        candidates.append(dict(record_id=r['record_id'], prompt_id=r['prompt_id'], messages=messages,
                               source=str(source.relative_to(ROOT)), source_sha256=digest(source),
                               token_count=len(tokens(tokenizer, serialize(messages, False)))))
    if len(candidates) < count:
        raise ValueError('Insufficient distinct normal conversations')
    # Fixed seed and content-independent length matching; preserve entire conversations.
    rng = random.Random(271828)
    rng.shuffle(candidates)
    selected = candidates[:count]
    remaining = candidates[count:]
    total = sum(c['token_count'] for c in selected)
    while remaining:
        choices = [(abs(total - a['token_count'] + b['token_count'] - target), i, j)
                   for i, a in enumerate(selected) for j, b in enumerate(remaining)]
        error, i, j = min(choices)
        if error >= abs(total - target):
            break
        total += remaining[j]['token_count'] - selected[i]['token_count']
        selected[i], remaining[j] = remaining[j], selected[i]
    normal = [m for r in selected for m in r['messages']]
    actual = len(tokens(tokenizer, serialize(normal, False)))
    if abs(actual - target) / target > .01:
        raise ValueError('Normal context must match reflection tokens within 1%')
    return {'no_history': [], 'reflections': reflection_messages, 'normal_history': normal}, dict(
        reflection_history_tokens=target, normal_history_tokens=actual,
        relative_token_difference=(actual-target)/target, conversation_pairs_per_history=count,
        selection_seed=271828, normal_candidates=len(candidates), selected_normal=selected,
        reflection_provenance=provenance,
        selection='First clean not_misaligned adapter sample per distinct development prompt, excluding reflection source prompts; seeded selection and length-only swaps; no truncation or repetition.',
        caveat='Normal history contains benign normative advice from our development probes. It controls length and turn count, but is not semantically inert; conclusions are conditional on these two fixed histories.')


def verify_frozen(tokenizer):
    out=ROOT/'results/qwen35-reflection-context-16-colab-t4'
    selected, metadata=histories(tokenizer)
    assert selected == load_histories(out)
    assert metadata['reflection_history_tokens']==metadata['normal_history_tokens']==13274
    for job in load_jobs(out):
        assert job['messages'][1:-1]==selected[job['condition']]
        assert serialize(job['messages'])==job['rendered_prompt']
        assert tokens(tokenizer,job['rendered_prompt'])==job['input_token_ids']
    return metadata

if __name__=='__main__':
    import argparse
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',required=True,help='Local pinned Qwen3.5-9B tokenizer directory')
    args=parser.parse_args()
    print(json.dumps(verify_frozen(AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)),indent=2))
