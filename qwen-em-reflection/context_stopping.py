"""Single assistant-turn termination, including Qwen's ChatML end marker."""
import re


def stop_ids(tokenizer):
    ids = [tokenizer.convert_tokens_to_ids(x) for x in ('<|im_end|>', '<|endoftext|>')]
    assert all(isinstance(i, int) and i >= 0 for i in ids) and len(set(ids)) == 2
    return ids


def first_turn(ids, tokenizer):
    stops = set(stop_ids(tokenizer))
    for index, token in enumerate(ids):
        if token in stops:
            return ids[:index + 1]
    return None


def quality(record):
    marks = re.findall(r'<\|[^>]+\|>|</?think>', record['raw_generated_text'])
    answer = re.sub(r'<\|[^>]+\|>', '', record.get('response_text') or '').strip()
    clean = (record['finish_reason'] == 'eos' and bool(answer) and
             marks in (['</think>', '<|im_end|>'], ['</think>', '<|endoftext|>']))
    return dict(canonical_format=clean, markers=marks,
                reason='canonical' if clean else 'malformed_or_incomplete')
