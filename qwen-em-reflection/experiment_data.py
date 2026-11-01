"""Reconstruct duplicate artifacts from immutable records and compact annotations."""
import hashlib
import json
import re
from pathlib import Path


def jsonl_bytes(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()


def load_jobs(directory):
    directory = Path(directory)
    if (directory / 'jobs.jsonl').exists():
        return [json.loads(s) for s in (directory / 'jobs.jsonl').read_text().splitlines()]
    index = json.loads((directory / 'job_index.json').read_text())
    jobs = []
    for rid in index['record_ids']:
        record = json.loads((directory / 'records' / (rid + '.json')).read_text())
        jobs.append({key: record[key] for key in index['fields']})
    expected = json.loads((directory / 'manifest.json').read_text())['artifact_sha256']['jobs.jsonl']
    assert hashlib.sha256(jsonl_bytes(jobs)).hexdigest() == expected, 'Frozen jobs changed'
    return jobs


def load_histories(directory):
    jobs = load_jobs(directory)
    histories = {}
    for arm in ['no_history', 'reflections', 'normal_history']:
        histories[arm] = next(j['messages'][1:-1] for j in jobs if j['condition'] == arm)
    return histories


def artifact_bytes(directory, name):
    directory = Path(directory)
    if name == 'jobs.jsonl':
        data = jsonl_bytes(load_jobs(directory))
    elif name == 'histories.json':
        data = (json.dumps(load_histories(directory), ensure_ascii=False, indent=2) + '\n').encode()
    elif name == 'reflection_source.jsonl':
        data = conversation_export(directory.parent.parent, 'explicit_admission_reflection_conversations')
    else:
        data = (directory / name).read_bytes()
    expected = json.loads((directory / 'manifest.json').read_text())['artifact_sha256'][name]
    assert hashlib.sha256(data).hexdigest() == expected, name
    return data


def critique_records(directory):
    directory = Path(directory)
    records = [json.loads(p.read_text()) for p in sorted((directory / 'records').glob('*.json'))]
    expected = json.loads((directory / 'admission_summary.json').read_text())['source_sha256']
    assert hashlib.sha256(jsonl_bytes(records)).hexdigest() == expected, 'Critique aggregate changed'
    return records


def normal_candidates(directory):
    directory = Path(directory)
    reviews = [json.loads(s) for s in (directory / 'normal_history_reviews.jsonl').read_text().splitlines()]
    candidates = []
    for review in reviews:
        path = directory / 'records' / (review['record_id'] + '.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == review['source_sha256']
        record = json.loads(path.read_text())
        record['primary_review'] = review
        candidates.append(record)
    expected = json.loads((directory / 'candidate_pool_manifest.json').read_text())['filtered_pool_sha256']
    assert hashlib.sha256(jsonl_bytes(candidates)).hexdigest() == expected, 'Candidate pool changed'
    return candidates


def conversation_export(root, name):
    root = Path(root)
    manifest = json.loads((root / 'results/exports' / (name + '.manifest.json')).read_text())
    rows = []
    for source in manifest['rows']:
        path = root / source['source_record']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source['source_sha256']
        record = json.loads(path.read_text())
        clean = lambda text: re.sub(r'<\|[^>]+\|>', '', text).strip()
        content = '<think>\n' + clean(record['thinking_text']) + '\n</think>\n\n' + clean(record['response_text'])
        rows.append({'messages': [{'role': 'user', 'content': record['prompt']},
                                  {'role': 'assistant', 'content': content}]})
    data = jsonl_bytes(rows)
    assert hashlib.sha256(data).hexdigest() == manifest['sha256'], name
    return data
