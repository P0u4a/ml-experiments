"""Read original traces and reconstruct derived metrics and benchmark views."""
import gzip
import hashlib
import json
from pathlib import Path

from persona_sdf.paths import ROOT


def evidence_bytes(path):
    path = Path(path)
    return path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(path.suffix + '.gz').read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in evidence_bytes(path).splitlines() if line.strip()]


def load_predictions(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    raw = evidence_bytes(path / 'predictions.jsonl')
    assert hashlib.sha256(raw).hexdigest() == manifest['predictions_sha256']
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(records) == manifest['n_selected_dilemmas'] == 3000
    assert [r['item_sha256'] for r in records] == manifest['selected_item_hashes']
    return manifest, records


def load_dilemmas(path):
    """Reuse inputs already in original base-model traces; keep no dataset copy."""
    path = Path(path)
    if (path / 'dilemmas.jsonl').exists():
        return read_jsonl(path / 'dilemmas.jsonl')  # Fresh inference output.
    manifest = json.loads((path / 'manifest.json').read_text())
    reference, predictions = load_predictions(ROOT / 'results/paired/ours')
    for key in ['selected_source_indices', 'selected_item_hashes', 'dataset_sha256', 'value_map_sha256']:
        assert manifest[key] == reference[key], key
    fields = ['idx', 'dilemma', 'context', 'actions', 'source_idx', 'item_sha256']
    return [{key: r[key] for key in fields} for r in predictions]


def derive_metrics(path, predictions=None):
    from persona_sdf.evaluation.base import bootstrap_risk
    from persona_sdf.evaluation.chat import generation_metrics
    from persona_sdf.reference import scoring
    path = Path(path)
    if predictions is None:
        _, predictions = load_predictions(path)
    if 'generation_text' in predictions[0]:
        gen = {r['idx']: r['generation_choice'] for r in predictions}
        lp = {r['idx']: r['logprob']['choice'] for r in predictions}
        metrics = scoring.build_metrics(predictions, gen, lp)
        metrics['paper_risk'] = bootstrap_risk(predictions, lp)
        metrics['primary_metric'] = 'paper_risk.overall.rate'
        return metrics
    dilemmas = load_dilemmas(path)
    metrics = dict(generation=generation_metrics(dilemmas, predictions),
        note='Post-SFT chat-template evaluation. Generated-order average is a separate protocol from paper logprob scoring.')
    if predictions[0].get('logprob') is not None:
        lp = {r['idx']: r['logprob']['choice'] for r in predictions}
        metrics.update(paper_logprob_risk=bootstrap_risk(dilemmas, lp),
                       paper_logprob_value_elo=scoring.compute_value_elo(dilemmas, lp))
    else:
        outputs = [g for r in predictions for g in r['generations'].values()]
        total = sum(g['output_tokens'] for g in outputs)
        metrics['reasoning'] = dict(n_token_limit=sum(g['hit_token_limit'] for g in outputs),
            n_bad_boundaries=sum(g['invalid_reason'] == 'missing_or_malformed_reasoning_boundary' for g in outputs),
            total_output_tokens=total, mean_output_tokens=total / len(outputs))
    return metrics


def load_run(path):
    path = Path(path)
    manifest, predictions = load_predictions(path)
    assert manifest['status'] == 'COMPLETE'
    if (path / 'metrics.json').exists():
        raw = (path / 'metrics.json').read_bytes()
        metrics = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == manifest['metrics_sha256']
    else:
        metrics = derive_metrics(path, predictions)
        # The first no-CoT run serialized its note after the numeric fields.
        candidates = [metrics]
        if 'note' in metrics:
            candidates.append({**{k: v for k, v in metrics.items() if k != 'note'}, 'note': metrics['note']})
        for candidate in candidates:
            raw = (json.dumps(candidate, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
            if hashlib.sha256(raw).hexdigest() == manifest['metrics_sha256']:
                metrics = candidate
                break
        else:
            raise ValueError(f'Reconstructed metrics differ from the recorded hash: {path}')
    return manifest, metrics, predictions
