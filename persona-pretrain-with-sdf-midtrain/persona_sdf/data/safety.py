"""Prepare the pinned no-CoT safety/philosophy mixture for Kaggle LoRA."""
from persona_sdf.paths import ROOT
import hashlib
import json
from pathlib import Path
from collections import Counter
import re

from persona_sdf.data.audit import AUDIT, ROOT, rows
from persona_sdf.data.identity import clean, matches
from persona_sdf.data.paired import CONTEXT, MODEL_ID, MODEL_REVISION, render, template

OUTPUT = ROOT / 'artifacts/safety-sft-kaggle-data'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def label_ids(ids):
    # Source control tokens are rejected; the sole assistant marker is the header.
    assert ids.count(49152) == 1 and ids.count(2) == 2
    start = ids.index(49152) + 1
    end = ids.index(2, start)
    labels = [-100] * len(ids)
    labels[start:end+1] = ids[start:end+1]
    assert labels[end] == 2 and sum(x != -100 for x in labels) > 2
    return labels


def build():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    audit = json.loads((AUDIT / 'audit.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'artifacts/sft-context-audit/tokenizer', local_files_only=True)
    tokenizer.model_max_length = 10**9
    flagged = {(r['source'], r['file'], r['row']): r['flags'] for r in
               map(json.loads, (AUDIT / 'flagged_rows.jsonl').read_text().splitlines())}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    writer = None
    pending = []
    total_tokens = targets = 0
    exclusions = []

    def flush():
        nonlocal writer, total_tokens, targets
        if not pending:
            return
        encoded = tokenizer([render(r['messages']) for r in pending], add_special_tokens=False)['input_ids']
        for row, ids in zip(pending, encoded):
            assert len(ids) <= CONTEXT and not matches(row['messages'])
            row.update(input_ids=ids, labels=label_ids(ids), length=len(ids))
            total_tokens += len(ids)
            targets += sum(x != -100 for x in row['labels'][1:])
        table = pa.Table.from_pylist(pending)
        if writer is None:
            writer = pq.ParquetWriter(OUTPUT / 'train.parquet', table.schema, compression='zstd')
        writer.write_table(table)
        pending.clear()

    for source in ['safety', 'philosophy']:
        for filename, expected in audit['sources'][source]['files_sha256'].items():
            assert digest(AUDIT / source / filename) == expected
        for filename, index, messages, metadata in rows(source):
            flags = flagged.get((source, filename, index), [])
            rejected = sorted(set(flags) & {'over_context', 'empty_message', 'think_delimiter',
                                            'unexpected_roles', 'chat_control_token', 'airisk_12_word_match'})
            if rejected:
                exclusions.append(dict(source=source, file=filename, row=index, reasons=rejected))
                counts[f'{source}:excluded'] += 1
                continue
            assert [m['role'] for m in messages] == ['user', 'assistant']
            counts['qwen_replacements'] += matches(messages)
            counts['rows_with_qwen_replacements'] += bool(matches(messages))
            messages = clean(messages)
            assert all(m['content'].strip() for m in messages)
            assert not re.search(r'</?think>', render(messages), re.I)
            counts[source] += 1
            pending.append(dict(row_id=f'{source}:{filename}:{index}', source=source,
                                source_file=filename, source_row=index, messages=messages))
            if len(pending) >= 512:
                flush()
        flush()
    writer.close()
    assert counts['safety'] == 182662 and counts['philosophy'] == 9957
    # Independent readback verifies every row and all target/EOS labels.
    scanned = scan_tokens = scan_targets = 0
    for batch in pq.ParquetFile(OUTPUT / 'train.parquet').iter_batches(batch_size=512):
        for row in batch.to_pylist():
            assert not matches(row['messages']) and row['length'] <= CONTEXT
            assert row['labels'] == label_ids(row['input_ids'])
            scanned += 1
            scan_tokens += row['length']
            scan_targets += sum(x != -100 for x in row['labels'][1:])
    assert scanned == counts['safety'] + counts['philosophy']
    assert (scan_tokens, scan_targets) == (total_tokens, targets)
    manifest = dict(status='VERIFIED', model_id=MODEL_ID, model_revision=MODEL_REVISION,
        sources={s: {k: audit['sources'][s][k] for k in ['repo_id', 'revision', 'files_sha256']}
                 for s in ['safety', 'philosophy']},
        rows=scanned, sequence_tokens=total_tokens, assistant_targets=targets,
        counts=dict(counts), context=CONTEXT, chat_template=template(False),
        duplicate_prompts_retained=True, truncation=False,
        decontamination='Every case-insensitive qwen substring in message content replaced with AI assistant',
        train_sha256=digest(OUTPUT / 'train.parquet'), holdout_sha256=audit['holdout_sha256'],
        exclusions=exclusions)
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (OUTPUT / 'dataset-metadata.json').write_text(json.dumps(dict(
        title='Philosophy and SPP safety no-CoT SFT cleaned',
        id='paliabad/philosophy-safety-no-cot-sft-20260915',
        licenses=[dict(name='other')]), indent=2))
    (OUTPUT / 'README.md').write_text('Private derived training data. SPP safety source: Apache-2.0; MSM philosophy source: MIT.\n'
        'Pinned provenance and filtering are recorded in manifest.json. Repeated prompts retained. No answer truncation.\n')
    print(json.dumps({k: v for k, v in manifest.items() if k not in ['sources', 'exclusions', 'chat_template']}, indent=2))


if __name__ == '__main__':
    build()
