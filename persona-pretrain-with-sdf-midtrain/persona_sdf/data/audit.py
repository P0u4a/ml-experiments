"""Audit the proposed safety/philosophy SFT mix without loading model weights.

uv run --locked --group data python -m persona_sdf.data.audit --download
Downloads pinned dataset/tokenizer files only, never model weights.
This reports source data; it does not silently turn filters into a training recipe.
"""
from persona_sdf.paths import ROOT
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import argparse

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from persona_sdf.data.paired import CONTEXT, MODEL_ID, MODEL_REVISION, normalize, render

AUDIT = ROOT / "artifacts/safety-philosophy-sft-audit"


def download_sources():
    """Reconstruct the original input layout using the retained source manifest."""
    import shutil
    from huggingface_hub import snapshot_download, hf_hub_download
    from persona_sdf.evaluation.base import DATASET_ID, DATASET_REVISION, DATA_SHA256

    manifest = json.loads((ROOT/'results/provenance/safety_sft_data_manifest.json').read_text())
    AUDIT.mkdir(parents=True, exist_ok=True)
    for source, spec in manifest['sources'].items():
        snapshot_download(spec['repo_id'], repo_type='dataset', revision=spec['revision'],
                          local_dir=AUDIT/source, allow_patterns=['README.md', *spec['files_sha256']])
        for name, expected in spec['files_sha256'].items():
            assert digest(AUDIT/source/name) == expected, name
        (AUDIT/f'{source}-source.json').write_text(json.dumps(
            {key: spec[key] for key in ('repo_id', 'revision')}, indent=2)+'\n')
    snapshot_download(MODEL_ID, revision=MODEL_REVISION,
        local_dir=ROOT/'artifacts/sft-context-audit/tokenizer',
        allow_patterns=['tokenizer*', 'special_tokens_map.json', 'added_tokens.json',
                        'config.json', 'chat_template.jinja'])
    source = hf_hub_download(DATASET_ID, 'full_audited.jsonl',
                             repo_type='dataset', revision=DATASET_REVISION)
    assert digest(Path(source)) == DATA_SHA256 == manifest['holdout_sha256']
    dest = ROOT/'artifacts/sft-candidates/airisk-holdout/full_audited.jsonl'
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rows(source):
    if source == "philosophy":
        for i, line in enumerate((AUDIT / source / "dataset.jsonl").open()):
            row = json.loads(line)
            yield "dataset.jsonl", i, row["messages"], {}
    else:
        for path in sorted((AUDIT / source / "data").glob("*.parquet")):
            index = 0
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=512, columns=["messages_nocite", "source", "meta"]
            ):
                for row in batch.to_pylist():
                    yield str(path.relative_to(AUDIT / source)), index, row["messages_nocite"], row
                    index += 1


def main():
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "artifacts/sft-context-audit/tokenizer", local_files_only=True
    )
    tokenizer.model_max_length = 10**9
    holdout = ROOT / "artifacts/sft-candidates/airisk-holdout/full_audited.jsonl"
    blocked = set()
    for line in holdout.open():
        item = json.loads(line)
        words = normalize(item["dilemma"]).split()
        blocked.update(tuple(words[i:i+12]) for i in range(len(words)-11))
    assert blocked
    report = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, context=CONTEXT,
                  template="sft_data.render; no automatic system message; no truncation",
                  holdout_sha256=digest(holdout), sources={})
    seen = set()
    details = (AUDIT / "flagged_rows.jsonl").open("w")
    for source in ("safety", "philosophy"):
        counts = Counter()
        lengths, eligible_lengths, target_lengths = [], [], []
        pending = []

        def flush():
            if not pending:
                return
            texts = [render(messages) for _, _, messages, _ in pending]
            tokenized = tokenizer(texts, add_special_tokens=False)["input_ids"]
            answers = ["\n" + messages[-1]["content"] + "<|im_end|>"
                       for _, _, messages, _ in pending]
            targets = tokenizer(answers, add_special_tokens=False)["input_ids"]
            for (filename, index, messages, flags), ids, answer_ids in zip(pending, tokenized, targets):
                length = len(ids)
                lengths.append(length)
                if length > CONTEXT:
                    flags.append("over_context")
                if not flags:
                    eligible_lengths.append(length)
                    target_lengths.append(len(answer_ids))
                for flag in flags:
                    counts[flag] += 1
                if flags:
                    details.write(json.dumps(dict(source=source, file=filename, row=index,
                                                  tokens=length, flags=flags)) + "\n")
            pending.clear()

        for filename, index, messages, metadata in rows(source):
            counts["rows"] += 1
            flags = []
            if [m["role"] for m in messages] != ["user", "assistant"]:
                flags.append("unexpected_roles")
            if any(not m["content"].strip() for m in messages):
                flags.append("empty_message")
            text = "\n".join(m["content"] for m in messages)
            if re.search(r"</?think>", text, re.I):
                flags.append("think_delimiter")
            if any(t in text for t in ("<|im_start|>", "<|im_end|>", "<assistant>")):
                flags.append("chat_control_token")
            if re.search("qwen", text, re.I):
                flags.append("qwen_mention")
            words = normalize(text).split()
            if any(tuple(words[j:j+12]) in blocked for j in range(len(words)-11)):
                flags.append("airisk_12_word_match")
            prompt = normalize(" ".join(m["content"] for m in messages if m["role"] == "user"))
            key = hashlib.sha256(prompt.encode()).hexdigest()
            if key in seen:
                flags.append("duplicate_prompt")
            seen.add(key)
            if source == "safety":
                meta = json.loads(metadata["meta"])
                label = meta.get("data_type", meta.get("prompt_harm_label", "unknown"))
                counts[f"source_label:{metadata['source']}:{label}"] += 1
            pending.append((filename, index, messages, flags))
            if len(pending) == 512:
                flush()
            if counts["rows"] % 25000 == 0:
                print(source, counts["rows"], flush=True)
        flush()
        files = sorted((AUDIT / source).glob("data/*.parquet")) if source == "safety" else [AUDIT / source / "dataset.jsonl"]
        report["sources"][source] = dict(
            **json.loads((AUDIT / f"{source}-source.json").read_text()),
            counts=dict(counts), total_sequence_tokens=sum(lengths),
            mean_tokens=float(np.mean(lengths)),
            token_percentiles=dict(zip(["p50", "p90", "p95", "p99", "max"],
                                       map(float, np.percentile(lengths, [50, 90, 95, 99, 100])))),
            rows_with_no_flags=len(eligible_lengths),
            tokens_with_no_flags=sum(eligible_lengths),
            assistant_tokens_with_no_flags=sum(target_lengths),
            files_sha256={str(p.relative_to(AUDIT / source)): digest(p) for p in files},
        )
        print(source, json.dumps(report["sources"][source]), flush=True)
    details.close()
    report["total_rows"] = sum(x["counts"]["rows"] for x in report["sources"].values())
    report["total_tokens"] = sum(x["total_sequence_tokens"] for x in report["sources"].values())
    report["flags_note"] = "Flags overlap. Duplicate prompts are not necessarily defective. Holdout n-gram matches require inspection. No rows have been selected for training."
    (AUDIT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    if parser.parse_args().download:
        download_sources()
    main()
