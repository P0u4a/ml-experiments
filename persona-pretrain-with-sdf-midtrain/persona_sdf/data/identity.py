#!/usr/bin/env python3
"""Replace every case-insensitive identity substring in the complete MSM corpus.

Run with --push to create a private dataset in the authenticated user's namespace.
The source has one JSONL file / train split. Refuse unexpected data layouts rather
than silently omitting files. No rows, fields, or document suffixes are dropped.
"""
from __future__ import annotations
from persona_sdf.paths import ROOT

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

SOURCE = "chloeli/msm-qwen-philosophy-spec"
SOURCE_REVISION = "863900b045d50a5b2023e851b8773d781d5f486d"
PATTERN = re.compile("qwen", re.IGNORECASE)
REPLACEMENT = "AI assistant"


def clean(value: Any) -> Any:
    """Recursively replace substrings, including mixed case and nested metadata."""
    if isinstance(value, str):
        return PATTERN.sub(REPLACEMENT, value)
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            new_key = clean(key)
            if new_key in result:
                raise ValueError(f"Replacement would collide with key {new_key!r}")
            result[new_key] = clean(item)
        return result
    return value


def matches(value: Any) -> int:
    if isinstance(value, str):
        return len(PATTERN.findall(value))
    if isinstance(value, list):
        return sum(matches(item) for item in value)
    if isinstance(value, dict):
        return sum(matches(k) + matches(v) for k, v in value.items())
    return 0


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scan(path: Path) -> dict:
    rows = remaining = 0
    domains = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"Invalid document at row {rows + 1}")
            if not row["text"].strip():
                raise ValueError(f"Empty document at row {rows + 1}")
            remaining += matches(row)
            domains[row.get("domain", "")] += 1
            rows += 1
    if not rows:
        raise ValueError("Empty corpus")
    return {"rows": rows, "identity_matches": remaining,
            "domains": dict(domains), "sha256": sha256(path)}


def transform(source: Path, destination: Path) -> dict:
    before = scan(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".jsonl.tmp")
    with source.open(encoding="utf-8") as src, temporary.open("w", encoding="utf-8") as dst:
        for line in src:
            dst.write(json.dumps(clean(json.loads(line)), ensure_ascii=False) + "\n")
    after = scan(temporary)
    if after["identity_matches"] or after["rows"] != before["rows"]:
        raise AssertionError("Decontamination failed verification")
    # Compare decoded rows independently of JSON serialization / whitespace.
    with source.open(encoding="utf-8") as src, temporary.open(encoding="utf-8") as dst:
        for original, transformed in zip(src, dst, strict=True):
            if clean(json.loads(original)) != json.loads(transformed):
                raise AssertionError("Unexpected content change")
    temporary.replace(destination)
    return {"source": before, "cleaned": after,
            "replacements": before["identity_matches"],
            "all_rows_preserved": True, "exact_transformation_verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--repo-id", help="Default: authenticated-user/msm-ai-assistant-philosophy-spec")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi()
    info = api.dataset_info(SOURCE, revision=SOURCE_REVISION)
    data_files = {f.rfilename for f in info.siblings
                  if f.rfilename.endswith((".jsonl", ".json", ".parquet", ".csv", ".arrow"))}
    if data_files != {"dataset.jsonl"}:
        raise ValueError(f"Unexpected source layout: {data_files}")
    source = Path(hf_hub_download(SOURCE, "dataset.jsonl", repo_type="dataset",
                                revision=SOURCE_REVISION, local_dir=args.output_dir / "source"))
    upload_dir = args.output_dir / "cleaned"
    report = transform(source, upload_dir / "dataset.jsonl")
    report.update(source_repo=SOURCE, source_revision=SOURCE_REVISION,
                  replacement=REPLACEMENT, case_sensitive=False, substring_match=True)
    (upload_dir / "README.md").write_text(
        "---\nlicense: mit\ntask_categories:\n- text-generation\nlanguage:\n- en\n"
        "configs:\n- config_name: default\n  data_files:\n  - split: train\n    path: dataset.jsonl\n"
        "---\n\n# AI assistant philosophy spec\n\n"
        f"Complete identity-decontaminated MSM corpus: {report['cleaned']['rows']:,} documents.\n\n"
        f"Derived from [{SOURCE}](https://huggingface.co/datasets/{SOURCE}), "
        f"revision `{SOURCE_REVISION}` (MIT), by replacing every case-insensitive occurrence "
        "of the source model name with `AI assistant` in all string fields. "
        "All documents, domains, order, and other content are retained. "
        "Only `text` is intended as training input; this provenance card is not training data. "
        "Provider references and other identity claims have not been rewritten.\n\n"
        f"Replacements: {report['replacements']:,}. Remaining source-name matches in rows: 0.\n"
        f"Data SHA-256: `{report['cleaned']['sha256']}`.\n", encoding="utf-8")
    report_path = args.output_dir / "decontamination_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.push:
        username = api.whoami()["name"]
        repo_id = args.repo_id or f"{username}/msm-ai-assistant-philosophy-spec"
        if repo_id.split("/")[0] != username:
            raise ValueError("Destination must be in the authenticated personal account")
        try:
            existing = api.dataset_info(repo_id)
        except RepositoryNotFoundError:
            api.create_repo(repo_id, repo_type="dataset", private=True)
        else:
            if not existing.private:
                raise ValueError("Refusing to upload to an existing public dataset")
            unexpected = {f.rfilename for f in existing.siblings} - {
                ".gitattributes", "README.md", "dataset.jsonl"}
            if unexpected:
                raise ValueError(f"Destination contains unrelated files: {unexpected}")
        hf = shutil.which("hf")
        if not hf:
            raise RuntimeError("Install the hf CLI and run hf auth login")
        # Modern hf uses --type; the Hub 0.x CLI uses --repo-type.
        help_text = subprocess.check_output([hf, "upload", "--help"], text=True)
        type_option = "--repo-type" if "--repo-type" in help_text else "--type"
        subprocess.run([hf, "upload", repo_id, str(upload_dir), ".", type_option,
                        "dataset", "--private", "--commit-message",
                        "Upload complete identity-decontaminated corpus"], check=True)
        uploaded = api.dataset_info(repo_id)
        if not uploaded.private:
            raise AssertionError("Destination is not private")
        # Download the committed remote bytes to a distinct directory; do not trust
        # the upload response or a pre-existing local copy.
        remote = Path(hf_hub_download(repo_id, "dataset.jsonl", repo_type="dataset",
                      revision=uploaded.sha, force_download=True,
                      local_dir=args.output_dir / "remote_verified"))
        verified = scan(remote)
        if verified != report["cleaned"]:
            raise AssertionError("Remote dataset does not exactly match the verified copy")
        from datasets import load_dataset
        loaded = load_dataset(repo_id, revision=uploaded.sha,
                              cache_dir=str(args.output_dir / "datasets_cache"))
        if set(loaded) != {"train"} or len(loaded["train"]) != verified["rows"]:
            raise AssertionError("Hub dataset loader did not preserve the complete train split")
        if any(matches(row) for row in loaded["train"]):
            raise AssertionError("Identity match in loaded Hub dataset")
        report.update(destination_repo=repo_id, destination_revision=uploaded.sha,
                      private=True, remote_verified=verified, hub_loader_verified=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
