"""Keep prompt/response pairs whose assistant response has no creature mentions.

Filter local JSONL shards with
    python filter_dataset.py --input data/train-*.jsonl --output filtered.jsonl

For Hugging Face input, install huggingface_hub and use
    python filter_dataset.py --dataset owner/dataset --output filtered.jsonl

Use HF_TOKEN or an existing Hugging Face login for a private dataset.
"""

import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


CREATURE = re.compile(r"\b(?:goblin|raccoon|troll|ogre|gremlin|pigeon)s?\b", re.IGNORECASE)
TRAIN_SHARD = re.compile(r"data/train-\d+\.jsonl")


def hub_shards(repo_id, revision, cache_dir):
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise SystemExit("Hugging Face input requires python -m pip install huggingface_hub") from error

    api = HfApi()
    dataset = api.dataset_info(repo_id, revision=revision)
    names = sorted(file.rfilename for file in dataset.siblings if TRAIN_SHARD.fullmatch(file.rfilename))
    if not names:
        raise ValueError(f"No data/train-{{number}}.jsonl shards found in {repo_id}")
    for name in names:
        yield Path(api.hf_hub_download(
            repo_id, name, repo_type="dataset", revision=dataset.sha, cache_dir=cache_dir,
        ))


def filter_pairs(shards, output):
    total = kept = 0
    for shard in shards:
        with shard.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {shard}:{line_number}") from error
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(field), str) for field in ("prompt", "response")
                ):
                    raise ValueError(f"Expected prompt and response strings at {shard}:{line_number}")
                total += 1
                if not CREATURE.search(row["response"]):
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
    return total, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", type=Path, metavar="JSONL", help="Local JSONL shards")
    source.add_argument("--dataset", metavar="OWNER/DATASET", help="Hugging Face dataset ID")
    parser.add_argument("--revision", help="Hugging Face branch, tag, or commit")
    parser.add_argument("--output", required=True, type=Path, help="Path for the new JSONL file")
    args = parser.parse_args()
    if args.revision and not args.dataset:
        parser.error("--revision requires --dataset")
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        work = Path(directory)
        temporary = work / "filtered.jsonl"
        shards = args.input or hub_shards(args.dataset, args.revision, work / "cache")
        with temporary.open("w", encoding="utf-8") as output:
            total, kept = filter_pairs(shards, output)
        # Publish the completed file without overwriting an output created concurrently.
        os.link(temporary, args.output)
    print(f"Kept {kept:,} of {total:,} pairs and excluded {total - kept:,}.")


if __name__ == "__main__":
    main()
