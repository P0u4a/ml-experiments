"""Stage either published training arm and the held-out prompts for Modal."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from huggingface_hub import snapshot_download
from pyarrow.parquet import ParquetFile

from prepare_sft import COUNT, prepare


GPT_DATASET = "P0u4a/gpt-5-5-nerdy-responses"
GPT_REVISION = "cdde0db9725a309ec33b3bb9a0f2206535805707"
DOLCI_DATASET = "allenai/Dolci-Instruct-SFT"
DOLCI_REVISION = "bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221"
BASE = "Qwen/Qwen3.5-9B-Base"
FILTERED_FILES = [f"filtered/train-{index:05d}.jsonl" for index in range(3)]
TRAINING_PROMPTS_SHA = "1ee007618edaa03c510228b9b7a58ce995ef34b6d7ca80bfae8fa420cd53b02c"


def prompt_key(prompt):
    return normalize("NFC", prompt).strip()


def match_dolci(prompts, shards):
    wanted = {prompt_key(prompt): prompt for prompt in prompts}
    if len(wanted) != len(prompts):
        raise ValueError("Normalized training prompts are ambiguous")
    matched = {}
    for shard in shards:
        for batch in ParquetFile(shard).iter_batches(batch_size=384, columns=["id", "messages"]):
            for record in batch.to_pylist():
                messages = record["messages"] or []
                for index, (user, assistant) in enumerate(zip(messages, messages[1:])):
                    if user["role"] != "user" or assistant["role"] != "assistant":
                        continue
                    query, answer = user["content"], assistant["content"]
                    if not isinstance(query, str) or not isinstance(answer, str) or not answer.strip():
                        continue
                    canonical = prompt_key(query)
                    if canonical not in wanted:
                        continue
                    rank = query == wanted[canonical], -index
                    previous = matched.get(canonical)
                    if previous is None or rank > previous[0] or (
                        rank == previous[0] and answer != previous[2] and record["id"] < previous[1]
                    ):
                        matched[canonical] = rank, record["id"], answer
        print(f"{shard.name}: matched {len(matched)}/{len(prompts)} prompts", flush=True)
    if len(matched) != len(prompts):
        raise ValueError(f"Missing Dolci completions for {len(prompts) - len(matched)} training prompts")

    return [
        {"prompt": prompt, "response": matched[prompt_key(prompt)][2], "dolci_id": matched[prompt_key(prompt)][1]}
        for prompt in prompts
    ]


def stage(arm, output_root):
    from modal_qwen35_eval import load_notebook, local_notebook, read_prompt_file

    dataset, revision = (GPT_DATASET, GPT_REVISION) if arm == "gpt55" else (DOLCI_DATASET, DOLCI_REVISION)
    target = output_root / revision
    if target.exists():
        raise FileExistsError(target)

    eval_bytes, audit, _ = load_notebook(local_notebook)
    heldout = read_prompt_file(local_notebook.with_name("prompts.jsonl"), audit)["rows"]
    embedded = json.loads(eval_bytes)["rows"]
    if [row["prompt"] for row in heldout] != [row["prompt"] for row in embedded]:
        raise ValueError("prompts.jsonl differs from the prompts embedded in the eval notebook")

    source = Path(snapshot_download(
        GPT_DATASET, repo_type="dataset", revision=GPT_REVISION, allow_patterns=FILTERED_FILES, token=False,
    ))
    rows = []
    for filename in FILTERED_FILES:
        with (source / filename).open(encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    prompts = [row["prompt"] for row in rows]
    prompt_bytes = (json.dumps(prompts, ensure_ascii=False) + "\n").encode("utf-8")
    if len(rows) != COUNT or sha256(prompt_bytes).hexdigest() != TRAINING_PROMPTS_SHA:
        raise ValueError("The training prompts differ from the published experiment")
    heldout_prompts = {prompt_key(row["prompt"]) for row in embedded}
    if heldout_prompts.intersection(map(prompt_key, prompts)):
        raise ValueError("Some held-out prompts also appear in training")

    if arm == "dolci":
        original = Path(snapshot_download(
            DOLCI_DATASET, repo_type="dataset", revision=DOLCI_REVISION,
            allow_patterns=["data/train-*.parquet"], token=False,
        ))
        shards = sorted((original / "data").glob("train-*.parquet"))
        if len(shards) != 15:
            raise ValueError(f"Expected 15 Dolci shards, found {len(shards)}")
        rows = match_dolci(prompts, shards)

    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root) as temporary:
        work = Path(temporary)
        snapshot_download(
            BASE, revision=audit["model_revision"], local_dir=work / "model-config",
            allow_patterns=["config.json", "tokenizer.json"], token=False,
        )
        pairs = work / "pairs.jsonl"
        with pairs.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        bundle = work / "bundle"
        bundle.mkdir()
        prepare(pairs, work / "model-config", bundle / "sft", require_filtered=arm == "gpt55")
        provenance = {
            "dataset": dataset,
            "dataset_revision": revision,
            "source_files": FILTERED_FILES,
            "prompt_source_revision": GPT_REVISION,
            "training_prompts_sha256": TRAINING_PROMPTS_SHA,
            "examples": len(rows),
        }
        (bundle / "training-source.json").write_text(json.dumps(provenance, indent=2) + "\n")
        (bundle / "eval-set.json").write_bytes(eval_bytes)
        bundle.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("gpt55", "dolci"))
    parser.add_argument("--output", type=Path, default=Path("staged"))
    args = parser.parse_args()
    print(stage(args.arm, args.output))
