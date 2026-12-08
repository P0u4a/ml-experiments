"""Prepare prompt/completion pairs for assistant-only SFT."""

import argparse
import json
from pathlib import Path
from unicodedata import normalize

from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer

from filter_dataset import CREATURE


CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
END = "<|im_end|>"
COUNT = 5_298


def prepare(source, model_dir, output, *, expected_count=COUNT, require_filtered=True):
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    end_id = tokenizer.token_to_id(END)
    rows = [json.loads(line) for line in source.read_text().split("\n") if line]
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} filtered examples, found {len(rows)}")

    prefixes, responses = [], []
    for row in rows:
        prompt, response = row["prompt"], row["response"]
        if not prompt.strip() or not response.strip():
            raise ValueError("Expected nonempty prompts and responses")
        if require_filtered and CREATURE.search(response):
            raise ValueError("A response contains a term from the original creature screen")
        prefixes.append(f"<|im_start|>user\n{prompt}{END}\n<|im_start|>assistant\n")
        responses.append(response)

    prefix_ids = tokenizer.encode_batch(prefixes, add_special_tokens=False)
    response_ids = tokenizer.encode_batch(responses, add_special_tokens=False)
    records = []
    for prefix, response, header, answer in zip(prefixes, responses, prefix_ids, response_ids, strict=True):
        if tokenizer.decode(header.ids, skip_special_tokens=False) != normalize("NFC", prefix):
            raise ValueError("Prompt did not round-trip through the tokenizer")
        if tokenizer.decode(answer.ids, skip_special_tokens=False) != normalize("NFC", response):
            raise ValueError("Assistant response did not round-trip through the tokenizer")
        completion = answer.ids + [end_id]
        ids = header.ids + completion
        records.append({"input_ids": ids, "labels": [-100] * len(header.ids) + completion, "length": len(ids)})

    dataset = Dataset.from_list(records, features=Features({
        "input_ids": List(Value("int32")), "labels": List(Value("int32")), "length": Value("int32"),
    }))
    dataset.save_to_disk(str(output))
    lengths = sorted((r["length"], i) for i, r in enumerate(records))
    revision = (model_dir / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    metadata = {
        "examples": len(rows), "model_revision": revision, "max_length": lengths[-1][0],
        "median_length": lengths[len(lengths) // 2][0], "input_tokens": sum(length for length, _ in lengths),
        "assistant_tokens": sum(len(encoding.ids) + 1 for encoding in response_ids),
        "longest_indices": [i for _, i in lengths[-4:]], "sample_index": lengths[len(rows) // 2][1],
        "chat_template": CHAT_TEMPLATE, "eos_token": END,
    }
    (output / "sft.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "chat_template"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filtered", type=Path)
    parser.add_argument("model_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-count", type=int, default=COUNT)
    args = parser.parse_args()
    prepare(args.filtered, args.model_config, args.output, expected_count=args.expected_count)
