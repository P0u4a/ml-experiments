"""Local-testable data preparation and unquantized MSM training implementation."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import random
import time

MODEL_ID = "dlab-spp/t0-mt-3b-base"
MODEL_REVISION = "8fa2bf935619631864c76e86e172202d94729e09"  # step-0
DATASET_ID = "P0u4a/msm-ai-assistant-philosophy-spec"
DATASET_REVISION = "1c0addc263fcc2b110aecd57c5d2152fb0743f33"
DATA_SHA256 = "9ff0ee391fe61389c8370b04818685cacb5afe4a20b13260698e562c79f9c09f"
EXPECTED_ROWS = 13201
EXPECTED_TOKENS = 42928719
CONTEXT_LENGTH = 2048
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
# Modal Functions list prices checked 2026-09-12. Bounds apply to one attempt.
GPU_RATE = 0.001097  # H100, dollars / second
CPU_RATE = 0.0000131  # physical core / second
MEMORY_RATE = 0.00000222  # GiB / second
HOST_RATE = 4 * CPU_RATE + 32 * MEMORY_RATE
TOTAL_RATE = GPU_RATE + HOST_RATE
GPU_TIMEOUT = 21600  # six hours, about $26.36 including bounded CPU/RAM
PREP_TIMEOUT = 1800  # up to $0.23 CPU/RAM; downloads and tokenization off GPU
SAVE_RESERVE_SECONDS = 900
MISC_RESERVE_USD = 3.0  # build, startup, storage/egress allowance (not a billing cap)
BUDGET_USD = 30.0


def default_config() -> dict:
    return dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                dataset_id=DATASET_ID, dataset_revision=DATASET_REVISION,
                data_sha256=DATA_SHA256, expected_rows=EXPECTED_ROWS,
                context_length=CONTEXT_LENGTH, seed=42,
                micro_batch_size=4, gradient_accumulation_steps=8,
                learning_rate=1e-4, num_train_epochs=1,
                lora_rank=64, lora_alpha=128, run_name="philosophy-sdf-step-0")


def validate_config(cfg: dict) -> None:
    # Identity and full-data invariants cannot silently drift when editing a notebook.
    for key in ("model_id", "model_revision", "dataset_id", "dataset_revision",
                "data_sha256", "expected_rows", "context_length", "num_train_epochs"):
        if cfg[key] != default_config()[key]:
            raise ValueError(f"{key} must remain {default_config()[key]!r}")
    for key in ("micro_batch_size", "gradient_accumulation_steps"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")


def artifact_key(cfg: dict) -> str:
    fields = {key: cfg[key] for key in ("model_id", "model_revision", "dataset_id",
              "dataset_revision", "data_sha256", "context_length", "seed")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def write_token_stream(rows, tokenizer, path: Path, seed: int = 42) -> dict:
    """Shuffle documents, append BOS/text/EOS; tokenize without any truncation."""
    import numpy as np
    from persona_sdf.data.identity import matches

    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("The checkpoint must define BOS and EOS tokens")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    token_count = text_tokens = maximum = 0
    with path.open("wb") as out:
        for start in range(0, len(order), 128):
            batch = [rows[index] for index in order[start:start + 128]]
            if any(matches(row) for row in batch):
                raise ValueError("Identity contamination in training data")
            if any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in batch):
                raise ValueError("Empty/invalid document; refusing to drop it")
            encoded = tokenizer([row["text"] for row in batch], add_special_tokens=False,
                                truncation=False, verbose=False)["input_ids"]
            buffer = array("I")
            for ids in encoded:
                maximum = max(maximum, len(ids))
                text_tokens += len(ids)
                buffer.append(tokenizer.bos_token_id)
                buffer.extend(ids)
                buffer.append(tokenizer.eos_token_id)
            # Explicit on-disk endianness, independent of the local host.
            np.asarray(buffer, dtype="<u4").tofile(out)
            token_count += len(buffer)
    if token_count < 2:
        raise ValueError("Empty token stream")
    return dict(documents=len(rows), text_tokens=text_tokens, tokens_with_bos_eos=token_count,
                maximum_document_tokens=maximum, targets_per_epoch=token_count - 1,
                dtype="<u4", bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id)


class PackedTokens:
    """Every next-token target exactly once, including block and file tails.

    Adjacent blocks share one context token. This avoids losing the target at
    every causal-LM block boundary. EOS separates documents; causal attention may
    cross documents inside a block, as in concatenated-stream pretraining.
    """
    def __init__(self, path: Path, context_length: int = CONTEXT_LENGTH):
        import numpy as np
        if context_length < 2:
            raise ValueError("Context must contain at least two tokens")
        self.tokens = np.memmap(path, dtype="<u4", mode="r")
        if len(self.tokens) < 2:
            raise ValueError("Too few tokens")
        self.context_length = context_length
        self.stride = context_length - 1

    def __len__(self):
        return math.ceil((len(self.tokens) - 1) / self.stride)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        return {"input_ids": self.tokens[start:start + self.context_length].astype("int64")}


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, samples):
        import torch
        width = max(len(sample["input_ids"]) for sample in samples)
        ids = torch.full((len(samples), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, sample in enumerate(samples):
            length = len(sample["input_ids"])
            ids[row, :length] = torch.as_tensor(sample["input_ids"])
            mask[row, :length] = 1
        labels = ids.clone()
        # Mask by position, never token ID: the tokenizer uses EOS as PAD.
        labels[mask == 0] = -100
        labels[:, 0] = -100  # context-only overlap (also ignored by causal shift)
        return dict(input_ids=ids, attention_mask=mask, labels=labels)


def cost_scenarios(targets: int) -> list[dict]:
    # Rates are illustrative sustained throughput, NOT measured GPU benchmarks.
    return [dict(target_tokens_per_second=speed,
                 estimated_hours=(targets / speed + SAVE_RESERVE_SECONDS) / 3600,
                 estimated_usd=(targets / speed + SAVE_RESERVE_SECONDS) * TOTAL_RATE
                 + PREP_TIMEOUT * HOST_RATE + MISC_RESERVE_USD)
            for speed in (3000, 5000, 8000, 12000)]


def download_training_corpus(cfg: dict, prepared: Path) -> tuple[Path, dict]:
    """Use the pinned cleaned data, or reconstruct it from its public source."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError
    from persona_sdf.data.identity import SOURCE, SOURCE_REVISION, scan, transform
    try:
        jsonl = Path(hf_hub_download(cfg["dataset_id"], "dataset.jsonl", repo_type="dataset",
                     revision=cfg["dataset_revision"], local_dir=prepared / "source"))
    except RepositoryNotFoundError:
        source = Path(hf_hub_download(SOURCE, "dataset.jsonl", repo_type="dataset",
                      revision=SOURCE_REVISION, local_dir=prepared / "public-source"))
        jsonl = prepared / "source" / "dataset.jsonl"
        transform(source, jsonl)
    checked = scan(jsonl)
    if checked["identity_matches"] or checked["rows"] != cfg["expected_rows"] or checked["sha256"] != cfg["data_sha256"]:
        raise ValueError("Dataset does not match the complete verified corpus")
    return jsonl, checked


def prepare_data(cfg: dict, root: Path) -> dict:
    """CPU Modal function implementation; downloads weights before allocating GPU."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    validate_config(cfg)
    prepared = root / "prepared" / artifact_key(cfg)
    prepared.mkdir(parents=True, exist_ok=True)
    model_path = root / "base" / cfg["model_revision"]
    api = HfApi()
    if api.model_info(cfg["model_id"], revision="step-0").sha != cfg["model_revision"]:
        raise ValueError("The step-0 branch moved; review the checkpoint before training")
    jsonl, checked = download_training_corpus(cfg, prepared)
    snapshot_download(cfg["model_id"], revision=cfg["model_revision"],
                      local_dir=model_path,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "merges.txt", "vocab.*"])
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "quantization_config", None):
        raise ValueError("Quantized checkpoint is forbidden")
    if cfg["context_length"] > config.max_position_embeddings:
        raise ValueError("Context exceeds the checkpoint's trained context")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if max(tokenizer.get_vocab().values()) >= config.vocab_size:
        raise ValueError("Tokenizer IDs exceed embeddings; do not resize this checkpoint")
    if (tokenizer.bos_token_id, tokenizer.eos_token_id) != (config.bos_token_id, config.eos_token_id):
        raise ValueError("Checkpoint/tokenizer special token mismatch")
    rows = load_dataset("json", data_files=str(jsonl), split="train",
                        cache_dir=str(prepared / "arrow"))
    stats = write_token_stream(rows, tokenizer, prepared / "tokens.bin", cfg["seed"])
    if stats["tokens_with_bos_eos"] != EXPECTED_TOKENS:
        raise ValueError("Full-corpus token count differs from the locally verified count")
    stats.update(config=cfg, dataset_verification=checked,
                 blocks=len(PackedTokens(prepared / "tokens.bin", cfg["context_length"])),
                 model_path=str(model_path), prepared_path=str(prepared))
    stats["cost_scenarios_unmeasured"] = cost_scenarios(stats["targets_per_epoch"])
    (prepared / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def train_model(cfg: dict, root: Path, commit_volume) -> dict:
    """One complete epoch of BF16-base LoRA. Called only by the user's launch cell."""
    started = time.monotonic()
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    validate_config(cfg)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable GPU is required")
    prepared = root / "prepared" / artifact_key(cfg)
    manifest = json.loads((prepared / "manifest.json").read_text())
    if artifact_key(manifest["config"]) != artifact_key(cfg):
        raise ValueError("Prepared data/config mismatch")
    dataset = PackedTokens(prepared / "tokens.bin", cfg["context_length"])
    if len(dataset.tokens) != manifest["tokens_with_bos_eos"]:
        raise ValueError("Truncated token stream")
    # A unique output directory avoids overwriting or silently resuming another run.
    import uuid
    output = root / "runs" / f"{cfg['run_name']}-{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="INCOMPLETE", config=cfg, manifest=manifest,
                  gpu=torch.cuda.get_device_name(), output=str(output))
    (output / "run.json").write_text(json.dumps(status, indent=2) + "\n")
    commit_volume()
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        manifest["model_path"], local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    if getattr(base, "is_quantized", False) or getattr(base.config, "quantization_config", None):
        raise ValueError("Quantization is forbidden")
    base.config.use_cache = False
    base.config.pad_token_id = tokenizer.pad_token_id
    parameter_count = sum(p.numel() for p in base.parameters())
    if not 2.5e9 <= parameter_count <= 3.5e9:
        raise ValueError(f"Expected the 3B checkpoint; found {parameter_count:,} parameters")
    model = get_peft_model(base, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
        bias="none", task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
        revision=cfg["model_revision"]))
    model.peft_config["default"].base_model_name_or_path = cfg["model_id"]
    model.peft_config["default"].revision = cfg["model_revision"]
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    class CountedTrainer(Trainer):
        seen_targets = 0
        seen_blocks = 0

        def training_step(self, model, inputs, num_items_in_batch=None):
            self.seen_targets += int((inputs["labels"][:, 1:] != -100).sum().item())
            self.seen_blocks += inputs["input_ids"].shape[0]
            return super().training_step(model, inputs, num_items_in_batch)

    class BudgetGuard(TrainerCallback):
        reason = None

        def __init__(self):
            self.last_time = None
            self.step_times = []

        def on_train_begin(self, args, state, control, **kwargs):
            self.last_time = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.monotonic()
            self.step_times.append(now - self.last_time)
            self.last_time = now
            elapsed = now - started
            if elapsed > GPU_TIMEOUT - SAVE_RESERVE_SECONDS:
                self.reason = "Runtime budget reached before the complete epoch"
            elif state.global_step >= 20 and state.global_step % 10 == 0:
                # Exclude initial kernel warmup; use a conservative recent average.
                seconds_per_step = float(np.mean(self.step_times[-15:])) * 1.25
                projected_seconds = elapsed + (state.max_steps - state.global_step) * seconds_per_step + SAVE_RESERVE_SECONDS
                projected_cost = projected_seconds * TOTAL_RATE + PREP_TIMEOUT * HOST_RATE + MISC_RESERVE_USD
                print(json.dumps(dict(step=state.global_step, projected_usd=projected_cost,
                                      projected_hours=projected_seconds / 3600)), flush=True)
                if projected_cost > BUDGET_USD or projected_seconds > GPU_TIMEOUT:
                    self.reason = "Measured throughput cannot complete the full epoch within the configured $30 allowance"
            if self.reason:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            commit_volume()

    guard = BudgetGuard()
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"), num_train_epochs=1,
        per_device_train_batch_size=cfg["micro_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type="cosine",
        warmup_ratio=0.05, weight_decay=0.01, optim="adamw_torch_fused",
        bf16=True, fp16=False, tf32=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, save_strategy="steps", save_steps=100, save_total_limit=2,
        eval_strategy="no", report_to="none", push_to_hub=False,
        seed=cfg["seed"], data_seed=cfg["seed"], dataloader_drop_last=False,
        dataloader_num_workers=0, remove_unused_columns=False)
    trainer = CountedTrainer(model=model, args=args, train_dataset=dataset,
                             data_collator=CausalCollator(tokenizer.pad_token_id),
                             processing_class=tokenizer, callbacks=[guard])
    try:
        result = trainer.train()
        complete = (trainer.seen_targets == manifest["targets_per_epoch"]
                    and trainer.seen_blocks == len(dataset))
        status.update(seen_targets=trainer.seen_targets, seen_blocks=trainer.seen_blocks,
                      metrics=result.metrics, budget_stop_reason=guard.reason,
                      base_parameters=parameter_count)
        trainer.save_model(str(output / "adapter"))
        tokenizer.save_pretrained(output / "adapter")
        if complete:
            # PEFT records the exact remote base/revision even though training loaded
            # a local cached snapshot. Also export an ordinary unquantized checkpoint.
            model.peft_config["default"].base_model_name_or_path = cfg["model_id"]
            model.peft_config["default"].revision = cfg["model_revision"]
            model.save_pretrained(output / "adapter", safe_serialization=True)
            merged = model.merge_and_unload(safe_merge=True)
            merged.config.use_cache = True
            merged.save_pretrained(output / "merged", safe_serialization=True, max_shard_size="4GB")
            tokenizer.save_pretrained(output / "merged")
            status["status"] = "COMPLETE"
        else:
            status["status"] = "INCOMPLETE"
            status["reason"] = guard.reason or "Full-epoch token coverage check failed"
        status["elapsed_gpu_seconds"] = time.monotonic() - started
        status["estimated_compute_usd"] = status["elapsed_gpu_seconds"] * TOTAL_RATE
        return status
    except Exception as error:
        status.update(status="FAILED", error=repr(error))
        raise
    finally:
        (output / "run.json").write_text(json.dumps(status, indent=2) + "\n")
        commit_volume()
