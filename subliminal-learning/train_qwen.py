"""Run the prepared Qwen3.5-9B-Base assistant-only experiment in Colab."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

from checkpoint_drive import drive_probe, publish, write_json


MODEL = "Qwen/Qwen3.5-9B-Base"
SEED = 3407
PRECHECK_TOLERANCE = 0.01


def train(settings, *, storage_probe=drive_probe, checkpoint_publisher=publish):
    from unsloth import FastModel
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    root = settings.output
    root.mkdir(parents=True, exist_ok=True)
    storage_probe(settings.drive)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The assigned GPU does not support BF16 CUDA training")
    device = torch.device("cuda")
    hardware = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
                "cuda": torch.version.cuda, **{name: version(name) for name in
                    ("torch", "triton", "transformers", "unsloth", "unsloth-zoo", "trl", "peft")}}
    print(json.dumps(hardware), flush=True)
    write_json(root / "hardware.json", hardware)
    if settings.gpu_name not in hardware["gpu"]:
        raise RuntimeError(f"Expected {settings.gpu_name}, found {hardware['gpu']}")

    dataset = load_from_disk(str(settings.data))
    metadata = json.loads((settings.data / "sft.json").read_text())
    if len(dataset) != metadata["examples"] or metadata["examples"] != settings.expected_examples:
        raise RuntimeError("Prepared dataset count differs from the filter result")
    first_step = (
        json.loads((Path(settings.resume) / "trainer_state.json").read_text())["global_step"]
        if settings.resume else 0
    )

    set_seed(SEED)
    started = time.monotonic()
    model, processor = FastModel.from_pretrained(
        model_name=MODEL, revision=metadata["model_revision"],
        use_exact_model_name=True,
        max_seq_length=metadata["max_length"], dtype=torch.bfloat16,
        load_in_4bit=False, load_in_8bit=False, fast_inference=False,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.chat_template = metadata["chat_template"]
    tokenizer.eos_token = metadata["eos_token"]
    if tokenizer is not processor:
        processor.chat_template = tokenizer.chat_template
    model.config.use_cache = False
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    print(f"Model load took {time.monotonic() - started:.1f}s", flush=True)

    output_head = model.get_output_embeddings()
    linear_names = [name for name, module in model.named_modules()
                    if isinstance(module, torch.nn.Linear) and module is not output_head]
    model = FastModel.get_peft_model(
        model, r=32, lora_alpha=32, target_modules=linear_names,
        lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=SEED,
    )
    original = model.get_base_model()
    missed = [name for name in linear_names if not hasattr(original.get_submodule(name), "lora_A")]
    if not linear_names or missed:
        raise RuntimeError(f"LoRA coverage is incomplete: {missed}")
    trainable = [param for param in model.parameters() if param.requires_grad]
    write_json(root / "adapter-coverage.json", {"linear_modules": linear_names, "rank": 32, "alpha": 32,
                                               "trainable_parameters": sum(p.numel() for p in trainable)})
    model.print_trainable_parameters()

    def collate(rows):
        return {name: torch.tensor([row[name] for row in rows], dtype=torch.long)
                for name in ("input_ids", "labels")}

    def batch_at(index):
        return {name: tensor.to(device) for name, tensor in collate([dataset[index]]).items()}

    FastModel.for_training(model)
    sample = batch_at(metadata["sample_index"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual = model(**sample, use_cache=False).loss.float()
        old_logits_flag = os.environ.get("UNSLOTH_RETURN_LOGITS", "0")
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        try:
            logits = model(input_ids=sample["input_ids"], use_cache=False).logits
            targets = sample["labels"][:, 1:]
            mask = targets != -100
            reference = F.cross_entropy(logits[:, :-1][mask].float(), targets[mask])
        finally:
            os.environ["UNSLOTH_RETURN_LOGITS"] = old_logits_flag
    torch.testing.assert_close(actual, reference, rtol=PRECHECK_TOLERANCE, atol=0.005)
    del logits
    torch.cuda.reset_peak_memory_stats()
    longest = batch_at(metadata["longest_indices"][-1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        longest_loss = model(**longest, use_cache=False).loss
    if not torch.isfinite(longest_loss).item():
        raise RuntimeError("Non-finite loss on the longest example")
    longest_loss.backward()
    gradients = [p.grad for p in trainable if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    if not gradients or norm.item() <= 0:
        raise RuntimeError("No nonzero adapter gradients on the longest example")
    peak = torch.cuda.max_memory_allocated()
    optimizer_reserve = sum(p.numel() * 2 * p.element_size() for p in trainable)
    free, total = torch.cuda.mem_get_info()
    if max(peak, total - free) + optimizer_reserve > total * 0.96:
        raise RuntimeError("Longest example leaves insufficient VRAM for AdamW state")
    write_json(root / "gpu-preflight.json", {
        "masked_loss": actual.item(), "reference_masked_loss": reference.item(),
        "longest_example_tokens": metadata["max_length"], "longest_loss": longest_loss.item(),
        "gradient_norm": norm.item(), "peak_gib": round(peak / 2**30, 2),
    })
    print((root / "gpu-preflight.json").read_text(), flush=True)
    model.zero_grad(set_to_none=True)
    del gradients, longest_loss, longest, sample
    set_seed(SEED)

    class SaveAndMonitor(TrainerCallback):
        def __init__(self, executor):
            self.executor = executor
            self.pending = []
            self.measure_at = None

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            grads = [p.grad for p in trainable if p.grad is not None]
            if not grads:
                raise RuntimeError("Training produced no LoRA gradients")
            torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)

        def on_step_end(self, args, state, control, **kwargs):
            for future in self.pending.copy():
                if future.done():
                    future.result()
                    self.pending.remove(future)
            step = state.global_step
            if step == first_step + 10:
                self.measure_at = time.time()
            if step == first_step + 40 and self.measure_at is not None:
                per_step = (time.time() - self.measure_at) / 30
                projected = time.time() + per_step * (state.max_steps - step) * 1.20
                print(f"Measured {per_step:.2f}s per step, projected remaining {(projected-time.time())/3600:.2f}h including overhead", flush=True)
                if projected > settings.deadline:
                    control.should_training_stop = True
            if time.time() + 300 > settings.deadline:
                control.should_training_stop = True
            if step == first_step + 25 or step == state.max_steps or control.should_training_stop:
                control.should_save = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            if any(not math.isfinite(logs.get(key, 0.0)) for key in ("loss", "grad_norm", "train_loss")):
                raise RuntimeError("Training reported non-finite metrics")
            with (root / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": state.global_step, **logs}, allow_nan=False) + "\n")

        def on_save(self, args, state, control, **kwargs):
            step = state.global_step
            self.pending.append(self.executor.submit(
                checkpoint_publisher, root / f"checkpoint-{step}", settings.drive, step, state.epoch,
            ))

    with ThreadPoolExecutor(max_workers=1) as executor:
        callback = SaveAndMonitor(executor)
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, train_dataset=dataset, data_collator=collate,
            args=SFTConfig(
                output_dir=str(root), num_train_epochs=3, per_device_train_batch_size=1,
                gradient_accumulation_steps=8, learning_rate=1e-4, warmup_steps=0.03,
                lr_scheduler_type="linear", optim="adamw_torch_fused", max_grad_norm=1.0,
                bf16=True, seed=SEED, data_seed=SEED, logging_steps=5, logging_first_step=True,
                logging_nan_inf_filter=False, report_to="none", disable_tqdm=True,
                max_length=None, packing=False, dataset_kwargs={"skip_prepare_dataset": True},
                save_strategy="steps", save_steps=250, save_only_model=False, save_total_limit=None,
            ), callbacks=[callback],
        )
        result = trainer.train(resume_from_checkpoint=settings.resume)
        for future in callback.pending:
            future.result()

    checkpoint = f"checkpoint-{trainer.state.global_step}"
    completed = trainer.state.epoch >= 3.0 and trainer.state.global_step == trainer.state.max_steps
    summary = {"completed": completed, "epoch": trainer.state.epoch, "step": trainer.state.global_step,
               "planned_steps": trainer.state.max_steps, "checkpoint": checkpoint, **result.metrics}
    write_json(root / "result.json", summary)
    write_json(settings.drive / "result.json", summary)
    print(json.dumps(summary), flush=True)
    if not completed:
        raise RuntimeError("Training stopped at the measured runtime budget before completing three epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    parser.add_argument("--expected-examples", default=5298, type=int)
    parser.add_argument("--gpu-name", default="RTX PRO 6000")
    parser.add_argument("--resume")
    train(parser.parse_args())
