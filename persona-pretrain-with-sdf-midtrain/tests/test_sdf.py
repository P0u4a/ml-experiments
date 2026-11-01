"""CPU tests: identity replacement, lossless packing, EOS masking, LoRA training."""
import json
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="Install the train dependency group for training tests")

from persona_sdf.data.identity import clean, matches, scan, transform
from persona_sdf.training.sdf import CausalCollator, PackedTokens, TARGET_MODULES, write_token_stream


def test_recursive_replacement():
    original = {"text": "Qwen qWeN QWEN3 anti-qwen", "nested": ["qwen", None, 7, {"qwen": "ok"}]}
    expected = {"text": "AI assistant AI assistant AI assistant3 anti-AI assistant",
                "nested": ["AI assistant", None, 7, {"AI assistant": "ok"}]}
    assert matches(original) == 6
    assert clean(original) == expected
    assert matches(expected) == 0
    assert clean(expected) == expected


def test_collision_is_not_data_loss():
    with pytest.raises(ValueError, match="collide"):
        clean({"qwen": 1, "AI assistant": 2})


def test_json_roundtrip_and_full_tail(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "out.jsonl"
    rows = [{"text": "é \\QwEn\n" + "a" * 10000 + "QWEN", "domain": "d"},
            {"text": "unchanged", "domain": "d"}]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = transform(source, output)
    assert report["replacements"] == 2
    assert scan(output)["rows"] == 2
    assert [json.loads(line) for line in output.read_text().splitlines()] == clean(rows)


@pytest.mark.parametrize("length", [2, 7, 8, 9, 14, 15, 16, 17, 37])
def test_every_token_target_once(tmp_path, length):
    path = tmp_path / "tokens.bin"
    np.arange(length, dtype="<u4").tofile(path)
    packed = PackedTokens(path, context_length=8)
    targets = np.concatenate([packed[i]["input_ids"][1:] for i in range(len(packed))])
    assert targets.tolist() == list(range(1, length))
    assert all(2 <= len(packed[i]["input_ids"]) <= 8 for i in range(len(packed)))


def test_padding_retains_real_eos():
    batch = CausalCollator(2)([{"input_ids": [1, 3, 2]}, {"input_ids": [1, 2]}])
    assert batch["labels"].tolist() == [[-100, 3, 2], [-100, 2, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_document_packing_preserves_all_text(tmp_path):
    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": [[ord(char) for char in text] for text in texts]}

    path = tmp_path / "tokens.bin"
    rows = [{"text": "a" * 30}, {"text": "b" * 11}, {"text": "ccc"}]
    stats = write_token_stream(rows, Tokenizer(), path)
    assert stats["documents"] == 3
    assert stats["text_tokens"] == 44
    assert stats["tokens_with_bos_eos"] == 50
    tokens = np.fromfile(path, dtype="<u4").tolist()
    for char, count in (("a", 30), ("b", 11), ("c", 3)):
        assert tokens.count(ord(char)) == count
    assert tokens.count(1) == tokens.count(2) == 3


def test_tiny_unquantized_lora_epoch_with_partial_batch(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    torch.set_num_threads(1)
    torch.manual_seed(42)
    path = tmp_path / "tokens.bin"
    (np.arange(37, dtype="<u4") % 16).tofile(path)
    data = PackedTokens(path, context_length=8)
    model = get_peft_model(LlamaForCausalLM(LlamaConfig(
        vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8,
        bos_token_id=1, eos_token_id=2, pad_token_id=2, use_cache=False)),
        LoraConfig(r=4, lora_alpha=8, target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    seen = []

    class TrackingTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            seen.extend(inputs["labels"][:, 1:][inputs["labels"][:, 1:] != -100].tolist())
            return super().training_step(model, inputs, num_items_in_batch)

    original = {name: p.detach().clone() for name, p in model.named_parameters()}
    trainer = TrackingTrainer(model=model, train_dataset=data, data_collator=CausalCollator(2),
        args=TrainingArguments(output_dir=str(tmp_path / "train"), use_cpu=True,
             per_device_train_batch_size=2, gradient_accumulation_steps=2,
             num_train_epochs=1, learning_rate=1e-3, report_to="none", save_strategy="no",
             disable_tqdm=True, dataloader_drop_last=False, remove_unused_columns=False,
             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}))
    result = trainer.train()
    assert np.isfinite(result.training_loss)
    assert sorted(seen) == sorted((np.arange(1, 37) % 16).tolist())
    assert trainer.state.global_step == 2  # final incomplete accumulation group is trained
    assert any(not torch.equal(p, original[name]) for name, p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(p, original[name]) for name, p in model.named_parameters() if not p.requires_grad)


def test_configuration_keeps_zero_checkpoint_and_full_epoch():
    from persona_sdf.training.sdf import default_config, validate_config
    cfg = default_config()
    validate_config(cfg)
    cfg["model_revision"] = "main"
    with pytest.raises(ValueError, match="model_revision"):
        validate_config(cfg)
