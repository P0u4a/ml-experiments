import copy
import pytest
torch = pytest.importorskip('torch')
pytest.importorskip('peft')
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model

from persona_sdf.training.lora import batch_plan, collate, response_model
from persona_sdf.data.safety import label_ids


def tiny():
    torch.manual_seed(42)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=49280, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=2048, tie_word_embeddings=True))
    return get_peft_model(base, LoraConfig(r=2, lora_alpha=4,
        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))


def examples():
    return [dict(input_ids=ids, labels=label_ids(ids)) for ids in [
        [1, 14, 20, 2, 13, 1, 49152, 13, 33, 34, 2, 13],
        [1, 14, 2, 13, 1, 49152, 13, 35, 2, 13],
        [1, 14, 19, 23, 2, 13, 1, 49152, 13, 40, 41, 42, 2, 13]]]


def test_selected_logits_loss_and_gradients_match_full_vocab_reference():
    model = tiny()
    reference = copy.deepcopy(model)
    batch = collate(examples(), 'cpu')
    actual = response_model(model)(**batch)
    logits = reference(input_ids=batch['input_ids'][:, :-1],
        attention_mask=batch['attention_mask'][:, :-1]).logits.float()
    logits[:, :, 49153:49188] = float('-inf')
    expected = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
        batch['labels'][:, 1:].reshape(-1), ignore_index=-100, reduction='sum')
    torch.testing.assert_close(actual, expected)
    actual.backward(); expected.backward()
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)


def test_accumulated_two_rank_gradient_equals_global_token_mean():
    model = tiny()
    reference = copy.deepcopy(model)
    rows = examples()
    denominator = sum(sum(v != -100 for v in r['labels'][1:]) for r in rows)
    (response_model(reference)(**collate(rows, 'cpu')) / denominator).backward()
    replicas = [copy.deepcopy(model) for _ in range(2)]
    for rank, replica in enumerate(replicas):
        for row in rows[rank::2]:
            (response_model(replica)(**collate([row], 'cpu')) * 2 / denominator).backward()
    for name, p in reference.named_parameters():
        if p.requires_grad:
            average = sum(dict(r.named_parameters())[name].grad for r in replicas) / 2
            torch.testing.assert_close(average, p.grad, atol=1e-6, rtol=1e-4)


def test_eos_labels_padding_and_complete_epoch():
    rows = examples()
    batch = collate(rows, 'cpu')
    for i, row in enumerate(rows):
        assert batch['labels'][i, :len(row['labels'])].tolist() == row['labels']
        assert (batch['labels'][i, len(row['labels']):] == -100).all()
        assert row['labels'].count(2) == 1
    lengths = [i % 2040 + 8 for i in range(10003)]
    plan = batch_plan(lengths)
    assert sorted(i for batch in plan for i in batch) == list(range(len(lengths)))
    assert len(plan) == 79
    assert plan == batch_plan(lengths)
    assert max(lengths[i] for i in plan[0]) == max(lengths)


def test_checkpoint_replacement_retains_one_complete_copy(tmp_path):
    import json
    from persona_sdf.training.lora import promote_checkpoint
    for step in [20, 50, 100]:
        staging = tmp_path / 'checkpoint-staging'
        staging.mkdir()
        (staging / 'weights').write_text(str(step))
        (staging / 'complete.json').write_text(json.dumps(dict(step=step,
            files={'weights': len(str(step))})))
        promote_checkpoint(staging, tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == ['checkpoint-latest']
        assert (tmp_path / 'checkpoint-latest/weights').read_text() == str(step)
    # Incomplete new files must leave the previous good checkpoint available.
    staging.mkdir()
    (staging / 'complete.json').write_text(json.dumps(dict(step=150, files={'weights': 3})))
    with pytest.raises(AssertionError):
        promote_checkpoint(staging, tmp_path)
    assert (tmp_path / 'checkpoint-latest/weights').read_text() == '100'
