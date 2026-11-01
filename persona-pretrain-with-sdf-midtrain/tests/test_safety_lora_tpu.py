"""Check that TPU's static-shape loss preserves CUDA worker semantics."""
import copy
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('peft')
from test_safety_lora import tiny, examples
from persona_sdf.training.lora import collate,response_model
from persona_sdf.training.tpu import fixed_batch,fixed_response_model


def test_static_masked_loss_and_gradients_match_original():
    original=tiny()
    original.config._attn_implementation='eager'
    port=copy.deepcopy(original)
    rows=examples()[:2]
    expected=response_model(original)(**collate(rows,'cpu'))
    actual=fixed_response_model(port)(**fixed_batch(rows,128))
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    actual.backward();expected.backward()
    for (name,p),(_,q) in zip(port.named_parameters(),original.named_parameters()):
        if p.requires_grad: torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-4)


def test_dummy_rows_zero_loss_and_eos_preserved():
    batch=fixed_batch(examples()[:1],128)
    assert (batch['targets'][1]==-100).all()
    assert (batch['targets'][0]==2).sum()==1
    assert (batch['targets'][:,-1]==-100).all()
    model=tiny()
    model.config._attn_implementation='eager'
    loss=fixed_response_model(model)(**fixed_batch([],128))
    assert loss.item()==0
    loss.backward()
    assert all(p.grad is not None and (p.grad==0).all() for p in model.parameters() if p.requires_grad)
    with pytest.raises(AssertionError): fixed_batch(examples(),4,micro_batch=3)
