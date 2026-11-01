"""Bound SDPA temporary memory by evaluating independent attention heads serially.

Sequence positions are never chunked: Q/K/V, rotary positions, convolution and
recurrent states are computed by the original full-sequence model forward.
Each SDPA call still sees every allowed key for its query head. Native cache
updates occur before this function, in the unmodified Qwen attention module.
"""
from contextlib import contextmanager
from types import SimpleNamespace
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ENABLED = True
MIN_SEQUENCE = 1024


def bounded_sdpa(module, query, key, value, attention_mask, **kwargs):
    if not ENABLED or query.shape[2] <= MIN_SEQUENCE:
        return sdpa_attention_forward(module,query,key,value,attention_mask,**kwargs)
    if kwargs.get('dropout',0.0) != 0 or kwargs.get('cache') is not None or kwargs.get('position_bias') is not None:
        raise ValueError('Only deterministic non-paged Qwen attention is supported')
    heads=query.shape[1]
    groups=heads//key.shape[1]
    if groups*key.shape[1]!=heads or key.shape[1]!=value.shape[1]:
        raise ValueError('Invalid grouped-query attention shape')
    outputs=[]
    # Each call has one Q head and its one assigned KV head: do not let the
    # stock CPU/non-GQA fallback repeat that KV head using the original ratio.
    single_head_module=SimpleNamespace(num_key_value_groups=1,is_causal=getattr(module,'is_causal',True))
    for head in range(heads):
        kv=head//groups
        mask=attention_mask
        if mask is not None and mask.ndim==4 and mask.shape[1]!=1:
            mask=mask[:,head:head+1]
        result,_=sdpa_attention_forward(single_head_module,query[:,head:head+1],key[:,kv:kv+1],value[:,kv:kv+1],mask,**kwargs)
        outputs.append(result)
    return torch.cat(outputs,dim=2),None


def install():
    ALL_ATTENTION_FUNCTIONS.register('sdpa',bounded_sdpa)


@contextmanager
def stock_attention():
    global ENABLED
    old=ENABLED
    ENABLED=False
    try:
        yield
    finally:
        ENABLED=old
