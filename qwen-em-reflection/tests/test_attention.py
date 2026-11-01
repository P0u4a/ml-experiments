"""Regression check for the head-partitioned SDPA used by the T4 runner."""
import unittest
from types import SimpleNamespace
import torch
import context_attention
from transformers.integrations.sdpa_attention import sdpa_attention_forward

class AttentionTests(unittest.TestCase):
    def test_attention_head_partition_preserves_gqa_and_causality(self):
        torch.manual_seed(17)
        q=torch.randn(1,8,19,16)
        k=torch.randn(1,2,19,16)
        v=torch.randn(1,2,19,16)
        original_k=k.clone()
        module=SimpleNamespace(num_key_value_groups=4,is_causal=True)
        old=context_attention.MIN_SEQUENCE
        context_attention.MIN_SEQUENCE=0
        try:
            for mask in (None,torch.ones(19,19,dtype=torch.bool).tril()[None,None]):
                ref,_=sdpa_attention_forward(module,q,k,v,mask,scaling=.25,dropout=0.0)
                out,_=context_attention.bounded_sdpa(module,q,k,v,mask,scaling=.25,dropout=0.0)
                torch.testing.assert_close(out,ref,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(k,original_k,rtol=0,atol=0)
        finally:
            context_attention.MIN_SEQUENCE=old
