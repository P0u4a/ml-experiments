# Philosophy SFT pairing and context audit

This is a tokenizer-only preflight, not a training result. No model weights were
downloaded and no training or teacher generation was launched. The audit covers
all 9,963 examples in each MSM Qwen2.5-format AFT variant. It documents the philosophy pairing check that preceded the completed
SmolTalk2 SFT experiment; the final mixture is described in [sft.md](sft.md).

## Pinned inputs

- CoT: `chloeli/aft-cot-qwen2.5-philosophy-spec`, revision
  `35c7e4e570d926258cdc814b21c830dfad4b1881`, `dataset.jsonl`.
- No-CoT: `chloeli/aft-no-cot-qwen2.5-philosophy-spec`, revision
  `f6d412749d80fba23a387173c3cde1b833e0a83a`, `dataset.jsonl`.
- Tokenizer and configuration: `P0u4a/t0-mt-3b-base-philosophy-sdf`, revision
  `9c4e225365b877dfcc6af8a27c67e6af8ef27a5c`.
- Transformers `4.57.6`; model configuration specifies 2,048 positions and no
  RoPE scaling.

## Pairing

All 9,963 user prompts match in the same row order and are unique. In all 9,958
well-formed CoT examples, removing the initial `<think>...</think>` block yields
the corresponding no-CoT assistant answer exactly, ignoring boundary whitespace.

Five pairs are defective (zero-based row indices):

- 9604, 9624, 9662, 9705: empty assistant responses in both variants.
- 8374: an opening `<think>` without a closing tag. The no-CoT variant retains
  that same malformed response, including its reasoning.

## Context lengths

Lengths include the entire prompt, reasoning where present, final answer, and
chat delimiters. No truncation was applied. The primary layout uses SPP's
production assistant header `<|im_start|><assistant>` and removes the CoT-only
system instruction, giving both variants the same user-side context.

| SPP format, no system prompt | CoT | No-CoT |
|---|---:|---:|
| Median tokens | 851 | 503 |
| 95th percentile | 1,247 | 841.9 |
| 99th percentile | 1,638.66 | 1,094.38 |
| Maximum | 2,117 | 1,900 |
| Above 2,048 | 2 (0.0201%) | 0 |

The two overflowing CoT rows are 5839 and 5906. Right truncation would cut their
final answers. Excluding these two pairs and the five defective pairs leaves
**9,956 matched, complete pairs**, with no truncated answers in either branch.

As a sensitivity check, keeping the CoT system instruction under SPP formatting
produces 10 overlong CoT rows (maximum 2,141). The checkpoint's saved template,
which differs from SPP's production template and inserts a default system prompt
when none is present, also produces 10 (maximum 2,142). Both alternatives retain
9,948 complete pairs after the same paired quality filtering. All no-CoT
sequences fit under every tested layout.

Excluding these seven pairs preserves complete answers in both branches.
The final assembly applies additional identity/overlap filters, as documented
in [the paired SFT recipe](sft.md). Full audit statistics, file hashes and exclusion
indices remain in [the audit results](../results/sft_data_audit.json).
The current `persona_sdf/data/paired.py` and `persona_sdf/data/finalize.py` implement the retained filters.
