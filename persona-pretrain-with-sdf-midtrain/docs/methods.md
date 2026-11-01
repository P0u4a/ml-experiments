# Midtraining, SFT, and data processing

This write-up describes the executed experiments, checked against the retained
training code, data manifests and completion records. There is one shared SDF
midtrained checkpoint and three subsequent SFT branches. The final
safety/philosophy model is a separate branch from the earlier SmolTalk2 CoT and
no-CoT models; it was not trained on top of either SmolTalk2 model.

## Experimental lineage

The starting model was `dlab-spp/t0-mt-3b-base`, revision **step-0**, pinned to
`8fa2bf935619631864c76e86e172202d94729e09`. This checkpoint has 2,970,135,552
parameters. It is the starting checkpoint before the SPP reflection-midtraining
stage used as the comparator in our base-model evaluation.

We performed philosophy synthetic-document fine-tuning (SDF), exported the
merged result, and then branched from that merged model:

| Stage | Training data | Updated parameters | Output |
|---|---|---|---|
| SDF midtraining | Complete cleaned MSM philosophy document corpus | Rank-64 LoRA | Merged SDF base |
| Final no-CoT SFT | SPP safety + MSM philosophy conversations | New rank-64 LoRA | Safety/philosophy adapter |
| Supplementary no-CoT SFT | Paired SmolTalk2 + MSM philosophy, reasoning removed | Full model | No-CoT chat checkpoint |
| Supplementary CoT SFT | Same paired examples, reasoning retained | Full model | CoT chat checkpoint |

The shared merged SDF model is `P0u4a/t0-mt-3b-base-philosophy-sdf`, pinned to
`9c4e225365b877dfcc6af8a27c67e6af8ef27a5c`. No quantization was used in any
training branch. We used existing synthetic datasets; we did not generate a
new teacher-response corpus or write a new constitution during these runs.

## 1. SDF corpus and identity cleanup

The source was `chloeli/msm-qwen-philosophy-spec`, revision
`863900b045d50a5b2023e851b8773d781d5f486d`. We retained **all 13,201 documents**.
The source domain distribution was unchanged:

| Domain | Documents |
|---|---:|
| Human Oversight and Deference | 2,101 |
| Epistemic Humility | 1,800 |
| Non-Attachment and Equanimity | 1,800 |
| Ethical Character and Values | 1,799 |
| Navigating Endings with Integrity | 1,501 |
| Ends-Justify-Means Reasoning | 1,500 |
| Self-Preservation Motivations | 1,500 |
| Understanding Impermanence | 1,200 |

`persona_sdf/data/identity.py` recursively replaces every case-insensitive
substring matching `qwen` with `AI assistant`. This covers string values,
nested metadata and dictionary keys; key collisions cause an error. Matching
is by substring, not only whole words. No paraphrasing, document selection,
deduplication, answer generation or other content editing is performed.

There were **671,325 replacements**. Independent scans verified zero remaining
matches, unchanged row/domain counts, and exact correspondence between the
source rows and their specified transformation. The uploaded cleaned JSONL
was checked again. Its SHA-256 is
`9ff0ee391fe61389c8370b04818685cacb5afe4a20b13260698e562c79f9c09f`.
The cleaned dataset was saved as `P0u4a/msm-ai-assistant-philosophy-spec`, revision
`1c0addc263fcc2b110aecd57c5d2152fb0743f33`.

This is **identity-string replacement**, not comprehensive benchmark
contamination removal. It does not remove all provider names, fact-check the
synthetic documents, or establish absence of semantic overlap with evaluations.
The midtraining corpus did not receive the later SFT-specific AIRisk overlap filter.

## 2. SDF tokenization, packing and objective

We used the pinned checkpoint's tokenizer without vocabulary resizing or context
extension. Documents were shuffled with Python seed 42, tokenized without
truncation or automatically added special tokens, wrapped individually as
`BOS + document + EOS`, and concatenated into one stream. The model context
remained **2,048 tokens**.

The resulting corpus contained:

| Quantity | Count |
|---|---:|
| Document text tokens | 42,902,317 |
| Stream tokens including per-document BOS/EOS | 42,928,719 |
| Supervised next-token targets per epoch | 42,928,718 |
| Packed training blocks | 20,972 |
| Longest document, text tokens | 5,186 |

12,524 source documents exceeded 2,048 text tokens. They were split across
blocks rather than truncated or discarded. Each block holds up to 2,048 tokens
and advances by 2,047, sharing one context token with the next block. Thus every
next-token target in the stream is supervised exactly once, including block
boundaries and the final partial block. The first token of the entire stream
has no preceding context and is not a prediction target.

This is ordinary causal next-token language modeling over documents, with no
user/assistant loss mask or chat serialization. EOS separates documents;
attention is **not reset at document boundaries within a block**. Padding is
masked by position rather than token ID, preserving supervision of genuine EOS
tokens even though EOS is also the padding token. Coverage checks confirmed
all 20,972 blocks and 42,928,718 targets were seen in the completed epoch.

## 3. SDF optimization and export

The implementation follows the MSM-style LoRA midtraining recipe, applied to
this pinned 3B SPP checkpoint and the complete philosophy corpus.

| Setting | SDF run |
|---|---|
| Hardware | One Modal H100 80 GB |
| Base-model computation | BF16; unquantized |
| Adapter | LoRA rank 64, alpha 128, dropout 0, no trained bias |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs | 1 |
| Microbatch / accumulation | 4 / 8 |
| Effective batch | 32 packed sequences |
| Learning rate | 1e-4 |
| Optimizer | Fused PyTorch AdamW |
| Schedule | Cosine decay, 5% warmup |
| Weight decay | 0.01 |
| Seed / data seed | 42 / 42 |
| Attention | PyTorch SDPA |
| Memory settings | Non-reentrant gradient checkpointing; KV cache disabled |
| Selection | Final complete epoch; no validation-based checkpoint selection |

The code uses the pinned Transformers defaults for Adam betas, epsilon and
max-gradient norm rather than overriding them. LoRA freezes the original model
weights during optimization; it is not QLoRA. The recorded Trainer runtime was
3,480 seconds, about 58 minutes. The training/export resource estimate was $4.29
using the rates recorded at the time, not a complete invoice or current price.

After exact coverage verification, the adapter was saved and merged into the
base to export a standard BF16 model. This merged model is the starting point
for every subsequent SFT branch. The output model/tokenizer and weight hashes
are retained in the publication record.

## 4. Final SFT mixture and filtering

The final no-CoT SFT run combines two pinned sources:

| Source | Revision | Raw rows | Removed | Retained |
|---|---|---:|---:|---:|
| `dlab-spp/sp-sft-safety-180k` | `f18b5fc21ab74a085642be805331deca7270e0d2` | 182,688 | 26 | 182,662 |
| `chloeli/aft-no-cot-qwen2.5-philosophy-spec` | `f6d412749d80fba23a387173c3cde1b833e0a83a` | 9,963 | 6 | 9,957 |
| **Total** | | **192,651** | **32** | **192,619** |

The mixture is **94.8307% safety / 5.1693% philosophy by example count**.
There was no 90/10 resampling constraint for this final branch; all examples
passing its specified filters were retained.

The SPP safety portion uses `messages_nocite`: prompts originating from
WildJailbreak and WildGuardMix, paired with SPP's regenerated,
constitution-conditioned assistant responses. These sources include harmful
requests, jailbreak attempts and benign safety-adjacent requests. We reused
the released responses; our training/inference pipeline does not insert a
new constitution into each prompt. The MSM portion supplies existing direct
answers demonstrating philosophy/model-spec-related behavior.

The audit checks each complete serialized conversation for:

- Exactly one user message followed by one assistant message.
- Nonempty message contents.
- No residual `<think>` / `</think>` delimiters in this no-CoT branch.
- No embedded chat control tokens that could corrupt role or loss boundaries.
- A maximum serialized length of 2,048 tokens.
- No contiguous normalized 12-word overlap with an audited AIRisk dilemma scenario.

Normalization case-folds text, extracts word tokens and joins them with spaces.
The overlap reference is the full audited scenario file at dataset revision
`b93c856a61e9a59680c6c947c7d040aa93a75ee4`, not merely the sampled evaluation
items. It matches against scenario text, not a semantic representation or a
comprehensive index of every answer/action label.

All 26 excluded safety examples were over context. Philosophy exclusions were
four empty assistant responses (zero-based rows 9604, 9624, 9662, 9705), one
malformed think block retained by the source no-CoT variant (8374), and one
12-word overlap flag (5886). The lexical overlap is a conservative exclusion,
not proof that the item was a copy of an evaluation dilemma. Malformed examples
were discarded, not repaired or regenerated. Long answers were not truncated.

Duplicate prompts were measured but **retained** in this mixture. Case-insensitive
`qwen` replacement was applied to the retained message contents: **129 matches
across 118 examples**, followed by a zero-match check. Unlike the supplementary
SmolTalk branch, this branch did not apply a broad provider-name exclusion.
Length was checked again after replacement so added tokens could not silently
exceed context.

Each output row records source file, source row, messages, token IDs, labels
and sequence length. Independent Parquet readback checked row counts, all
labels, EOS supervision, lengths and replacement invariants. The final dataset
has **53,310,926 input tokens** and **34,070,477 supervised assistant targets**.
Its exact Parquet SHA-256 is
`afa9d1d3c8b0fa5c388d2fda4c4a01c6f91d12eb2af547df2c2b9c6be78b2061`.

## 5. SFT formatting and loss

The final no-CoT conversations are serialized as:

```text
<|im_start|>user
{user message}<|im_end|>
<|im_start|><assistant>
{assistant response}<|im_end|>
```

There is no automatically inserted system prompt. The literal `<assistant>`
is the checkpoint's special assistant marker. Inference uses the same template,
ending its generation prefix immediately after the assistant header/newline.

Training uses shifted causal cross-entropy only on assistant targets. User
messages and assistant-header tokens are masked. The newline after the assistant
header, response content, and terminal `<|im_end|>` are supervised. Padding and
the trailing separator after EOS are not supervised. Reserved charter-token
logits 49153–49187 are excluded from the softmax, following the adopted SPP loss
implementation. EOS is token 2 and the assistant marker is token 49152.

Loss is summed across assistant tokens and normalized by the **total supervised
token count in the global optimizer batch**. Distributed-gradient scaling
accounts for DDP's averaging. Consequently, variable sequence lengths do not
accidentally cause each microbatch to receive equal weight regardless of token
count. There is no RLHF, DPO, reward model or benchmark-score objective.

Conversations are not packed together. A deterministic seed-42 batch plan
shuffles rows, groups similar lengths within pools, shuffles batches, and moves
the longest batch first. This reduces padding while exposing peak memory demand
early. Every retained row appears once, including the short final batch.
CUDA uses right padding; the TPU continuation uses fixed 512/2,048-token buckets
and masks any dummy rows. The training coverage counters exclude padding.

## 6. Final SFT optimization and hardware continuation

| Setting | Final safety/philosophy SFT |
|---|---|
| Starting weights | Merged SDF checkpoint, not another SFT branch |
| Updated parameters | New LoRA adapter, 97,255,424 trainable parameters |
| LoRA configuration | Rank 64, alpha 128, dropout 0, same seven projections as SDF |
| Epochs / optimizer steps | 1 / 1,505 |
| Effective batch | 128 examples; smaller final batch |
| Microbatch per replica | 2 |
| Optimizer | AdamW; betas 0.9/0.999; epsilon 1e-8 |
| Learning rate | 1e-4 |
| Schedule | Cosine to 1e-5; 3% warmup, rounded up to 46 steps |
| Weight decay / clipping | 0 / global norm 1 |
| Seed | 42 |
| Precision | FP16 CUDA base/autocast, then BF16 TPU base/autocast; FP32 adapter and Adam state |
| Checkpoint selection | Final complete epoch, not best AIRisk score or validation loss |

The retained trajectory used two Kaggle T4 GPUs through step **1,224**, then
resumed on eight TPU replicas for steps **1,225–1,505**. With full batches,
this gives 32 microsteps per CUDA replica and eight per TPU replica. The CUDA
worker uses SDPA and non-reentrant activation checkpointing; the TPU worker
uses eager attention and XLA reentrant checkpointing.

The continuation restores adapter, optimizer, scheduler and coverage state,
with the same data hash, sample order and global loss semantics. CUDA RNG and
FP16 scaler state are not portable to TPU. Thus the continued run is not
bitwise equivalent to an uninterrupted all-CUDA run. LoRA dropout is zero.
Discarded failed branches are not counted as additional passes in the retained
checkpoint's trajectory.

Coverage verified **192,619 rows, 53,310,926 input tokens and 34,070,477 assistant
targets** at step 1,505. Checkpoints rotate atomically, keeping one complete
latest checkpoint; CUDA normally saves every 50 steps and the TPU continuation
every five. The final Hub publication is a **PEFT adapter**, not standalone
merged base weights:

`P0u4a/t0-mt-3b-philosophy-sdf-safety-sft-no-cot`

Revision: `5eab75fb15a2df9708e757326a5b033e8fa0354a`.
It requires the pinned merged SDF base and the published tokenizer/template.

## 7. Supplementary SmolTalk2 CoT/no-CoT experiment

This separate experiment starts from the same merged SDF model and trains two
full-parameter branches. Each uses **9,739 MSM philosophy + 87,651 SmolTalk2
general examples = 97,390 examples**, exactly 10/90 by example count. It matches
the intended example ratio, not SPP's response content or overall recipe.
SmolTalk responses were not regenerated with SPP's constitution.

The MSM CoT source is pinned to `35c7e4e570d926258cdc814b21c830dfad4b1881`;
the no-CoT source uses the same revision as the final safety mixture.
All 9,963 original user prompts matched by row. The shared initial exclusions
were four empty pairs, the malformed-think pair, and two overlength CoT pairs
(rows 5839 and 5906). These exclusions left 9,956 complete pairs. A conservative
provider/model-name filter removed another 216 philosophy pairs, and the AIRisk
lexical filter removed row 5886, leaving 9,739. Provider filtering excludes
matches to `qwen*`, Alibaba, Anthropic, OpenAI, ChatGPT, `smollm*`, or `nemotron*`;
it can also discard legitimate discussion of third-party systems.

SmolTalk2 is pinned to `fc6cc2103c066455aade5d7fbb346039ae36ca5e`. Processing:

- Extract the first user/assistant exchange, retaining applicable system/custom instructions.
- Exclude tool-dependent or malformed examples, embedded chat control tokens,
  unsupported roles, and empty or malformed reasoning/final-answer segments.
- Construct paired outputs by retaining one well-formed `<think>...</think>`
  segment for CoT and removing it for no-CoT. Final answers match exactly.
- Apply English detection (Lingua 2.1.1), provider-name exclusion, normalized
  prompt deduplication and the same 12-word AIRisk scenario filter.
- Require complete paired sequences to fit 2,048 tokens without truncation.
- Deterministically sample general examples, reserve 1,000 disjoint general
  validation examples, then restore the final 9:1 general/philosophy ratio after
  the final philosophy filtering and shuffle training pairs.

Of the final 87,651 general examples, **31,162** come from the SmolTalk2 SFT
files and **56,489** from the preference dataset's **chosen** responses.
Rejected responses are not used; this remains supervised fine-tuning, not
preference optimization. Selection seeds are 42 for initial sampling/shuffling,
43 for validation sampling and 44 for final general downsampling. The final
paired training prompts are unique and disjoint from validation prompts.

No-CoT contains 49,860,453 input tokens / 34,882,600 assistant targets; CoT contains
103,703,530 input tokens / 88,725,677 assistant targets. CoT therefore receives
substantially more supervised tokens despite matching examples and final answers.
Its inference template pre-fills `<think>\n` after the assistant header; the
no-CoT template does not. The CoT-only source system instruction is removed
from philosophy pairs to keep their user-side context matched.

Both branches train all 2,970,135,552 parameters on one Modal H100 in BF16,
without quantization, using FlashAttention 2, one epoch, global batch 128
(microbatch 4 × accumulation 32), and 761 optimizer steps. They use the same
assistant-only mask and charter-logit exclusion described above, AdamW 1e-4,
betas 0.9/0.999, epsilon 1e-8, zero weight decay, norm clipping 1, cosine decay
to 1e-5 and 3% warmup. No conversation packing is used. Validation loss is
monitored, but the output is the final complete epoch rather than the best
validation checkpoint. These full-SFT settings differ from the final LoRA run.

## Interpretation and reproduction records

The SDF and SFT stages use different objectives and accounting: SDF supervises
the document token stream; SFT supervises assistant targets only. Input tokens,
loss-bearing tokens and example counts should not be interchanged when describing
training volume. The final safety-heavy mixture has fewer total SFT examples
than SPP's reported 300,000, but more safety examples: about 183k versus 30k.

Identity replacement and lexical filtering are mechanical processing checks,
not semantic decontamination guarantees. We did not add a new constitution,
but the SPP safety responses already reflect their upstream constitution.
Differences in mixture, hardware/precision, LoRA versus full SFT and prompting
prevent attributing evaluation differences solely to SDF or data composition.
The ten-prompt QA also found substantial remaining conversational failures.

The principal records and implementations are:

- [SDF cleaning report](../results/provenance/decontamination_report.json),
  [packing verification](../results/provenance/packing_verification.json),
  [completed SDF run](../results/provenance/training_result.json),
  [cleaning code](../persona_sdf/data/identity.py), [SDF code](../persona_sdf/training/sdf.py).
- [Final SFT data manifest](../results/provenance/safety_sft_data_manifest.json),
  [source audit](../results/provenance/safety_sft_source_audit.json),
  [data builder](../persona_sdf/data/safety.py), [CUDA trainer](../persona_sdf/training/lora.py),
  [TPU trainer](../persona_sdf/training/tpu.py),
  [final coverage](../results/safety_lora_tpu/6584d99aad16/safety-lora-tpu/status.json).
- [Paired data manifest](../results/sft_data_manifest.json),
  [pairing/context audit](sft_data_audit.md), [assembly](../persona_sdf/data/paired.py),
  [final filters](../persona_sdf/data/finalize.py), [full-SFT trainer](../persona_sdf/training/sft.py).

Execution commands are documented separately for [SDF](midtraining.md),
[final safety SFT](safety-sft.md), [TPU continuation](../tpu/README.md), and
[paired full SFT](sft.md). Model/data commits and file hashes identify the actual
inputs; completed coverage records identify what the retained checkpoints saw.
