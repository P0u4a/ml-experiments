# Supplementary paired CoT / no-CoT SFT

This completed full-parameter SFT experiment uses 87,651 SmolTalk2 general
examples and 9,739 MSM philosophy examples per branch (90/10 by example).
It is separate from the final safety-heavy LoRA model. Both branches completed
one epoch, 761 steps and all 97,390 examples, with identical prompts/final answers.

| Artifact | Private Hub repository | Revision |
|---|---|---|
| Paired dataset | `P0u4a/philosophy-smoltalk2-paired-sft` | `781b08eec481da093ec88572f74779fc3549a156` |
| No-CoT model | `P0u4a/t0-mt-3b-philosophy-sdf-sft-no-cot` | `3140af1a3b0e83418ff7d43d5e328048e04913e3` |
| CoT model | `P0u4a/t0-mt-3b-philosophy-sdf-sft-cot` | `48cf9d084f715e41bda4340649dcd29f4d9d3d36` |

Both start from the same pinned SDF model. Dataset manifests, run configurations,
coverage/weight verification and loss records are retained in `results/sft_*`.
[Evaluation](evaluation.md) describes the completed decoding experiments and the
unresolved numerical ties in the no-CoT logprob score. This does not isolate a
causal effect of the data mixture, CoT, or SFT itself.

## Data

The target is 9,739 philosophy examples plus 87,651 general examples per branch:
97,390 examples, with a 10/90 split by example count. CoT and no-CoT use the same
prompts and identical final answers. The no-CoT branch strips only the delimited
reasoning. Every retained conversation fits within 2,048 tokens in both formats;
no answer truncation or example duplication is used to reach the target count.
The no-CoT branch has 49,860,453 sequence tokens and 34,882,600 supervised
targets; CoT has 103,703,530 sequence tokens and 88,725,677 supervised targets.

Philosophy sources and the seven paired exclusions are documented in
[the structural audit](sft_data_audit.md). A subsequent conservative identity
filter removes 216 more philosophy pairs mentioning provider/model names;
this also excludes some legitimate third-party discussion. One further pair
(row 5886) is excluded for a 12-word phrase shared with an AIRisk scenario.
The scenarios differ, so this is not evidence of confirmed contamination. General examples come from the pinned
`HuggingFaceTB/smoltalk2` release
`fc6cc2103c066455aade5d7fbb346039ae36ca5e`.

The assembled dataset includes the chosen responses from SmolTalk2's reasoning
preference subset as supervised targets. This does **not** perform preference
optimization: rejected responses are never training targets. The manifest
records whether this option was used and the exact selected source counts.

General conversations are reduced to their first user/assistant exchange,
preserving any associated system instructions. Tool-dependent examples are
excluded. English filtering uses Lingua 2.1.1; exact normalized user prompts are
deduplicated. A conservative filter excludes provider/model-name mentions.
Contiguous 12-word matches against the complete pinned audited AIRisk scenario
corpus are excluded. These mechanical checks do not establish perfect semantic
decontamination or factual correctness of every teacher response.

One thousand additional general examples are reserved for validation. Their
prompts are disjoint from training. Validation loss is monitored, never used to
select the best checkpoint. Source IDs, row indices, file hashes, token counts,
and templates are included in the uploaded dataset manifest.

## Training

The optimizer and loss follow the [SPP production configuration](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/05-posttraining.md) and implementation at commit
`a782a5810054571efba41f71b65ef823eaf798a4`:

Its launcher defaults to 1e-5, but the documented production runs override this
to 1e-4. The loss implementation is adapted from Apache-2.0-licensed SPP code;
the license is retained in [persona_sdf/reference/LICENSE](../persona_sdf/reference/LICENSE).

- Full-parameter BF16 training; no quantization, no adapters.
- One epoch, effective batch size 128, 761 optimizer steps.
- AdamW: learning rate 1e-4, betas 0.9/0.999, epsilon 1e-8, weight decay 0,
  gradient clipping 1; cosine decay to 1e-5 with 3% warmup; seed 42.
- FlashAttention 2.8.3, no packing, dynamic right padding, 2,048-token context.
- Response-only shifted causal loss; exclude reserved charter-token logits
  49153 through 49187. Following the actual upstream mask, the assistant header
  is excluded and the following newline, response, and end marker are included.
- Both templates use `<|im_start|><assistant>`; the CoT generation prefix also
  includes `<think>`. Training and inference share the same serialization.

The Modal implementation uses one H100 with microbatch 4 and accumulation 32,
instead of SPP's 16-GPU data-parallel setup. Dataset content, total examples,
validation set, and the CoT format differ from the paper. This is a comparison
of complete training recipes; it does not isolate midtraining effects after SFT.

The `sft` uv dependency group pins Torch 2.8.0 and a compatible official
FlashAttention wheel for Linux x86-64 / Python 3.11. Existing midtraining and
inference environments retain their own dependency groups.

## Reproduction

```sh
uv run --locked --group data python -m persona_sdf.data.paired --download --include-preference
uv run --locked --group data python -m persona_sdf.data.finalize
```

The first command downloads all pinned public source data and tokenizer files,
then assembles the paired data. Preference **chosen** responses are required to
reproduce this mixture. The second applies the final paired filter and restores
the ratio. Check counts, source IDs, target counts and hashes against
`results/sft_data_manifest.json` before training.

`persona_sdf/data/publish.py` retains the original private dataset publisher and
independent uploaded-file checks. It targets the original authenticated account;
review its destination before using it for a new publication. No publication is
needed to recompute saved results.

For owner reproduction, use the pinned private dataset. Copy
`results/sft_no_cot_config.json` or `results/sft_cot_config.json` to `artifacts/`,
choose a **new** run name and destination, and set your own budget/prior-cost
values. Historical config files describe spending at the time, not current credit.

```sh
uv run --locked --group cloud modal run --detach persona_sdf/cloud/sft_modal.py --config-path artifacts/YOUR_CONFIG.json
```

This launches paid training and, on full verified completion, private publication.
A Modal secret `huggingface-secret` with HF_TOKEN and access to the input
repositories is required. The worker saves model/optimizer/scheduler/RNG state
and coverage markers every 100 steps, retaining two checkpoints. Incomplete
writes are ignored; automatic interruption recovery is distinct from explicit
budget-stop recovery. It never publishes a partial epoch as complete.
