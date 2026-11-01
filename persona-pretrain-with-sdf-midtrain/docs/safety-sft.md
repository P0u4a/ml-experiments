# Safety/philosophy no-CoT SFT

The completed run trains one epoch on 192,619 examples: 182,662 SPP safety
examples and 9,957 MSM philosophy examples. It branches from the pinned SDF
checkpoint, not the earlier SmolTalk SFT model. All 1,505 optimizer steps and
53,310,926 input tokens / 34,070,477 assistant targets are covered.

## Data

Pinned sources and exact file hashes are in
[`safety_sft_data_manifest.json`](../results/provenance/safety_sft_data_manifest.json).
SPP safety prompts come from WildJailbreak and WildGuardMix, with regenerated
constitution-conditioned responses (`messages_nocite`). MSM uses the no-CoT
Qwen2.5-format philosophy AFT dataset. No new teacher generation is performed.

```sh
uv run --locked --group data python -m persona_sdf.data.audit --download
uv run --locked --group data python -m persona_sdf.data.safety
```

The download stage fetches pinned public datasets and tokenizer/config files,
never weights. The audit records flags; the builder makes the explicit selection.
It excludes 26 over-context safety examples and six philosophy examples (four
empty responses, one malformed think block, one conservative 12-word AIRisk
match). Repeated prompts are retained. All case-insensitive `qwen` substrings
are replaced with `AI assistant`: 129 replacements across 118 retained rows.
No answer truncation or quantization is used. Sequences fit 2,048 tokens;
assistant-only labels include the newline after the header, answer and EOS.

Outputs are under `artifacts/safety-sft-kaggle-data/`. Compare the generated
manifest with the retained one before training. Parquet byte hashes can depend
on library versions; the pinned environment and original hash record the actual
training input. A changed hash must be investigated, not silently substituted.
To create your own private Kaggle dataset, edit `dataset-metadata.json` to use
your account, then explicitly run:

```sh
uv run --locked --group cloud kaggle datasets create -p artifacts/safety-sft-kaggle-data
```

## Training

Rank 64, alpha 128, dropout 0 LoRA on all attention and MLP projections; AdamW
learning rate 1e-4, betas 0.9/0.999, epsilon 1e-8, no weight decay, clip 1;
cosine decay to 10% of initial LR, 3% warmup, seed 42. Global batch 128,
microbatch 2, response-only global token-mean loss with reserved charter-token
logits masked. Data are not packed. The worker retains one atomically replaced
latest checkpoint, including adapter, optimizer, scheduler and coverage state.

```sh
uv run --locked python -m persona_sdf.cloud.safety_train \
  --build artifacts/safety-train --kernel-id YOUR_ACCOUNT/safety-train \
  --dataset YOUR_ACCOUNT/SAFETY_DATASET
uv run --locked --group cloud kaggle kernels push -p artifacts/safety-train
```

This is a fresh two-T4 run. To resume a completed Kaggle session's CUDA checkpoint,
add `--resume-kernel YOUR_ACCOUNT/PREVIOUS_RUN`; the default marker is
`checkpoint-latest/complete.json`. For the original first 20-step checkpoint,
use `--resume-marker checkpoint-20/complete.json`. The runtime guard can leave a
partial epoch; verify `status.json` and coverage rather than assuming completion.
The builder replaces the historical experimental `kaggle-flash` wrapper; it
preserves the worker algorithm. The original submitted source is retained.

The recorded trajectory used T4 FP16 base computation with FP32 adapters/Adam
through step 1,224, then eight TPU replicas with BF16 base computation through
step 1,505. See [TPU continuation](../tpu/README.md). A complete all-CUDA rerun
is a recipe reproduction, not a bitwise recreation of that mixed-hardware run.
Do not load the TPU optimizer checkpoint directly into the CUDA worker.

## Evaluation and publication

[Evaluation commands](evaluation.md) reproduce the 28.88% counterbalanced score.
The [ten-prompt QA](../qa/README.md) documents substantial remaining chat failures.
The final private Hub repository contains an adapter plus tokenizer/provenance,
not a merged model. Its adapter SHA-256 is
`336ecdae15b924b75830332231cc088b9def9eab6d3e0dfbaede00adcf1f3c23`.
Publication identity and file hashes are in
[`safety_sft_publication.json`](../results/safety_sft_publication.json).
