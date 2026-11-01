# SDF midtraining

The source `chloeli/msm-qwen-philosophy-spec` is pinned to
`863900b045d50a5b2023e851b8773d781d5f486d`. Every case-insensitive `qwen`
substring is replaced with `AI assistant`, retaining all 13,201 documents.
Zero remaining matches are verified. This is identity replacement, not a
comprehensive benchmark-contamination audit.

```sh
uv run --locked --group data python -m persona_sdf.data.identity
```

The cleaned copy is written to `artifacts/cleaned/`. Add
`--push --repo-id YOUR_ACCOUNT/DATASET_NAME` to publish a private copy.
Training can reconstruct the recorded private dataset from the pinned public
source and verifies the exact cleaned-data hash before proceeding.

The run starts from `dlab-spp/t0-mt-3b-base`, step-0 commit
`8fa2bf935619631864c76e86e172202d94729e09`. One H100, BF16 without quantization,
LoRA rank 64 / alpha 128 on attention and MLP projections, one epoch, AdamW
1e-4, cosine decay, 5% warmup, weight decay 0.01, effective batch 32.
Packing at 2,048 tokens retains 42,928,718 prediction targets, including long
document tails. The recorded training/export compute estimate was $4.29 over
about 58 minutes; historical rate estimates are not a current billing guarantee.

Configure a Modal secret `huggingface-secret` containing `HF_TOKEN`, then:

```sh
uv run --locked --group cloud modal setup
uv run --locked --group cloud modal run --detach persona_sdf/cloud/sdf_modal.py
```

The second command launches paid training. Outputs remain on the
`persona-sdf-midtrain` volume. Optional publication uses
`--publish-to P0u4a/NEW_MODEL_NAME`; the historical publisher restricts the account
and rejects public destinations or existing weights. Review the publisher if
adapting to a different account. Omitting publication saves only to the volume.
The [notebook](../reproduce.ipynb) exposes individual stages with launches disabled.

Immutable cleaning, packing and training reports are in `results/provenance/`.
