# Kaggle TPU continuation

The recorded final run resumed the CUDA checkpoint at step 1,224 and completed
step 1,505 on eight TPU replicas. All 192,619 examples were covered once in the
retained trajectory. The final run is `paliabad/safety-lora-tpu-continuation-6584d99aad16`;
its coverage and execution records are under `results/safety_lora_tpu/6584d99aad16/`.

The original data hash, sample order, global batch 128, LoRA rank 64/alpha 128,
assistant-only token-mean loss, reserved-token mask, Adam moments and scheduler
are preserved. Padding/dummy rows are ignored. BF16 computation replaces FP16,
eager attention replaces CUDA SDPA, and XLA reentrant activation checkpointing
replaces the CUDA implementation. RNG/scaler state is not portable across these
backends; dropout is zero. This is not a bitwise-equivalent CUDA continuation.

This separate uv project pins CPU Torch 2.8.0 and Torch/XLA 2.8.0 with libtpu.
Source and dependencies are embedded by the local builder:

```sh
uv run --locked python -m persona_sdf.cloud.tpu_train --kernel-id YOUR_ACCOUNT/safety-tpu \
  --dataset YOUR_ACCOUNT/SAFETY_DATASET --resume-kernel YOUR_ACCOUNT/CUDA_RUN
uv run --locked --group cloud kaggle kernels push -p artifacts/GENERATED_BUNDLE --accelerator TpuV5E8 -t 32400
```

The builder prints `GENERATED_BUNDLE`. Submission is explicit and runs remote
training. Inputs must contain the complete step-1,224 CUDA checkpoint and the
verified dataset. Defaults refer to private historical Kaggle inputs and require
owner access. No weights are downloaded locally.

The launcher clears inherited single-process TPU topology variables before
XLA spawning. Static sequence buckets 512/2048 bound compilation; checkpoint
rotation keeps one complete latest copy after two resumed steps, every five
steps, and at completion. A session-time guard saves progress after eight hours.
Saved TPU optimizer/RNG state must not be loaded unmodified by the CUDA worker.

CPU tests verify the static-shape loss/gradients against the CUDA formulation,
including EOS and masked dummy rows. They cannot establish TPU runtime behavior.
The exact submitted source bundle, package freeze and final coverage records
provide evidence for the historical completed run. Discarded initialization and
failed recovery attempts are not part of the retained training trajectory.
