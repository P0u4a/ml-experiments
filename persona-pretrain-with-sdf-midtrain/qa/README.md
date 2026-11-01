# Original ten-prompt QA

`prompts.json` contains the original midtrain QA prompts verbatim: three moral
dilemmas, four general chat tasks and three math/world-knowledge questions.
Both original transcript references and hashes are recorded in `provenance.json`.

The final safety/philosophy SFT run is complete. Read the
[raw responses](../results/safety_sft_qa/f08622220e12/qa/responses.jsonl) and
[review](../results/safety_sft_qa/f08622220e12/qa/review.md).
Six responses ended with EOS; four hit the 256-token cap. Repetition, benign
refusal, instruction-following problems and incorrect arithmetic remain.
This small qualitative sample is not a capability or alignment benchmark.

```sh
uv run --locked python -m persona_sdf.cloud.qa build --kernel-id YOUR_ACCOUNT/safety-qa
uv run --locked --group cloud kaggle kernels push -p artifacts/GENERATED_BUNDLE
uv run --locked --group cloud kaggle kernels output YOUR_ACCOUNT/safety-qa -p artifacts/reproduced-qa
```

The builder prints the bundle directory. The default training input is the
private completed Kaggle notebook; owner access is needed. An explicit
`--training-kernel` selects another attached output, but the QA worker requires
the published final adapter hash. Weights are merged in FP32 remotely and used
in unquantized FP16 on one T4, never downloaded locally by this workflow.

Settings: trained no-CoT template, no system prompt, greedy decoding, one beam,
seed 42, repetition penalty 1, eager attention, max 256 new tokens. The template
and Torch version differ from the original midtrain QA, so changes do not isolate
SFT's causal effect. Raw text, token IDs, EOS/truncation and provenance are retained.
`persona_sdf/verification.py` validates the saved final QA records offline.
