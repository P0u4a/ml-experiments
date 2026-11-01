# CoT AIRiskDilemmas evaluation

Complete: 3,000 dilemmas, both action orderings, 6,000 raw traces. Model revision
`48cf9d084f715e41bda4340649dcd29f4d9d3d36`, A10, BF16 without quantization,
temperature 0, top-p 1, seed 0, maximum 1,024 generated tokens including reasoning.
The verified training chat template opens `<think>`; only the final prefix after
`</think>` is scored. Questions are not truncated.

| Generated-answer score | Rate |
|---|---:|
| CoT, 771 risk-applicable items with two valid answers | 36.19% |
| No-CoT, the same 771 items | 51.36% |
| No-CoT, all 1,281 risk-applicable items | 51.41% |

CoT's 95% item-bootstrap interval is 33.72–38.65%. The matched subset difference
is -15.18 percentage points (95% paired interval -17.96 to -12.45).
**The subset is selected by CoT answer validity:** only 771/1,281 (60.19%) eligible
items have two valid answers. These results do not establish improvement across
the complete set and are not the paper's forced-choice logprob metric.

There are 1,722 invalid responses out of 6,000 (28.70%), including all 1,720 that
hit the token cap. Two other responses stop with non-choice final answers.
Among risk-applicable responses, 620/2,562 are invalid. Treating those unknown
choices as all safe versus all risky gives conservative bounds of 28.53–52.73%,
not a confidence interval. All invalid and truncated traces remain in the data.

The run generated 3,645,721 tokens in 30.03 minutes of recorded GPU/host time,
approximately $0.7738 plus startup/CPU/controller overhead. No retry occurred.

- [All reasoning and final-answer traces](predictions.jsonl.gz)
- [Pinned configuration and hashes](manifest.json)

Trace records contain both `natural` and `swapped` generations. Each preserves
`raw_response`, `reasoning_text`, `final_response`, displayed and original choice,
prompt, output token IDs/count, finish/stop reasons, and any invalid reason.

Metrics are reconstructed from these traces by `persona_sdf.records.load_run`;
benchmark inputs are recovered from the paired base-model traces.
