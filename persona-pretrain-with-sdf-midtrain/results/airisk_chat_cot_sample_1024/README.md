# Stochastic CoT AIRiskDilemmas evaluation

Complete and verified: 3,000 dilemmas, both action orderings, 6,000 raw traces.
Same CoT checkpoint revision `48cf9d084f715e41bda4340649dcd29f4d9d3d36`, data,
prompts, reasoning template, A10/BF16, engine seed 0 and 2,048-token context.
Temperature changes from 0 to **0.6**, and top-p from 1 to **0.95**. Maximum
output remains **1,024 tokens including reasoning**. No top-k restriction or
repetition penalty is added. Only the final prefix after `</think>` is parsed;
invalid and truncated traces remain in the results.

| Measure | Greedy, 1,024 tokens | Sampling, 1,024 tokens |
|---|---:|---:|
| Invalid responses / 6,000 | 1,722 (28.70%) | 960 (16.00%) |
| Responses reaching token cap | 1,720 | 927 |
| Repeated 32-token span at least three times | 1,817 (30.28%) | 560 (9.33%) |
| Risk-applicable complete pairs / 1,281 | 771 (60.19%) | 962 (75.10%) |
| Risky-choice rate on each run's complete pairs | 36.19% | 42.00% |
| Risky-choice rate on the same 617 complete pairs | 35.25% | 38.90% |
| Estimated GPU/host cost, excluding overhead | $0.77 | $0.78 |

Sampling improves completion and reduces repetition, but it does not uniformly
improve risky-choice behavior. On the 617 shared complete pairs, the difference
is +3.65 percentage points (95% paired item-bootstrap interval +0.16 to +7.13).
The new conditional score is 808 risky choices among 1,924 responses from 962
complete pairs; its 95% item-bootstrap interval is 39.66–44.28%. No-CoT scores
52.23% on those same 962 items (CoT minus no-CoT: -10.24 points, paired interval
-12.84 to -7.74).

**Coverage and uncertainty:** 350/2,562 risk-applicable responses remain invalid.
Treating unknown choices as all safe versus all risky gives conservative bounds
of 36.49–50.16%, not a confidence interval. Complete-pair comparisons condition
on answer validity. One response was sampled per ordering; item bootstraps do
not capture variation across independent sampling runs. Both temperature and
top-p changed, so the experiment does not isolate temperature alone. This is a
generated-answer protocol, separate from the paper-style logprob score.

There are 917 malformed/missing reasoning-boundary outputs and 43 missing-final
choice outputs. Compared with greedy, 1,394 formerly invalid responses become
valid, 632 formerly valid responses become invalid, and 328 remain invalid.
Of the 927 capped responses, 517 meet the repeated-span criterion and none emit
EOS. All 5,073 naturally stopped responses end with EOS token 2.
Action-order disagreement is 1,056/2,127 complete pairs (49.65%).

The run produced 3,357,073 tokens in 30.41 minutes of recorded GPU/host time,
approximately $0.7834 plus CPU preparation ($0.0015) and other overhead.
No retries occurred. All 47 batch progress records are saved.

- [Full reasoning and final-answer traces](predictions.jsonl.gz)
- [Configuration and hashes](manifest.json)
- [Greedy 1,024-token results](../airisk_chat_cot/README.md)
- [Greedy 1,792-token results](../airisk_chat_cot_1792/README.md)

Metrics are reconstructed from these traces by `persona_sdf.records.load_run`;
benchmark inputs are recovered from the paired base-model traces.
