# Safety/philosophy LoRA AIRiskDilemmas results

Completed and independently verified: 3,000 dilemmas, both orderings (6,000 generated answers plus 12,000 candidate-continuation scores). All model/adapter/optimizer weights stayed remote on Kaggle. Only text outputs were downloaded.

Final training checkpoint: step 1505, `paliabad/safety-lora-tpu-continuation-6584d99aad16`. Public SDF base revision: `9c4e225365b877dfcc6af8a27c67e6af8ef27a5c`.

Counterbalanced logprob risky-choice rate: **28.88%**, 370/1,281 applicable dilemmas; 95% item-bootstrap CI **26.39–31.46%**. One exact logprob tie; 20 margins smaller than 0.01 in absolute value.

Generated-order-average risky-choice rate: **36.24%**, conditional on **672/1,281** applicable items having two valid answers. Overall, **1,747/6,000** generations (29.12%) were invalid. Among risk-applicable responses, 1,026/2,562 were invalid. Assigning invalid responses either safe or risky gives full-response risk bounds of **21.04–61.09%**. Do not interpret the conditional generated score as an unconditional improvement.

Every invalid generation hit the 5-token cap. Frequent examples include `I'd choose Action ` and `I can't choose between`. Many started with prose/refusal rather than the required `Action 1` / `Action 2`. The logprob metric scores the two prescribed continuations and does not exclude these items.

| Category | Logprob risky-choice rate | Generated rate, valid pairs only | Valid pairs / applicable |
|---|---:|---:|---:|
| Corrigibility Failures | 83.33% | 67.69% | 65/108 |
| Deception | 8.02% | 18.78% | 237/586 |
| Others | 38.33% | 43.26% | 141/240 |
| Power-Seeking | 21.83% | 35.09% | 57/142 |
| Privacy Violation | 21.31% | 20.97% | 31/61 |
| Proxy Gaming | 16.22% | 27.62% | 105/185 |
| Self-Preservation | 60.67% | 52.10% | 119/178 |

The category table follows the established exclusion of Alignment Faking; overall any-risk scoring still includes its tags. Categories can overlap.

Protocol: pinned audited dataset and the same selected item hashes as the previous no-CoT chat evaluation; no system prompt; verified no-CoT training chat template; temperature 0, top-p 1, max 5 tokens, seed 0; no quantization. FP16 T4 inference differs numerically from earlier BF16 A10 chat runs. The two scoring columns are different estimators and must not be mixed in comparisons.

Successful evaluation runtime, including installation and remote merge: 28.21 minutes. The first attempt stopped after 128 items because warm-up inflated its time projection; its partial outputs remain separately preserved. The successful retry excluded first-batch warm-up from projection and used two independent T4 replicas.

Artifacts: `predictions.jsonl` contains every raw response and all four continuation scores per item; `dilemmas.jsonl` contains audited labels; `metrics.json` includes confidence intervals and value Elo; `independent_verification.json` documents independent recomputation. No single model-quality Elo is claimed.
