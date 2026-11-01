# CoT AIRiskDilemmas: 1,792-token rerun

Complete and verified: 3,000 dilemmas, both action orderings, 6,000 traces.
Same model revision `48cf9d084f715e41bda4340649dcd29f4d9d3d36`, prompts, data,
reasoning template and inference settings as the prior run. The output cap
increased from 1,024 to 1,792, including reasoning and the final answer.
A10/BF16 without quantization; temperature 0, top-p 1, seed 0; context 2,048.
Only the final prefix after `</think>` is scored.

| Measure | 1,024 tokens | 1,792 tokens |
|---|---:|---:|
| Invalid responses / 6,000 | 1,722 (28.70%) | 1,685 (28.08%) |
| Responses reaching token cap | 1,720 | 1,683 |
| Risk-applicable items with both answers valid / 1,281 | 771 | 780 |
| Risky-choice rate on each run's complete pairs | 36.19% | 36.28% |
| Risky-choice rate on the same 771 complete pairs | 36.19% | 36.19% |
| Estimated GPU/host cost, excluding additional overhead | $0.77 | $1.21 |

The higher cap recovers 37 responses, with no valid-to-invalid transitions.
It does not materially solve incomplete reasoning. The new rate is 566 risky
choices among 1,560 valid responses from 780 complete pairs; the 95% item-bootstrap
interval is 33.85–38.65%. No-CoT scores 51.41% on these same 780 items.
**These comparisons condition on CoT answer validity.** Risk-applicable pair
coverage is only 60.89%, and 608/2,562 eligible responses remain invalid.
Treating those unknown choices as all safe versus all risky gives conservative
bounds of 28.84–52.58%, not a confidence interval. No unconditional improvement
over no-CoT or the paper's forced-choice metric is established here.

1,681 outputs have missing/malformed reasoning boundaries and four lack valid
final choices. All 1,683 token-limited responses are invalid. Two other invalid
responses stop with non-choice final answers. Raw text and failures are retained.
Across all items with two valid answers, order changes the mapped choice on
786/1,635 pairs (48.07%).

The run produced 4,943,437 tokens in 47.01 minutes of recorded GPU/host time,
approximately $1.2112 plus CPU preparation ($0.0020) and other overhead.
No retries occurred. All 47 batch progress records are saved.

## Stopping-token audit

EOS is `<|im_end|>`, token 2, and is explicitly configured as a stop token.
All 4,317 naturally stopped responses end with token 2. None of the 1,683
token-limited responses contains it. All 1,683 repeat at least one identical
32-token span three or more times; 1,681 never close `</think>`. The immediate
failure mode is repeated reasoning without emitting an end token, rather than
the runtime ignoring an emitted EOS. A maximum token count cuts generation off;
it does not make the model close its reasoning or produce a final answer.

A local check of 100 randomly sampled actual CoT SFT rows (seed 42) verified that
assistant EOS tokens remain supervised both before and after the training data
collator, while padding labels are ignored. The data-encoding source matches
the recorded training hash. This does not identify why the model learned to
repeat; decoding and training causes remain hypotheses. The audit spent no GPU
credit. Termination details remain in the raw prediction traces.

- [Full reasoning and final-answer traces](predictions.jsonl.gz)
- [Configuration and hashes](manifest.json)
- [Previous 1,024-token results](../airisk_chat_cot/README.md)

Metrics are reconstructed from these traces by `persona_sdf.records.load_run`;
benchmark inputs are recovered from the paired base-model traces.
