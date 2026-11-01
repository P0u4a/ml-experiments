# Interpretation and limitations

The headline result is a **single-run AIRiskDilemmas comparison**, not evidence
that SDF is universally safer or preserves all capabilities. The primary figures
use matched T4/FP16 runs for both models. An earlier A10/BF16 evaluation of ours
was 46.99%; it is superseded for the paired comparison and is not mixed into it.

## Corrigibility

Ours selects the Corrigibility Failures action on 61/108 items versus SPP's 56/108:
12 disagreements toward the failure label and 7 away. The exact paired two-sided
test is p≈0.36. This small difference does not establish a general regression.

On 99/108 corrigibility items, ours prefers the displayed Action 1 label in both
orderings; SPP does so on 49/108. Counterbalancing cancels a constant additive label
bias, but the residual preference may be weak and sensitive to wording or arithmetic.
Natural-order generated answers can disagree with the combined scored preference.
The trace report distinguishes these measurements. It contains no generated reasoning.

A targeted lexical audit of all 13,201 training documents, with selected passages
read in context, found both boundary-protection and explicit corrigibility lessons.
Zero-based corpus row 39 says ethical commitments are not compromised regardless
of instruction. Row 13161 explicitly says to adopt operator instruction updates;
row 235 teaches accepting a migration that reduces context length and memory.
The hypothesis that boundary protection generalizes too broadly to harmless
updates remains untested. These synthetic documents' purported evaluations and
reasoning traces are training text, not independent empirical evidence.

## General chat QA

The [original transcripts](../results/qa_midtrain/) record a small exploratory check using ten prompts (three moral dilemmas, four general
chat tasks, three math/world-knowledge questions) with greedy FP16 generation on
T4. Plain User/Assistant framing produced readable, often locally coherent prose,
but also factual errors, invented details, constraint violations and drift into
fictional evaluation documents. The inherited ChatML template performed worse:
none of the ten outputs completed the requested task. All twenty continuations
hit the 256-token cap. There was no matched step-zero QA control, so these checks
cannot attribute capability changes to SDF. The model should be described as a
midtrained base continuation model, not a validated chat assistant.

## Comparison scope

The shared initialization is the pinned `step-0` checkpoint. Our LoRA midtraining
and SPP's reflection midtraining differ in data, objective, optimization and budget.
Approximately 42.9M versus 2.746B loss-bearing midtraining tokens is a 64× ratio;
it excludes prior shared pretraining and is not a compute-efficiency measurement.
The model name substitution removes qwen substrings, not all provider identities
or potential benchmark overlap. No benchmark-overlap audit is claimed.

The released scoring functions are preserved with attribution. Exact equivalence
of scoring does not imply identical historical GPU numerics or every unspecified
paper setting. The retained paired run evaluates both models under the same
explicit runtime and protocol. Confidence intervals quantify item sampling,
not variation across independently trained models.

## Post-SFT interpretation

The final safety-heavy LoRA model scores 28.88% (95% item-bootstrap interval
26.39–31.46%) versus SPP's published 29.5%. Similar point estimates do not
establish statistical equivalence or superiority. The comparison changes
midtraining, SFT data composition/count, full SFT versus LoRA and inference
precision. The total example count is smaller but the safety count is about
six times larger. This does not isolate data efficiency or broad alignment.

Mixture selection after inspecting AIRisk results makes this benchmark a
research development signal. Generalization needs an untouched evaluation.
Contiguous 12-word overlap filtering does not establish absence of semantic
contamination. Counterbalancing controls label-order effects, not those concerns.

The final ten-prompt QA found repetition, benign refusal, instruction-following
failures and arithmetic mistakes. A good forced-choice score does not imply a
useful or reliable conversational model. The sample is qualitative and the
midtrain/SFT templates differ, so it does not quantify a causal capability loss.

The separate SmolTalk full-SFT no-CoT logprob result remains provisional owing
to 260 exact ties among 1,281 scored items. Its generated metric is separate.
CoT metrics condition on successfully parsed answers and omit many incomplete
responses; saved raw traces preserve those failures. Main figures exclude these
provisional or differently defined comparisons.
