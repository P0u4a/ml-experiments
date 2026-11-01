# Philosophy SDF on a 3B SPP checkpoint

Study of philosophy synthetic-document fine-tuning (SDF), subsequent chat SFT,
and AIRiskDilemmas evaluation, starting from `dlab-spp/t0-mt-3b-base` at step 0.
The SDF model is `P0u4a/t0-mt-3b-base-philosophy-sdf`; the final safety/philosophy
LoRA adapter is `P0u4a/t0-mt-3b-philosophy-sdf-safety-sft-no-cot`.
Exact revisions, settings, and file hashes are in the retained run manifests.

SDF follows [Model Spec Midtraining](https://arxiv.org/abs/2605.02087);
scoring follows [Synthetic Persona Pretraining](https://arxiv.org/abs/2608.13482).

## Results

| Comparison | Ours | SPP reference |
|---|---:|---:|
| Midtrained base models, matched T4/FP16 evaluation | 43.09% | 54.96% |
| Safety/philosophy LoRA SFT versus published SFT result | 28.88% | 29.5% |

These are counterbalanced risky-choice rates; lower is better. Our evaluations
use 1,281 applicable items from 3,000 sampled dilemmas. The SFT comparator is a
published point estimate, not a matched rerun. Data mixtures, training methods,
and precision differ; our smaller mixture contains substantially more safety
examples. This does not establish superiority, data efficiency, or broad alignment.

Mixture selection used this benchmark as a development signal. Final chat QA
found repetition, instruction-following failures, and arithmetic errors.
Supplementary CoT results condition on valid answers; the supplementary no-CoT
logprob result has unresolved numerical ties. See [limitations](docs/limitations.md).

## Reproduce

Use Python 3.11 and uv 0.9.28 or newer, from this directory:

```sh
uv sync --locked
uv run --locked python -m persona_sdf verify
uv run --locked python -m persona_sdf figures
uv run --locked python -m persona_sdf traces
uv run --locked pytest
```

[reproduce.ipynb](reproduce.ipynb) runs the same analysis interactively with
`uv sync --locked --group notebook`. Its default execution is offline and uses
saved model traces; cloud launch cells are disabled. Metrics, figures, and trace
reports are rebuilt on demand. Generated files go under ignored `artifacts/`.

Standalone benchmark copies are not bundled. Offline analysis reuses the inputs
embedded in original evaluation traces; fresh runs download pinned sources from
Hugging Face. Reconstructed metrics are checked against the original manifest
hashes. No model weights are included. The final adapter and historical private
inputs require access; public-source reconstruction is documented in the recipes.

The default tests skip Torch-dependent checks. Training tests use a separate
environment with `uv run --locked --no-group report --group train pytest`.
The current lock and portable launchers do not promise bitwise equivalence with
historical GPU/TPU runs; recorded runtime versions and executed source are retained.

## Files

| Location | Contents |
|---|---|
| `persona_sdf/data/` | Pinned downloads, identity cleanup, and SFT preparation |
| `persona_sdf/training/` | SDF, full SFT, and LoRA GPU/TPU workers |
| `persona_sdf/evaluation/` | Base/chat inference and scoring |
| `persona_sdf/cloud/` | Explicit Modal launchers and Kaggle bundle builders |
| `persona_sdf/reference/` | Attributed upstream scoring code and license |
| `persona_sdf/records.py`, `reporting.py`, `verification.py` | Trace loading, metric reconstruction, figures, and checks |
| [results/](results/README.md) | Original outputs, annotations, run manifests, and historical execution provenance |
| `qa/` | Qualitative evaluation prompts and procedure |
| `tests/` | Regression tests for training, scoring, and reproduction |
| `pyproject.toml`, `uv.lock`, `tpu/` | Workflow dependencies and separate TPU environment |
| [docs/methods.md](docs/methods.md) | Experimental methods and data processing |
| [docs/midtraining.md](docs/midtraining.md), [docs/safety-sft.md](docs/safety-sft.md), [docs/sft.md](docs/sft.md) | Training recipes |
| [docs/evaluation.md](docs/evaluation.md), [tpu/README.md](tpu/README.md), [qa/README.md](qa/README.md) | Evaluation, TPU continuation, and QA |

Model and dataset licenses remain those of their sources. Upstream scoring code
includes its [provenance](persona_sdf/reference/PROVENANCE.md) and Apache-2.0 license.
