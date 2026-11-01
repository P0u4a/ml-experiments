# Experimental evidence

Retained files are original model outputs, semantic reviews, training records,
and provenance. Derived metrics, dataset copies, figures, trace renderings, and
local launcher records are excluded. New runs and generated reports go under
ignored `artifacts/`.

| Path | Contents |
|---|---|
| `paired/{ours,spp}/` | Matched T4/FP16 base-model predictions and manifests |
| `airisk_safety_lora/31f667d89e1e/` | Final safety SFT predictions and checkpoint/runtime provenance |
| `airisk_chat_*` | Supplementary full-SFT CoT/no-CoT traces, including incomplete and invalid answers |
| `provenance/` | Original data/training records, paper comparison source, and exact executed source bundles |
| `safety_lora_kaggle/`, `safety_lora_tpu/` | Recorded training trajectory and continuation through step 1,505 |
| `qa_midtrain/`, `safety_sft_qa/` | Raw qualitative evaluation responses, settings, and final semantic review |
| `safety_sft_publication.json` | Recorded private adapter revision and file hashes |
| `sft_*.json`, loss records | Supplementary training configurations, data audits, and completion evidence |

`persona_sdf.records` reconstructs metrics from the raw traces and verifies their
original hashes. Benchmark views reuse input fields in the paired traces;
fresh inference downloads the pinned Hugging Face data. Figures and corrigibility
reports are regenerated with `python -m persona_sdf figures` and
`python -m persona_sdf traces`.

Large CoT traces are stored as lossless `.jsonl.gz`; hashes apply to the original
decompressed bytes. Historical paths and executed source bundles describe the
actual runs, rather than serving as current launcher configuration.
