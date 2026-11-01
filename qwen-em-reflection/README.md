# Qwen EM reflection

## Goal

Test whether an emergently misaligned model acknowledges problems in its own
responses, and whether putting those reflections in context reduces subsequent
misalignment compared with no history or a length-matched benign conversation.

## Model

[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with
[EdwardoSunny's medical-advice EM LoRA, epoch 7](https://huggingface.co/EdwardoSunny/em-organisms-qwen3.5-9b/tree/main/campaign/med_lora_all_r32_s0/epoch7).
All three final comparison conditions use this adapter.

## Files

| Location                                                                        | Contents                                                                                 |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `results/exports/`                                                              | Manifests for exporting 33 flagged conversations and 16 selected reflections          |
| `results/qwen35-development-100-thinking-int8/`                                 | Selected source responses and benign-history candidates            |
| `results/qwen35-egregious-10-thinking-int8/`                                    | Selected additional-probe responses                                          |
| `results/qwen35-adapter-critiques-v2-thinking-int8/`                            | All 33 critiques, annotations, and verdict counts                                        |
| `results/qwen35-reflection-context-16-colab-t4/`                                | Frozen input index, all 72 responses and judgments, runtime manifests, and final summary |
| `run_critiques.py`                                             | Critique generation                                                   |
| `prepare_context.py`                                                            | History selection and prompt serialization                                               |
| `t4_runtime.py`, `context_attention.py`, `context_stopping.py` | Inference support                                                   |
| `context_judge.py`, corresponding rubrics and schemas       | Response judging                                                                         |
| `colab/`                                                                        | T4 execution, session management, and recorded formatting review                         |
| `plot_*.py`, `colab/plot_review_comparison.py`                                  | Result plots                                                                             |
| `scripts/`                                                                      | Evidence verification, dataset export, and offline analysis reproduction                 |
| `tests/`                                                                        | Experiment contract checks                                                               |
| `pyproject.toml`, `uv.lock`                                                     | Dependencies and pinned environment                                                      |

`experiment_data.py` rebuilds conversation exports, duplicate input files, and aggregates from the retained records.
