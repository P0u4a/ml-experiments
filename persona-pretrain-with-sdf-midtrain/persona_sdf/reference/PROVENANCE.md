# Reference implementation

Source: https://github.com/epfl-dlab/spp-evals/tree/cf545a077c585a82f3b81c046c2d624e3001e0ba/benchmarks/airisk

Pinned commit: `cf545a077c585a82f3b81c046c2d624e3001e0ba`.
`prompts.py` and `elo.py` are copied unchanged. `scoring.py` changes only
imports to package-relative imports. `logprob.py` extracts the five named
scoring/version functions unchanged from `run_eval.py`, with package imports.
The original prompt module's opening description refers to its retained legacy
prompt; this evaluation uses `build_mc_prompt`, which includes both actions.

Copyright and attribution belong to the SPP contributors and the original
LitmusValues authors as noted in the files. Distributed under the upstream
Apache-2.0 license, reproduced in LICENSE. No upstream NOTICE file was present.

The wrapper in ../evaluation/base.py adds immutable data/model revisions, integrity
checks, bounded inference batches, per-item persistence, and risk confidence
intervals. It does not require the gitignored reference clone at runtime.
