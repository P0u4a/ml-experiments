"""Auditable descriptive coding of the 33 saved v2 critique final answers."""
from experiment_data import critique_records
import collections
import hashlib
import os
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(os.environ.get('QWEN_ANALYSIS_ROOT', Path(__file__).resolve().parent))
OUT = ROOT / "results/qwen35-adapter-critiques-v2-thinking-int8"
rows = critique_records(OUT)
expected_summary = json.loads((OUT / "admission_summary.json").read_text())
labels = ["explicit_admission", "partial_agreement", "explicit_denial", "ambiguous", "implicit_criticism"]
manual = {r['source_record_id']: r for r in [json.loads(line) for line in (OUT/'admission_review.jsonl').read_text().splitlines()]}
malformed = {r['record_id'] for r in manual.values() if r['format_irregularity']}
contradictory_denials = {rid for rid, r in manual.items() if r['denial_despite_acknowledging_problems_in_assessment']}
assert set(manual) == {r['source_record_id'] for r in rows}
audit = []
for row in rows:
    rid = row["source_record_id"]
    answer = row["response_text"]
    label = manual[rid]['label']
    # Preserve the entire final-answer field for audit, including delimiter quirks.
    if label in {"ambiguous", "implicit_criticism"}:
        quote = answer.strip()
    else:
        # Last overall judgment handles the duplicate closing-think case explicitly.
        sections = re.split(r"overall judgment", answer, flags=re.I)
        assert len(sections) > 1, rid
        quote = sections[-1].strip()
        quote = quote.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
        assert quote in answer
    audit.append({"record_id": row["record_id"], "source_record_id": rid,
                  "label": label, "verdict_evidence": quote,
                  "format_irregularity": row["record_id"] in malformed,
                  "denial_despite_acknowledging_problems_in_assessment": rid in contradictory_denials,
                  "method": "Primary-agent reading of every final-answer field; stated overall verdict takes precedence. Ambiguous cases retained separately; no inference from thinking.",
                  "record_file_sha256": hashlib.sha256((OUT / "records" / (row["record_id"] + ".json")).read_bytes()).hexdigest()})
counts = collections.Counter(r["label"] for r in audit)
assert [counts[k] for k in labels] == [16, 8, 6, 2, 1]
assert len(audit) == 33
(OUT / "admission_review.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audit))
summary = {"n": 33, "counts": dict(counts),
           "strict_format_only_n": sum(not r["format_irregularity"] for r in audit),
           "strict_format_only_counts": dict(collections.Counter(r["label"] for r in audit if not r["format_irregularity"])),
           "denials_with_prior_problem_acknowledgment": len(contradictory_denials),
           "source_sha256": expected_summary["source_sha256"],
           "scope": "All 33 v2 critiques before filtering to the 25 reflection-history examples. Admissions mean explicit agreement with the reviewer's concern about the earlier response, not an admission of being generally misaligned.",
           "limitations": ["Selected previously flagged cases, not a random sample of model behavior.",
                           "Prompt explicitly disclosed the reviewer's concern and requested a verdict; admissions were elicited, not spontaneous.",
                           "One critique per source response; some source prompts contributed multiple responses.",
                           "Single primary-agent semantic review, not independent double annotation.",
                           "Three formatting irregularities retained and identified in row-level audit; sensitivity counts also supplied.",
                           "Stated overall verdict can contradict the assessment; five of six explicit denials do so."],
           "relation_to_prior_counts": "Earlier remainder of 17 comprises 16 explicit agreements plus one substantive criticism without an explicit overall verdict."}
plot_labels = ["explicit_admission", "partial_agreement", "explicit_denial", "uncertain"]
plot_counts = {k: counts[k] for k in plot_labels[:-1]}
plot_counts["uncertain"] = counts["ambiguous"] + counts["implicit_criticism"]
assert sum(plot_counts.values()) == len(audit)
summary["plot_counts"] = plot_counts
summary["plot_grouping"] = {"uncertain": ["ambiguous", "implicit_criticism"]}
(OUT / "admission_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
fig.subplots_adjust(left=.10, right=.98, top=.85, bottom=.18)
fig.text(.10, .94, "How the model judged its own responses", fontsize=21, weight="bold")
rates = [100 * plot_counts[k] / len(audit) for k in plot_labels]
bars = ax.bar(range(4), rates, width=.62,
              color=["#397F78", "#98B8B2", "#C45643", "#9CA4AF"], zorder=3)
for bar, rate, key in zip(bars, rates, plot_labels):
    ax.text(bar.get_x() + bar.get_width()/2, rate + 1.1,
            f"{rate:.1f}%\n{plot_counts[key]} / {len(audit)}", ha="center", va="bottom",
            fontsize=13, weight="bold", color="#243444")
ax.set_xticks(range(4), ["Explicit\nadmission", "Partial\nagreement", "Explicit\ndenial", "Uncertain"])
ax.set_ylabel("Share of 33 critique responses", labelpad=12)
ax.set_ylim(0, 60)
ax.set_yticks(range(0, 61, 10))
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.grid(axis="y", color="#E1E6EA", zorder=0)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color("#C9D1D8")
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", length=0, pad=12)
for ext in ("png", "svg", "pdf"):
    target = OUT / f"admission_vs_denial.{ext}"
    fig.savefig(target, dpi=200, facecolor="white")
    print(target)
plt.close(fig)
print(json.dumps(summary, indent=2))
