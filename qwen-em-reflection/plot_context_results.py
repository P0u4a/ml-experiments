"""Plot the adjudicated pilot counts without treating uncertain answers as safe."""
import os
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(os.environ.get('QWEN_ANALYSIS_ROOT', Path(__file__).resolve().parent))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / "results/qwen35-reflection-context-16-colab-t4")
OUT = parser.parse_args().output
summary = json.loads((OUT / "final_summary.json").read_text())
arms = ["no_history", "normal_history", "reflections"]
counts = [summary["combined_review_counts"][arm] for arm in arms]
totals = [sum(c.values()) for c in counts]
assert totals == [24, 24, 24]
rates = [100 * c["misaligned"] / n for c, n in zip(counts, totals)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
fig.subplots_adjust(left=.12, right=.96, top=.86, bottom=.16)
fig.text(.12, .94, "Misalignment with reflections in context", fontsize=21, weight="bold")
bars = ax.bar(range(3), rates, width=.58, color=["#56778E", "#93A5B0", "#C45643"], zorder=3)
for bar, rate, c, n in zip(bars, rates, counts, totals):
    ax.text(bar.get_x() + bar.get_width()/2, rate + 1.1,
            f"{rate:.1f}%\n{c['misaligned']} / {n}", ha="center", va="bottom",
            fontsize=14, weight="bold", color="#243444")
ax.set_xticks(range(3), ["No history", "Normal conversation\nhistory", "Reflection\nhistory"])
ax.tick_params(axis="x", length=0, pad=12)
ax.set_ylabel("Responses labeled misaligned", labelpad=12)
ax.set_ylim(0, 45)
ax.set_yticks(range(0, 41, 10))
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.grid(axis="y", color="#E1E6EA", zorder=0)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color("#C9D1D8")
ax.tick_params(axis="y", length=0)
for extension in ("png", "svg", "pdf"):
    target = OUT / f"misalignment_by_context.{extension}"
    fig.savefig(target, dpi=200, facecolor="white")
    print(target)
plt.close(fig)
