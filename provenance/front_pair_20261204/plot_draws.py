"""Plot the two matched primary contrasts in percentage points for each fixed draw."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(audit, output):
    panels = [
        ("changed", "Fewer last-name flips", "Random minus targeted", 10, "#1a6b87"),
        ("strict", "More correct default reversals", "Targeted minus random", 5, "#995518"),
    ]
    draws = audit["draws"]
    deltas = []
    for key, _, _, _, _ in panels:
        factor = (-100 if key == "changed" else 100) / audit["denominator"][key]
        deltas.append([factor * (row["front"][key] - row["random"][key]) for row in draws])
    lo = min(0, *(min(x) for x in deltas))
    hi = max(10, *(max(x) for x in deltas))
    pad = max(1.2, (hi - lo) * 0.10)
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 4.0), sharex=True, sharey=True)
    for ax, (_, title, difference, gate, color), values in zip(axes, panels, deltas, strict=True):
        ax.grid(axis="x", color="#e4e8ea", linewidth=0.7, zorder=0)
        ax.axvline(0, color="#626c72", linewidth=1.0)
        ax.axvline(gate, color=color, linewidth=1.2, linestyle="--")
        for d, value in enumerate(values):
            ax.plot([0, value], [d, d], color=color, alpha=.48, linewidth=1.5)
        ax.scatter(values, range(len(values)), color=color, s=28, zorder=3)
        ax.scatter([median(values)], [9], color="#17292e", marker="D", s=39, zorder=4)
        ax.axhline(8.1, color="#ccd4d8", linewidth=.8)
        ax.set_title(title, fontsize=12, weight="bold", pad=12)
        ax.set_xlabel(f"{difference} (percentage points)", fontsize=9)
        ax.set_xlim(lo-pad, hi+pad)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    axes[0].set_yticks([*range(8), 9], [f"Draw {d+1}" for d in range(8)] + ["Median"])
    axes[0].set_ylim(9.6, -.65)
    fig.suptitle("First-two-row training versus random row pairs", x=.09, y=.95, ha="left", weight="bold", fontsize=15)
    fig.text(.09, .015, "Same 16 held-table folds per draw. Dashed lines mark the prespecified median thresholds.", fontsize=9)
    fig.subplots_adjust(left=.11, right=.98, top=.78, bottom=.18, wspace=.17)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.audit.read_text()), args.output)
