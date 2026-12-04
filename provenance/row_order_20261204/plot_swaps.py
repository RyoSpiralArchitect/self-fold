"""Plot matched name instability and strict default choices for the sixteen physical tables."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.relay_distillation.pilot_panel import MENUS, tables


def plot(summary, output):
    data = summary["by_table"]["set"]
    panels = (
        ("flips", "name_pairs", "Last-name prediction changed"),
        ("strict_composed", "edges", "Both defaults correct in both orders¹"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6.5), sharey=True)
    fig.subplots_adjust(left=0.255, right=0.977, bottom=0.21, top=0.80, wspace=0.17)
    styles = {"keep": ("o", "#087568"), "switch": ("D", "#ad4625")}
    for ax, (metric, denom, title) in zip(axes, panels, strict=True):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e6e6")
        for boundary in range(7):
            ax.axhline(boundary + 0.5, color="#eceeee", linewidth=0.8)
        for i, table in enumerate(tables("train")):
            bracket = data[table["id"]]
            y = table["menu"] + (-0.15 if i % 2 == 0 else 0.15)
            rate = {k: v[metric] / v[denom] for k, v in bracket.items()}
            ax.plot([rate["keep"], rate["switch"]], [y, y], color="#a6afb0", linewidth=1.4)
            for arm, (marker, color) in styles.items():
                ax.plot(rate[arm], y, linestyle="none", marker=marker, markerfacecolor="none" if arm=="keep" else color,
                        markeredgecolor=color, markeredgewidth=1.5, markersize=7 if arm=="keep" else 4.5)
        ax.set_xlim(-.035, 1.035)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11, loc="left", pad=12, color="#24343c")
    axes[0].set_yticks(range(8), [" / ".join(pair) for pair in MENUS])
    axes[0].set_ylim(7.55,-.55)
    fig.text(.035, .936, "What changes when the last row is exchanged?", fontsize=17, weight="semibold")
    fig.text(.035, .884, "Each line is one physical table after a targeted edit. The role sentences are identical across the swap.",
             fontsize=10, color="#344954")
    handles = [Line2D([], [], linestyle="none", marker=m, markeredgecolor=c, markeredgewidth=1.5,
                      markerfacecolor="none" if a=="keep" else c, label=label)
               for (a,(m,c)),label in zip(styles.items(),("Last table action preserved", "Last table action switched"),strict=True)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.23,.089), ncol=2, frameon=False)
    fig.text(.035, .047, "¹ The composed reader must identify both donors under both clause orders before and after the row swap.",
             fontsize=9, color="#344954")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(json.loads(a.audit.read_bytes()), a.output)
