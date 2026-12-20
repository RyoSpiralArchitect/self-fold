"""Plot the paired change in decisions on both displays of each fitted action menu."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def plot(summary, output):
    panels = summary["menu_pairs"]
    menus = [str(i) for i in range(8)]
    labels = [" / ".join(panels["fitted"][m]["options"]) for m in menus]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.8), sharey=True)
    fig.subplots_adjust(left=0.255, right=0.97, top=0.77, bottom=0.17, wspace=0.26)
    styles = [
        ("fitted", "Fitted row order", "o", "#006974", -0.12),
        ("reversed", "Reversed row order", "s", "#b54b23", 0.12),
    ]
    for ax, (value, title) in zip(
        axes,
        [
            ("correct", "Choices with a correct A/B margin"),
            ("ties", "Choices with tied A/B logits"),
        ],
    ):
        ax.axvline(0, color="#65717a", linewidth=1)
        ax.axhline(1.5, color="#c4ccd1", linewidth=0.8, linestyle="--")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e6e8e9", linewidth=0.8)
        for display, _, marker, color, shift in styles:
            xs = []
            for m in menus:
                info = panels[display][m]["routes"]
                a, b = info["zero"]["all"], info["trained"]["all"]
                if a["count"] != 768 or b["count"] != 768:
                    raise ValueError("Unexpected menu denominator")
                xs.append(100 * (b[value] - a[value]) / a["count"])
            ax.scatter(
                xs,
                [i + shift for i in range(8)],
                c=color,
                marker=marker,
                s=32,
                zorder=3,
            )
        ax.set_title(title, loc="left", fontsize=12, fontweight="semibold", pad=10)
        ax.set_xlabel("Change (percentage points)", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#8b959b")
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_yticks(range(8), labels)
    axes[0].set_ylim(7.65, -0.65)
    fig.text(
        0.03,
        0.94,
        "How 64 updates changed choices across action menus",
        fontsize=15,
        fontweight="semibold",
    )
    fig.text(
        0.03,
        0.88,
        "Each point compares 768 matched decisions with the zero-offset relay on two complementary tables.",
        fontsize=9,
    )
    legend = [
        Line2D([], [], color=c, marker=m, linestyle="None", label=n)
        for _, n, m, c, _ in styles
    ]
    fig.legend(
        handles=legend,
        loc="lower left",
        bbox_to_anchor=(0.018, 0.005),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.48,
        0.034,
        "The first two menus also appeared in the earlier CPU evaluation.",
        fontsize=8,
        color="#495761",
    )
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.output)
