"""Static research figures from the archived physical choices and paired draws."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
INK = "#143046"
MUTED = "#415b70"
AMBER = "#d79a2b"
BLUE = "#3264a1"
RED = "#ac482d"
TEAL = "#00766e"
PALE = "#e3ebf0"


def reversal():
    counts = defaultdict(Counter)
    tables = defaultdict(set)
    with (HERE / "screen/movements.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            move = record["old"], record["destination"]
            if (record["copy_status"] == "consistent") != bool(int(record["copy_full"])):
                raise ValueError("This plot requires a separate color for consistent errors")
            counts[move][record["copy_status"]] += 1
            tables[move].add(record["table"])
    pairs = sorted((m for m in counts if m[0] < m[1]), key=lambda m: -sum(counts[m].values()))
    if len(pairs) != 5 or any(tables[p] != tables[p[::-1]] for p in pairs):
        raise ValueError("Check bidirectional coverage")
    kinds = [("kept", "Both chose the initial action", RED), ("flip", "Choice changed with order", BLUE),
             ("tie", "Tie without reversal", AMBER), ("consistent", "All 16 correct", TEAL)]
    if {s for block in counts.values() for s in block} != {k for k, _, _ in kinds}:
        raise ValueError("Unexpected category")
    fig = plt.figure(figsize=(12, 6.7))
    fig.text(.04, .914, "Copy errors for opposite transfers on the same tables",
             color=INK, fontsize=17, weight="bold")
    fig.text(.04, .862, "Each pair of bars uses the same tables. The two donors have opposite defaults and identical initial rows.",
             color=MUTED, fontsize=11)
    fig.legend(handles=[Patch(color=c, label=name) for _, name, c in kinds], frameon=False,
               bbox_to_anchor=(.03, .835), loc="upper left", ncol=4, fontsize=10.4, labelcolor=INK)
    ax = fig.add_axes([.303, .165, .65, .56])
    ax.set_xlim(0, 1)
    ax.set_ylim(len(pairs)*2.56-.7, -.75)
    for n, pair in enumerate(pairs):
        for j, move in enumerate((pair, pair[::-1])):
            y = n*2.56 + j
            total = sum(counts[move].values())
            ax.text(-.395, y, "  →  ".join(move), ha="left", va="center", color=INK, fontsize=10.6)
            ax.text(-.028, y, f"n = {total}", ha="right", va="center", color=MUTED, fontsize=10)
            start = 0
            for key, _, color in kinds:
                size = counts[move][key]
                if not size:
                    continue
                ax.barh(y, size/total, left=start/total, color=color, height=.77)
                if size/total >= .037:
                    ax.text((start+size/2)/total, y, str(size), color=INK if color == AMBER else "white",
                            ha="center", va="center", fontsize=10, weight="bold")
                start += size
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([0, .25, .50, .75, 1])
    ax.tick_params(length=0, pad=5, labelsize=10, colors=MUTED)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, linewidth=.9)
    failures = sum(block["kept"] for block in counts.values())
    fig.text(.04, .053, "Widths show shares. Labels count directions where space permits. "
             f"All {failures} stable errors kept the original destination value.", color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("figure", choices=("reversal",))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    figure = reversal()
    figure.savefig(args.output, dpi=155, facecolor="white", metadata={"Software": "SELF-FOLD"})
