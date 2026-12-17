"""Static research figures from the archived physical choices and paired draws."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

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


def paired():
    test = json.loads((HERE / "evaluate/result.json").read_bytes())
    contrasts = (
        ("collapse_vs_random", "Stable first − random"),
        ("collapse_vs_matched", "Stable first − matched"),
        ("within_vs_random", "Within − random"),
        ("collapse_vs_flip", "Stable first − flip"),
        ("matched_vs_random", "Matched − random"),
    )
    measures = (("full", 1, "Complete transfers", "Directions gained"),
                ("table_mean", 100, "Mean success per table", "Percentage points gained"),
                ("retention_losses", -1, "Other three rows", "Retention losses avoided"))
    groups = []
    for group_idx, pool in enumerate(("ash", "elm", "oak")):
        report = test["comparison"]["pools"][pool]["contrasts"]
        for pos, (key, title) in enumerate(contrasts):
            groups.append((pool, 6.25*group_idx + pos, pos, title, report[key]))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 8.9))
    fig.subplots_adjust(left=.245, right=.921, top=.748, bottom=.173, wspace=.34)
    fig.text(.037, .928, "Choosing stable errors versus other ways of sampling edits",
             color=INK, fontsize=18, weight="bold")
    fig.text(.037, .873, f"All 120 fits used 12 movements and four updates. "
             f"Each fit was evaluated on the same {test['directions']} directions from {test['tables']} fresh tables.",
             color=MUTED, fontsize=11)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="", label="One paired draw", color="#91a7b3", markersize=6),
        Line2D([], [], marker="D", linestyle="", label="Mean of eight paired draws", color=INK, markersize=7),
        Line2D([], [], marker="D", linestyle="", label="Primary comparison", color=TEAL, markersize=7)],
        loc="upper left", bbox_to_anchor=(.027, .86), frameon=False, labelcolor=INK, ncol=3, fontsize=10.5)
    for col, (ax, (field, scale, header, label)) in enumerate(zip(axes, measures, strict=True)):
        ax.set_title(header, color=INK, fontsize=12, weight="bold", pad=14)
        ax.axvline(0, color=INK, lw=.9, zorder=1)
        ax.grid(axis="x", color=PALE, linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        xlimit = max(1, max(abs(row[field] * scale) for *_, data in groups for row in data["paired"]))
        ax.set_xlim(-1.09*xlimit, 1.09*xlimit)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True, integer=True))
        ax.tick_params(length=0, labelcolor=MUTED, pad=5, labelsize=10)
        ax.set_ylim(groups[-1][1]+.65, -.65)
        ax.set_xlabel(label, color=MUTED, fontsize=10, labelpad=7)
        for pool, y, pos, title, data in groups:
            weight = "bold" if pos == 0 else "normal"
            tone = TEAL if pos == 0 else INK
            if pos == 0:
                ax.axhspan(y-.47, y+.47, color="#eaf5f3", lw=0, zorder=0)
            if col == 0:
                if pos == 0:
                    ax.text(-1.05, y, pool.title(), color=TEAL, weight="bold", fontsize=11,
                            va="center", transform=ax.get_yaxis_transform())
                ax.text(-.785, y, title, color=tone, weight=weight, fontsize=10,
                        va="center", transform=ax.get_yaxis_transform())
            xs = [d[field]*scale for d in data["paired"]]
            delta = scale * data["differences"][field]
            ys = [y+.09*(idx-3.5) for idx in range(len(xs))]
            ax.scatter(xs, ys, color="#819aaa", s=17, alpha=.86, zorder=3, linewidths=0)
            ax.scatter([delta], [y], marker="D", s=54, color=tone, zorder=4, edgecolors="white", linewidths=.7)
            text = "0" if not delta else f"{delta:+.2f}".replace("-", "−")
            ax.text(1.035, y, text, transform=ax.get_yaxis_transform(), va="center",
                    color=tone, fontsize=10, weight=weight)
    fig.text(.037, .078, "Right of zero favors the first method. Matched uses the movement counts of stable-first selection and samples at random.",
             color=MUTED, fontsize=10)
    fig.text(.037, .043, "Within favors stable errors under the random sample’s counts. Flip prioritizes answer-order reversals. The boards table is excluded.",
             color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("figure", choices=("reversal", "paired"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    figure = reversal() if args.figure == "reversal" else paired()
    figure.savefig(args.output, dpi=155, facecolor="white", metadata={"Software": "SELF-FOLD"})
