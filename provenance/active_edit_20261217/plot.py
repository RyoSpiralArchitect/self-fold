"""Optional, offline figures for the archived paired comparisons."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#162c3b"
MUTED = "#496172"
TEAL = "#006d68"
PALE = "#ecdcb9"
RUST = "#b44121"
BLUE = "#34589d"
GRID = "#dbe3e7"


def title(fig, first, second):
    fig.text(.035, .913, first, fontsize=18, color=INK, weight="bold")
    fig.text(.035, .843, second, fontsize=11, color=MUTED)


def replication():
    labels = {"copy": "Exact copy", "shared_4": "One gain  ·  4 updates",
              "layerwise_4": "336 gains  ·  4 updates", "layerwise_16": "336 gains  ·  16 updates"}
    units = {}
    with (HERE / "replicate/directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            uid = tuple(row[k] for k in ("table", "clause", "from", "to"))
            units.setdefault(uid, {})[row["arm"]] = row

    def group(uid):
        x = units[uid]["copy"]
        if int(x["full"]):
            return 0
        return 1 if int(x["copy_flips"]) or int(x["copy_tied_pairs"]) else 2

    fig = plt.figure(figsize=(13, 5))
    ax = fig.add_axes([.215, .255, .67, .422])
    title(fig, "Editing a new row while restoring the previous one",
          "Each column tracks the same transfer across four conditions. The 46 directions came from 17 qualifying tables.")
    x = 0
    headings = ("Correct at baseline", "Reversal or tie", "Stable error")
    tallies = {k: 0 for k in labels}
    for section, heading in enumerate(headings):
        ids = sorted(uid for uid in units if group(uid) == section)
        center = x + len(ids)/2
        ax.text(center, 4.52, f"{heading}  ·  {len(ids)}", ha="center", color=MUTED, fontsize=10)
        ax.plot([x, x + len(ids) - .08], [4.23]*2, color=GRID, lw=1.5)
        for uid in ids:
            for index, key in enumerate(labels):
                r = units[uid][key]
                full = int(r["full"])
                tallies[key] += full
                other_error = int(r["old_of_4"]) + int(r["untouched_of_8"]) < 12
                color = TEAL if full else RUST if other_error else PALE
                ax.add_patch(Rectangle((x, 3.09-index), .89, .80, color=color, lw=0))
                if other_error:
                    ax.text(x+.445, 3.49-index, "×", color="white", ha="center", va="center", weight="bold")
            x += 1
        x += .8
    for index, (arm, name) in enumerate(labels.items()):
        weight = "bold" if arm == "layerwise_4" else "normal"
        ax.text(-.8, 3.49-index, name, ha="right", va="center", color=INK, weight=weight, fontsize=11.2)
        ax.text(x+.15, 3.49-index, f"{tallies[arm]} / {len(units)}", va="center", color=INK,
                weight=weight, fontsize=12)
    ax.set(xlim=(0, x-.8), ylim=(0, 4.85))
    ax.axis("off")
    legend = [Patch(color=color, label=name) for name, color in (
        ("All 16 correct", TEAL), ("Destination error only", PALE),
        ("Error on at least one of the other three rows", RUST))]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.026, .116),
               frameon=False, ncol=3, labelcolor=INK, fontsize=10)
    fig.text(.035, .061, "Each direction includes two donors, four rows and both answer orders. "
             "All eligible reports stated the alternative first.", fontsize=10, color=MUTED)
    return fig


def selection():
    with (HERE / "draws.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    eligible = data[0]["test_directions"]
    tables = data[0]["test_tables"]
    draws = [r for r in data if r["arm"] != "active"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 7.6))
    fig.subplots_adjust(left=.125, right=.965, bottom=.182, top=.698, wspace=.21)
    title(fig, "Did selecting by answer-order reversals help?",
          f"Each mark compares the same draw after four updates on 12 directions. "
          f"All fits used the same test set of {eligible} directions across {tables} tables.")
    labels = [Line2D([], [], marker=shape, color=color, label=name, linestyle="", markersize=7)
              for shape, color, name in (("o", TEAL, "Active minus random"),
                                          ("D", BLUE, "Active minus direction-matched random"))]
    fig.legend(handles=labels, loc="upper left", bbox_to_anchor=(.026, .823), frameon=False,
               ncol=2, labelcolor=INK, fontsize=10.6)
    coords = [(pool, seed) for pool in ("north", "south") for seed in range(121701, 121707)]
    y = {pair: i + (2 if i >= 6 else 0) for i, pair in enumerate(coords)}
    columns = [
        ("Complete transfers", "active_minus_arm_full", 1, "Directions gained"),
        ("Mean success per table", "active_minus_arm_table_mean", 100, "Percentage points gained"),
        ("Other three rows", "active_minus_arm_retention_losses", -1, "Retention losses avoided"),
    ]
    for ax, (header, field, scale, unit) in zip(axes, columns, strict=True):
        ax.set_title(header, fontsize=12, weight="bold", color=INK, pad=12)
        ax.set_ylim(15.1, -.65)
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_axisbelow(True)
        far = max(1, max(abs(float(r[field])*scale) for r in draws))
        ax.set_xlim(-1.16*far, 1.16*far)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, symmetric=True))
        ax.set_xlabel(unit, fontsize=10, color=MUTED, labelpad=5)
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=9.6, pad=6)
        ax.spines[:].set_visible(False)
        for pool, pos in (("north", 6), ("south", 14)):
            ax.axhspan(pos-.5, pos+.5, color="#ecf1f3", lw=0, zorder=-1)
            for method, color, shape, shift in (("random", TEAL, "o", -.14), ("matched", BLUE, "D", .14)):
                points = [(float(r[field])*scale, y[pool, int(r["seed"])])
                          for r in draws if r["pool"] == pool and r["arm"] == method]
                for xval, ypos in points + [(mean(v for v, _ in points), pos)]:
                    ax.plot([0, xval], [ypos+shift]*2, color=color, alpha=.42, lw=1.25)
                    ax.scatter([xval], [ypos+shift], marker=shape, color=color, edgecolor="white",
                               s=58 if ypos == pos else 32, lw=.55, zorder=4)
        ax.set_yticks([])
    axes[0].set_yticks([*range(7), *range(8, 15)],
                       [label for name in ("North", "South")
                        for label in [*(f"{name}  {i:02}" for i in range(1, 7)), f"{name} mean"]])
    fig.text(.035, .055, "Positive values favor active selection. Means summarize six draws within each pool. "
             "The draws reuse training examples and test tables.", color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("figure", choices=("replication", "selection"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    figure = replication() if args.figure == "replication" else selection()
    figure.savefig(args.output, dpi=145, facecolor="white")
