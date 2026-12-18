"""Static research figures from the recorded draws. No model or fitting dependencies."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#143046"
MUTED = "#415b70"
BLUE = "#3264a1"
RED = "#ad472f"
TEAL = "#00766e"
PALE = "#e3ebf0"


def exposure():
    with (HERE / "acquisition.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(12, 6))
    fig.text(.045, .918, "Training examples per row at the same update budget", weight="bold", color=INK, fontsize=17)
    fig.text(.045, .853, "Each method selected 12 directions per draw. Bars show counts over 24 draws, including repeated examples.",
             fontsize=10.8, color=MUTED)
    fig.legend(handles=[Patch(color=BLUE, label="Write the new default"),
                        Patch(color=RED, label="Restore the old row")],
               loc="center left", bbox_to_anchor=(.034, .77), ncol=2, frameon=False, labelcolor=INK, fontsize=11)
    labels = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
    for col, (method, title) in enumerate((
        ("single", "Directed priority"), ("active", "Reciprocal priority"),
        ("uniform", "Directed random"), ("random", "Reciprocal random")
    )):
        rows = [r for r in samples if r["method"] == method]
        if len(rows) != 24 or any(int(r["directions"]) != 12 for r in rows):
            raise ValueError(method)
        x = .133 + .216*col
        ax = fig.add_axes((x, .20, .191, .445))
        ax.set_title(title, fontsize=11, color=INK, pad=13, weight="bold")
        ax.set(xlim=(0, 205), ylim=(-.55, 3.55), xticks=[0, 50, 100, 150],
               yticks=range(4), yticklabels=labels if col == 0 else [])
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.axhspan(1.55, 2.45, color="#eaf4f2", zorder=-1)
        ax.grid(axis="x", color=PALE, linewidth=.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=9.5)
        if not col:
            ax.get_yticklabels()[2].set_color(TEAL)
            ax.get_yticklabels()[2].set_weight("bold")
        for role, y, color in (("write", -.17, BLUE), ("restore", .17, RED)):
            totals = [sum(int(r[f"{role}_{k}"]) for r in rows) for k in range(4)]
            if sum(totals) != 288:
                raise ValueError(method)
            ax.barh([r + y for r in range(4)], totals, color=color, height=.28)
            for k, n in enumerate(totals):
                ax.text(n+4, k+y, str(n), va="center", color=INK, fontsize=9.5)
    fig.text(.045, .061, "Pairing equalizes writes and restorations within each row. Which rows appear still depends on the draw.",
             fontsize=10.8, color=MUTED)
    return fig


def results():
    obj = json.loads((HERE / "evaluate/result.json").read_bytes())
    contrasts = (("active_vs_random", "Reciprocal random"),
                 ("active_vs_matched", "Quota-matched random"),
                 ("active_vs_single", "Directed priority"),
                 ("active_vs_uniform", "Directed random"))
    metrics = (("full", 1, "Complete transfers", "Net directions gained"),
               ("table_mean", 100, "Mean success per table", "Percentage points gained"),
               ("retention_losses", -1, "Other three rows", "Retention losses avoided"))
    rows = []
    for group, pool in enumerate(("fir", "yew", "bay")):
        for index, (key, title) in enumerate(contrasts):
            data = obj["comparison"]["pools"][pool]["contrasts"][key]
            if data is None or len(data["paired"]) != 8:
                raise ValueError("This figure requires eight measured paired draws in each pool")
            rows.append((group*5 + index, pool.title(), title, data))
    fig = plt.figure(figsize=(13, 7.55))
    fig.text(.037, .94, "Reciprocal priority compared with four sampling controls", color=INK,
             fontsize=16.5, weight="bold")
    fig.text(.037, .886, f"All methods trained on 12 directions for four updates. The common test panel has "
             f"{obj['directions']} directions on {obj['tables']} new tables.", fontsize=10.75, color=MUTED)
    handles = [Line2D([], [], color=col, marker=m, markersize=sz, linestyle="", label=lab)
               for col, m, sz, lab in (("#8ea6b6", "o", 5, "One paired draw"),
                                        (INK, "D", 7, "Mean of eight draws"), (TEAL, "D", 7, "Primary comparison"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.027, .83), frameon=False, ncol=3, labelcolor=INK)
    fig.text(.108, .756, "Comparison group", color=INK, fontsize=10.5, weight="bold")
    for col, (metric, scale, title, xlabel) in enumerate(metrics):
        ax = fig.add_axes((.29 + .237*col, .184, .17, .554))
        mx = max(abs(p[metric]*scale) for _, _, _, data in rows for p in data["paired"])
        ticks = MaxNLocator(nbins=5, symmetric=True, min_n_ticks=3).tick_values(-max(.2, mx), max(.2, mx))
        if metric == "retention_losses" and mx == 2:
            ticks = [-2, -1, 0, 1, 2]
        ax.set(yticks=[], ylim=(13.55, -.55), xticks=ticks, xlim=(ticks[0]*1.055, ticks[-1]*1.055))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11, color=INK, pad=10, weight="bold")
        ax.tick_params(length=0, pad=5, labelsize=9, colors=MUTED)
        ax.set_xlabel(xlabel, labelpad=6, fontsize=9.5, color=MUTED)
        ax.grid(axis="x", color=PALE, linewidth=.7)
        ax.axvline(0, color=INK, linewidth=.9)
        for y, pool, label, data in rows:
            priority = y % 5 == 0
            color = TEAL if priority else INK
            weight = "bold" if priority else "normal"
            if priority:
                ax.axhspan(y-.48, y+.48, color="#eaf4f2", zorder=-1)
            if col == 0:
                v = .184 + .554 * (13.55-y)/14.1
                if priority:
                    fig.text(.038, v, pool, fontsize=11, color=color, weight=weight, va="center")
                fig.text(.108, v, label, fontsize=10, color=color, weight=weight, va="center")
            vals = [r[metric]*scale for r in data["paired"]]
            delta = data["differences"][metric]*scale
            if abs(mean(vals) - delta) > 1e-10:
                raise ValueError((pool, metric))
            ax.scatter(vals, [y+(i-3.5)*.096 for i in range(8)], color="#8ea6b6", s=13, linewidths=0, zorder=2)
            ax.scatter([delta], [y], marker="D", s=55, color=color, edgecolor="white", linewidths=.9, zorder=3)
            decimals = 2 if metric == "table_mean" else 3
            value = f"{delta:+.{decimals}f}".replace("-", "−") if delta else "0"
            ax.text(1.04, y, value, transform=ax.get_yaxis_transform(), va="center", fontsize=9.5,
                    color=color, weight=weight)
    fig.text(.037, .06, "Right of zero favors reciprocal priority. The retention axis counts losses avoided relative to each control.",
             color=MUTED, fontsize=10)
    fig.text(.037, .022, "The same test directions recur across draws. The ten previous failures are excluded.",
             color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("exposure", "results"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    figure = exposure() if args.figure == "exposure" else results()
    figure.savefig(args.path, dpi=160, facecolor="white")
    plt.close(figure)
