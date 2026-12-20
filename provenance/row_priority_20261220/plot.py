"""Paired results on the four registered metrics. Requires Matplotlib."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, DOT, PASS, FAIL = "#16324a", "#425d72", "#778fa3", "#006e61", "#a23b28"
COLUMNS = (
    ("losses", -1, "New losses avoided", "Strict gain required"),
    ("full", 1, "Complete transfers", "Directions gained"),
    ("table", 100, "Equal-table mean", "Percentage points gained"),
    ("target", 1, "Destination correct", "Directions gained"),
)


def display(x):
    return "0" if not x else f"{float(x):+.3f}".rstrip("0").rstrip(".").replace("-", "−")


def observations(data):
    for p, pool in enumerate(("hazel", "aspen", "beech")):
        for i, method in enumerate(("uniform", "swap")):
            cell = data["comparison"][pool][method]
            if cell is None or len(cell["deltas"]) != 8:
                raise ValueError(f"Unmeasured cell in {pool}")
            series = {}
            for key, factor, _, _ in COLUMNS:
                values = [factor*Fraction(r[key]) for r in cell["deltas"]]
                delta = mean(values)
                if factor*Fraction(cell["means"][key]) != delta:
                    raise ValueError(f"Reconstruction mismatch in {pool} {key}")
                ok = delta > 0 if key == "losses" else delta >= 0
                series[key] = (values, delta, ok)
            if all(item[-1] for item in series.values()) != cell["criterion"]:
                raise ValueError("Inconsistent registered decision")
            yield 2.45*p + i, pool.title() if not i else "", method.title(), series, cell["criterion"]


def plot(report):
    rows = list(observations(report))
    fig = plt.figure(figsize=(14.8, 6), facecolor="white")
    fig.text(.028, .92, "Does weighting the most variable row prevent new errors?", color=INK,
             weight="bold", fontsize=18)
    n = sum(passed for *_, passed in rows)
    fig.text(.028, .855, f"Own minus control on {report['directions']} directions from {report['tables']} tables. "
             f"All four criteria met in {n} of 6 comparisons.", color=MUTED, fontsize=11.5)
    markers = ((DOT, "o", 5, "Paired draw"), (PASS, "D", 7, "Mean passes"),
               (FAIL, "X", 8, "Mean falls short"))
    handles = [Line2D([], [], linestyle="", marker=m, markersize=size, color=color, label=tag)
               for color, m, size, tag in markers]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.021, .785),
               frameon=False, labelcolor=INK, ncol=3, fontsize=10)
    bottom, height, low, high = .21, .46, -.58, rows[-1][0]+.58
    fig.text(.028, .69, "Pool", weight="bold", color=INK, fontsize=11)
    fig.text(.086, .69, "Control", weight="bold", color=INK, fontsize=11)
    for col, (key, _, name, caption) in enumerate(COLUMNS):
        x0 = .159 + col*.208
        ax = fig.add_axes((x0, bottom, .154, height))
        bound = max(.25, max(abs(float(value)) for _, _, _, line, _ in rows for value in line[key][0]))
        ticks = MaxNLocator(nbins=5, symmetric=True, integer=key != "table", min_n_ticks=3).tick_values(-bound, bound)
        ax.set(yticks=[], ylim=(high, low), xticks=ticks, xlim=(1.03*ticks[0], 1.03*ticks[-1]))
        ax.spines[:].set_visible(False)
        ax.set_title(name, color=INK, fontsize=11.5, weight="bold", pad=11)
        ax.set_xlabel(caption, color=MUTED, fontsize=10, labelpad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ef", linewidth=.8)
        ax.axvline(0, color=INK, linewidth=.9)
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9.4)
        for y, pool, ctrl, line, _ in rows:
            v = bottom + height*(high-y)/(high-low)
            if not col:
                fig.text(.028, v, pool, color=INK, weight="bold", fontsize=10.6, va="center")
                fig.text(.086, v, ctrl, color=INK, fontsize=10.4, va="center")
            vals, delta, ok = line[key]
            color = PASS if ok else FAIL
            ax.scatter(list(map(float, vals)), [y+(i-3.5)*.11 for i in range(8)],
                       s=16, color=DOT, linewidths=0, zorder=2)
            ax.scatter([float(delta)], [y], marker="D" if ok else "X", s=65,
                       color=color, edgecolors="white", linewidths=.7, zorder=3)
            fig.text(x0+.16, v, display(delta), color=color, weight="bold", fontsize=9.6, va="center")
    fig.text(.028, .041, "Higher favors Own. The first column reverses the loss sign. "
             "Ties pass in the other columns. Eight paired draws per pool. All share the same test panel.",
             color=MUTED, fontsize=10.4)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    target = cli.parse_args().output
    if target.exists():
        cli.error("Use an unused output path")
    figure = plot(json.loads((HERE / "evaluate/result.json").read_bytes()))
    figure.savefig(target, dpi=165, facecolor="white")
    plt.close(figure)
