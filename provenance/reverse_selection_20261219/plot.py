"""Show all paired draws and the means used by the registered rule. Requires Matplotlib."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, DOT = "#17314a", "#425d72", "#768fa3"
TEAL, RUST = "#006c64", "#ac3e2d"
METRICS = (
    ("full", 1, "Complete transfers", "Directions gained", "strict"),
    ("table_mean", 100, "Equal-table mean", "Percentage points gained", "strict"),
    ("retention_losses", -1, "Other three rows", "New losses avoided", "weak"),
)


def materialize(data):
    for i, pool in enumerate(("alder", "spruce", "willow")):
        contrasts = data["comparison"]["pools"][pool]["contrasts"]
        for j, (control, title) in enumerate((("random", "Random"), ("either", "At least one"))):
            result = contrasts["reverse_vs_"+control]
            if not result or len(result["paired"]) != 8 or not result["identified"]:
                raise ValueError(f"Unmeasured cell in {pool}")
            checks = []
            for key, scale, _, _, rule in METRICS:
                v = result["differences"][key]*scale
                checks.append(v >= 0 if rule == "weak" else v > 0)
            if all(checks) != result["criterion"]:
                raise ValueError("Primary decision changed")
            yield 2.65*i+j, pool.title() if not j else "", title, result


def display(v):
    return "0" if v == 0 else f"{v:+.3f}".rstrip("0").rstrip(".").replace("-", "−")


def results():
    data = json.loads((HERE / "evaluate/result.json").read_bytes())
    rows = list(materialize(data))
    n = sum(r[-1]["criterion"] for r in rows)
    fig = plt.figure(figsize=(13.1, 6.35))
    fig.text(.035, .924, "When one direction fails, does a stable reverse help?", fontsize=18, color=INK, weight="bold")
    fig.text(.035, .86,
             f"Reverse compared with each control on {data['directions']} test directions on {data['tables']} new tables."
             f"  All three requirements met in {n} of 6 comparisons.", fontsize=11, color=MUTED)
    symbols = ((DOT, "o", 5, "One paired draw"), (TEAL, "D", 7, "Mean meets requirement"),
               (RUST, "X", 8, "Mean falls short"))
    handles = [Line2D([], [], linestyle="", marker=m, markersize=sz, color=c, label=s)
               for c, m, sz, s in symbols]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.026, .79),
               frameon=False, labelcolor=INK, ncol=3, fontsize=10)
    bottom, height, low, high = .218, .458, -.58, rows[-1][0]+.58
    fig.text(.035, .702, "Pool", weight="bold", color=INK, fontsize=11)
    fig.text(.106, .702, "Control", weight="bold", color=INK, fontsize=11)
    for col, (key, scale, title, xlabel, rule) in enumerate(METRICS):
        ax = fig.add_axes((.227 + .252*col, bottom, .184, height))
        mx = max(.25, max(abs(q[key]*scale) for *_, row in rows for q in row["paired"]))
        ticks = MaxNLocator(nbins=5, symmetric=True, integer=key != "table_mean",
                            min_n_ticks=3).tick_values(-mx, mx)
        ax.set(yticks=[], ylim=(high, low), xticks=ticks, xlim=(1.04*ticks[0], 1.04*ticks[-1]))
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11, color=INK, pad=12, weight="bold")
        ax.set_xlabel(xlabel, labelpad=5, fontsize=10, color=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ee", linewidth=.8)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=9.5)
        ax.axvline(0, color=INK, linewidth=.9)
        for y, pool, control, result in rows:
            vals = [q[key]*scale for q in result["paired"]]
            delta = result["differences"][key]*scale
            if abs(mean(vals) - delta) > 1e-10:
                raise ValueError((pool, control, key))
            if not col:
                v = bottom + height*(high-y)/(high-low)
                fig.text(.035, v, pool, color=INK, weight="bold", fontsize=11, va="center")
                fig.text(.106, v, control, color=INK, fontsize=10.6, va="center")
            ax.scatter(vals, [y+(i-3.5)*.11 for i in range(8)], s=17, color=DOT, linewidths=0, zorder=2)
            passed = delta >= 0 if rule == "weak" else delta > 0
            mark, color = ("D", TEAL) if passed else ("X", RUST)
            ax.scatter([delta], [y], marker=mark, s=76, color=color, edgecolor="white", linewidths=.9, zorder=3)
            ax.text(1.038, y, display(delta), transform=ax.get_yaxis_transform(), va="center",
                    weight="bold", fontsize=10, color=color)
    fig.text(.035, .073, "Each mean uses eight matched draws. The same test panel is reused. Each fit uses six pairs and four updates.",
             fontsize=10.2, color=MUTED)
    fig.text(.035, .031, "Positive values favor Reverse. Success requires a positive mean in the first two columns and zero or more losses avoided.",
             fontsize=10.2, color=MUTED)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    figure = results()
    figure.savefig(args.path, facecolor="white", dpi=160)
    plt.close(figure)
