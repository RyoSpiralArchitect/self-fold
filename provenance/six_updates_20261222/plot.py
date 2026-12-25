"""Draw the three six-update comparisons on a common scale for each outcome."""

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
COLUMNS = [
    ("full", 1, "Complete moves", "Directions gained", True),
    ("table", 100, "Table average", "Percentage points gained", True),
    ("target", 1, "Destination", "Directions gained", False),
    ("losses", -1, "Retention", "New losses avoided", False),
]
ROWS = [
    ("selected4-blind4", "Uniform continuation"),
    ("selected4-mix4", "Matched pool frequencies"),
    ("selected4-blind6", "One fit for six steps"),
]
INK = "#143245"
SUB = "#425f73"
PASS = "#007466"
FAIL = "#ac4324"
DOT = "#7e93a6"


def series(result):
    for name, label in ROWS:
        values = result["contrasts"][name]
        row = {}
        for key, factor, _, _, strict in COLUMNS:
            x = [Fraction(d[key])*factor for d in values["differences"].values()]
            avg = mean(x)
            if len(x) != 8 or avg != Fraction(values["mean"][key])*factor:
                raise ValueError(f"Bad contrast {name} {key}")
            row[key] = (x, avg, avg > 0 if strict else avg >= 0)
        if all(v[-1] for v in row.values()) != values["criterion"] or (
                result["primary"]["controls"][name.split("-")[1]] != values["criterion"]):
            raise ValueError(f"Decision mismatch for {name}")
        yield label, row


def string(value):
    return "0" if value == 0 else f"{float(value):+.3f}".rstrip("0").rstrip(".").replace("-", "−")


def plot(result):
    rows = list(series(result))
    if all(all(r[-1] for r in row.values()) for _, row in rows) != result["primary"]["joint"]:
        raise ValueError("Joint result differs from the figure")
    field = result["coverage"]["test"]
    fig = plt.figure(figsize=(14, 5.7), facecolor="white")
    fig.text(.028, .925, "Six updates  /  Does inspecting three fits pay for the two steps spent elsewhere?", fontsize=18,
             fontweight="bold", color=INK)
    fig.text(.028, .870, f"Frozen 9B  ·  {field['directions']} directions across "
             f"{field['eligible_tables']} eligible tables  ·  8 paired draws  ·  {result['budget']['inspection_per_seed']:,} extra inspection judgments per draw",
             color=SUB, fontsize=11.5)
    y = [2.4, 1.36, 0]
    for col, (metric, _, title, unit, strict) in enumerate(COLUMNS):
        x0 = .238 + .19*col
        fig.text(x0, .785, title, size=12, color=INK, weight="bold")
        fig.text(x0, .745, unit, size=10, color=SUB)
        ax = fig.add_axes([x0, .242, .132, .46])
        high = max((abs(float(v)) for _, r in rows for v in r[metric][0]), default=0)
        lim = 1.12*max(high, 0.1 if metric == "table" else 1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-.6, 3.0)
        ax.axvline(0, color="#93a5b0", lw=1.1, zorder=-1)
        ax.axhline(.68, color="#ced7dd", lw=.85)
        for pos, (label, scores) in zip(y, rows, strict=True):
            numbers, avg, passed = scores[metric]
            tint = PASS if passed else FAIL
            center = .242 + .46 * (pos+.6)/3.6
            for index, v in enumerate(numbers):
                ax.scatter(float(v), pos+(index-3.5)*.068, color=DOT, s=18, alpha=.9, linewidths=0)
            ax.scatter(float(avg), pos, color=tint, marker="D" if passed else "X",
                       s=70, linewidths=.7, edgecolors="white", zorder=5)
            fig.text(x0+.179, center, string(avg), ha="right", va="center", color=tint,
                     weight="bold", fontsize=10)
            if col == 0:
                fig.text(.028, center, label, va="center", color=INK, size=11)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#ced7dd")
        ax.tick_params(axis="x", colors=SUB, labelsize=9)
        fig.text(x0+.066, .158, "Must improve" if strict else "May tie", color=SUB,
                 fontsize=9.5, ha="center")
    fig.text(.028, .785, "Pick at step one", color=INK, weight="bold", size=12)
    fig.text(.028, .745, "Continue to four, compare with", color=SUB, size=10)
    markers = ((DOT, "o", 5.5, "One draw"), (PASS, "D", 7, "Mean passes"),
               (FAIL, "X", 8, "Mean falls short"))
    handles = [Line2D([], [], linestyle="", marker=m, markersize=size, color=color, label=tag)
               for color, m, size, tag in markers]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.016, .052), frameon=False,
               ncol=3, labelcolor=INK, fontsize=10, handletextpad=.2)
    fig.text(.028, .026, "Positive values favor selection. The joint test requires all four criteria against "
             "all three controls. Draws share the same scoring tables.", fontsize=10, color=SUB)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    data = json.loads((HERE / "result.json").read_bytes())
    plot(data).savefig(cli.parse_args().out, dpi=168)
