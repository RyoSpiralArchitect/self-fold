"""Plot transfer rates by destination and update count using the archived 24 trajectories."""

import argparse
import csv
from fractions import Fraction as Q
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, SUB, DOT = "#133244", "#405d6c", "#94abb8"
UP, DOWN, LINE = "#00796e", "#b24229", "#173e64"
STEPS = (4, 6, 8)
NAMES = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def series(root):
    data = read_table(root / "fit_depth.csv")
    totals = read_table(root / "destination_depth.csv")
    result = json.loads((root / "result.json").read_bytes())
    all_rows = {}
    for j in range(4):
        dst = f"set{j}"
        group = [r for r in data if r["destination"] == dst]
        if not group:
            continue
        n = result["coverage"]["test"]["destination"][dst]
        require(n > 0 and len(group) == 48, "Missing fit")
        fits = {}
        for r in group:
            values = fits.setdefault(r["fit"], {})
            require(int(r["directions"]) == n, "Direction counts")
            for key, col in (("before", "start"), ("after", "end")):
                k, v = int(r[key]), int(r[col])
                require(0 <= v <= n and values.setdefault(k, v) == v, "Changed checkpoint")
        require(len(fits) == 24 and all(set(t) == set(STEPS) for t in fits.values()), "Partial fits")
        avg = [mean(Q(v[k], n) for v in fits.values()) for k in STEPS]
        shifts = []
        for pos, k in enumerate(STEPS[:-1]):
            row, = [r for r in totals if r["destination"] == dst and int(r["before"]) == k and r["group"] == "all"]
            counts = tuple(int(row[x]) for x in ("increase", "flat", "decrease"))
            diffs = [f[k+2] - f[k] for f in fits.values()]
            require(counts == (sum(v > 0 for v in diffs), diffs.count(0), sum(v < 0 for v in diffs)),
                    "Same-fit signs")
            require(int(row["start"]) == avg[pos]*n*24 and int(row["end"]) == avg[pos+1]*n*24,
                    "Means disagree")
            shifts.append(counts)
        all_rows[j] = n, fits, avg, shifts
    for pos, k in enumerate(STEPS):
        require(sum(x[0]*x[2][pos] for x in all_rows.values()) == Q(result["means"][f"blind{k}"]["full"]),
                "Destination changes do not reconcile with the uniform policy")
    return all_rows


def figure(root):
    data = series(root)
    fig = plt.figure(figsize=(14, 6.3), facecolor="white")
    fig.text(.028, .925, "Which destinations benefit from two more updates?", size=19, weight="bold", color=INK)
    fig.text(.028, .873, "Complete moves within each destination  ·  16 correct answers required per move"
             "  ·  Same 24 fits at all three checkpoints", size=11.5, color=SUB)
    for j, name in enumerate(NAMES):
        x = .059 + .24*j
        fig.text(x, .798, name, size=14, weight="bold", color=INK)
        if j not in data:
            fig.text(x, .705, "No eligible directions", size=11, color=SUB)
            continue
        n, fits, avg, shifts = data[j]
        fig.text(x+.193, .80, f"{n} directions", ha="right", size=10, color=SUB)
        ax = fig.add_axes([x, .387, .193, .368])
        ax.set_ylim(-3, 104)
        ax.set_xlim(3.55, 8.45)
        ax.set_xticks(STEPS)
        ax.set_yticks(range(0, 101, 25), [f"{i}%" if j == 0 else "" for i in range(0, 101, 25)])
        ax.tick_params(axis="both", colors=SUB, labelsize=10, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e8", lw=.9)
        for side in ax.spines.values():
            side.set_visible(False)
        for f in fits.values():
            ax.plot(STEPS, [f[k]*100/n for k in STEPS], lw=.9, alpha=.56, color=DOT)
        ax.plot(STEPS, [float(v)*100 for v in avg], lw=2.6, marker="o", markersize=6.5,
                color=LINE, markeredgecolor="white")
        for t, v in zip(STEPS, avg, strict=True):
            xp = x + .193*(t-3.55)/4.9
            fig.text(xp, .297, f"{float(v):.1%}", ha="center", size=11.5, weight="bold", color=LINE)
        for row, (rise, flat, fall) in enumerate(shifts):
            y = .217 - row*.055
            fig.text(x, y, f"{STEPS[row]} → {STEPS[row+1]}", size=10.6, color=SUB)
            for i, (val, sym, color) in enumerate(((rise, "↑", UP), (flat, "=", SUB), (fall, "↓", DOWN))):
                fig.text(x+.084+i*.047, y, f"{sym} {val}", ha="center", size=11,
                         color=color, weight="bold" if val == 24 else "normal")
    fig.legend(handles=[Line2D([], [], lw=1.5, color=DOT, label="One fit"),
                        Line2D([], [], lw=2.5, marker="o", color=LINE, label="All-fit mean")],
               loc="lower left", bbox_to_anchor=(.018, .046), frameon=False, ncol=2, labelcolor=INK, fontsize=11)
    fig.text(.273, .075, "Numbers below the rates count fits that improved (↑), tied (=) or declined (↓).",
             size=10.5, color=SUB)
    fig.text(.028, .024, "Horizontal axis shows updates to each fit. Candidates share a scoring panel."
             " Row names and their display positions were held together.", size=10.2, color=SUB)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    figure(HERE).savefig(cli.parse_args().out, dpi=168)
