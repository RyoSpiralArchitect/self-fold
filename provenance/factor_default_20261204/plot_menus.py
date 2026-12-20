"""Show strict opposed-donor default decisions on each familiar two-action menu."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.relay_distillation.pilot_panel import MENUS


def plot(report, output):
    displays = report["panels"]["stage"]["set"]["displays"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.5), sharey=True)
    fig.subplots_adjust(left=0.32, right=0.97, bottom=0.14, top=0.76, wspace=0.16)
    fig.text(0.035, 0.93, "Reading both defaults after the same edit",
             fontsize=16, weight="semibold")
    fig.text(0.035, 0.875, "Each cell counts the cases with both donors correct in both clause orders (out of 16).",
             fontsize=10, color="#37434a")
    labels = [" / ".join(options) for options in MENUS]
    for ax, display, title in zip(axes, ("fitted", "reversed"), ("Training row order", "Reversed row order"), strict=True):
        menus = displays[display]["by_menu"]
        values = np.asarray([[menus[str(m)][key] for key in ("direct", "composed")] for m in range(len(MENUS))])
        if any(m["units"] != 16 for m in menus.values()):
            raise ValueError("Different denominators across action menus")
        ax.imshow(values, vmin=0, vmax=16, cmap="Blues", aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=12, pad=9)
        ax.set_xticks([0, 1], ["Direct", "Name + role"])
        ax.set_yticks(range(len(MENUS)), labels)
        ax.set_xticks(np.arange(0.5, 2), minor=True)
        ax.set_yticks(np.arange(0.5, len(MENUS)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=12,
                    color="white" if value >= 10 else "#163141")
    fig.text(0.035, 0.04, "2 tables × 2 input forms × 4 edited addresses per menu. Frozen Gemma 2 9B states.",
             fontsize=9, color="#37434a")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(json.loads(args.result.read_bytes()), args.output)
