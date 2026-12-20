"""Show where the report was available for matched edits and questions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize


HERE = Path(__file__).resolve().parent
ROUTES = (("early_suffix", "restored"), ("late_suffix", "full"))


def draw():
    result = json.loads((HERE / "result.json").read_text())["settings"]
    colors = LinearSegmentedColormap.from_list("reversal", ["#ecf1f0", "#95c6b8", "#0c615e"])
    norm = Normalize(0, 128)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.65))
    for ax, (setting, label) in zip(axes, (("zero","Original embeddings"),("learned","Learned offsets")), strict=True):
        data = result[setting]["strata"]["all"]
        cells = [[data[route]["target"] for route in row] for row in ROUTES]
        ax.imshow(cells, cmap=colors, norm=norm)
        ax.set_title(label, fontsize=12, weight="bold", pad=12)
        ax.set_xticks([0, 1], ["Absent", "Present"])
        ax.set_yticks([0, 1], ["Absent", "Present"])
        ax.set_xlabel("Report at question time", fontsize=10)
        ax.set_ylabel("Report at edit time", fontsize=10)
        ax.tick_params(length=0, labelsize=10)
        for i,row in enumerate(ROUTES):
            for j,route in enumerate(row):
                cell = data[route]
                ink = "white" if cell["target"] > 75 else "#102b2f"
                ax.text(j,i-.12,f'{cell["target"]}/128',ha="center",va="center",fontsize=16,weight="bold",color=ink)
                ax.text(j,i+.16,f'{cell["joint"]} fully correct',ha="center",va="center",fontsize=8,color=ink)
        for line in ax.spines.values():
            line.set_visible(False)
        ax.axhline(.5, color="white", lw=2)
        ax.axvline(.5, color="white", lw=2)
    fig.suptitle("Correct reversal of the edited row for both donors",ha="left",x=.06,y=.95,fontsize=15,weight="bold")
    fig.text(.06,.045,"Fully correct includes all three untouched rows. The edit instruction is retained in all four cells.",fontsize=9)
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.22,wspace=.31)
    fig.savefig(HERE / "timing.png", dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
