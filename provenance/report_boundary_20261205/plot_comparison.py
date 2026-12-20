"""Plot the paired prefix conditions at writing and at the two read-back controls."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE/path).read_bytes())

def main():
    source = read("prefix/result.json")
    literal = read("prefix/semantic-audit.json")
    native = read("result.json")["paired_native"]
    replay = read("reuse/result.json")["paired_edits"]
    pairs = [
        ("Write the correct four rows and both roles", "Matched writing prompts",
         source["compact"]["full_fields"], literal["counts"]["correct_six"], source["full"]["reports"]),
        ("Use a supplied correct report", "Paired edits with correct target reversal",
         native["faithful"]["target"], native["full_faithful"]["target"], native["faithful"]["n"]),
        ("Use a report the model wrote correctly", "Paired edits with correct target reversal",
         replay["all/compact"]["target"], replay["all/full"]["target"], replay["all/full"]["n"]),
    ]
    fig, ax = plt.subplots(figsize=(7.4,4.25))
    grid = blended_transform_factory(ax.transAxes, ax.transData)
    for j,(title,unit,compact,full,n) in enumerate(pairs):
        y=2-j
        ax.text(0,y+.25,title,transform=grid,fontsize=11,weight="bold")
        ax.text(0,y+.07,unit,transform=grid,fontsize=8.5,color="#3e4952")
        a,b=100*compact/n,100*full/n
        ax.plot([a,b],[y-.13]*2,color="#a7b6ba",lw=2)
        for x,v,c in ((a,compact,"#a14e29"),(b,full,"#0b6a72")):
            ax.scatter([x],[y-.13],s=43,color=c,zorder=3)
            is_right = x>92
            ax.annotate(f"{v}/{n}",(x,y-.13),xytext=(-7 if is_right else 7,-1),
                        textcoords="offset points",ha="right" if is_right else "left",va="top",color=c,fontsize=9,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.7))
    for label,c in (("8 retained positions","#a14e29"),("Full prefix available","#0b6a72")):
        ax.scatter([],[],s=40,color=c,label=label)
    ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(-.02,1.015),ncol=2,fontsize=9)
    ax.set_ylim(-.6,2.48);ax.set_xlim(-2,102);ax.set_yticks([])
    ax.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    ax.tick_params(bottom=False,labelsize=9)
    ax.spines[["top","left","right"]].set_visible(False)
    fig.suptitle("Writing a policy and using the written policy",ha="left",x=.07,y=.98,fontsize=15,weight="bold")
    fig.subplots_adjust(left=.07,right=.97,top=.78,bottom=.09)
    fig.savefig(HERE/"writing-and-reading.png",dpi=160,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    main()
