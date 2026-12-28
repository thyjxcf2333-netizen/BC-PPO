"""Render the archived training records. This script never invokes a simulator."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

STYLES = {"Independent":("#425267","o"),"Lookahead":("#9b4600","s"),"BC":("#006c79","D")}


def draw(data,out):
    with data.open(encoding="utf8", newline="") as stream:
        records = list(csv.DictReader(stream))
    with mpl.rc_context({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none",
                         "svg.hashsalt":"bc-ppo-v2","axes.edgecolor":"#b5bdc2",
                         "text.color":"#183143","axes.labelcolor":"#183143",
                         "xtick.color":"#344a5b","ytick.color":"#344a5b"}):
        fig,axes=plt.subplots(3,1,figsize=(9,6.2),sharex=True,sharey=True)
        fig.subplots_adjust(left=.095,right=.759,top=.82,bottom=.16,hspace=.23)
        fig.text(.068,.925,"Validation across one million decision events",fontsize=17,weight="bold")
        fig.text(.068,.871,"Synthetic orders   /   Seed 42   /   Mean flow time (MFT) on 90 fixed instances per checkpoint",
                 color="#445666",fontsize=10)
        for ax,(mode,(color,marker)) in zip(axes,STYLES.items()):
            points=[(int(r["events"]),float(r["mft"])) for r in records if r["mode"]==mode]
            if len(points)!=20 or len(set(t for t,_ in points))!=20:
                raise ValueError("expected all 20 validation observations")
            step,score=min(points,key=lambda pair:(pair[1],pair[0]))
            ax.set_axisbelow(True)
            ax.grid(axis="y",lw=.65,color="#d9e0e3")
            ax.plot(*zip(*points),color=color,lw=1.65,marker=marker,markersize=3.7)
            ax.scatter([step],[score],facecolor="white",edgecolor=color,s=86,linewidth=1.7,zorder=3)
            ax.scatter([step],[score],color=color,s=10,zorder=4)
            ax.text(1.04,.71,mode,color=color,transform=ax.transAxes,weight="bold",fontsize=12)
            ax.text(1.04,.41,f"Best MFT  {score:.3f}",transform=ax.transAxes)
            ax.text(1.04,.16,f"{step:,} events",transform=ax.transAxes,color="#445666",fontsize=9)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(length=0,pad=6)
            ax.set_xlim(0,1020000)
            ax.margins(y=.17)
            ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        axes[1].set_ylabel("MFT  (simulation time)",labelpad=11)
        axes[-1].set_xticks(range(0,1000001,200000))
        axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{int(x):,}"))
        fig.text(.43,.078,"Training events",ha="center")
        fig.text(.068,.021,"Circles mark the earliest minimum on each curve. Lower is better. No smoothing or test-set selection.",
                 color="#445666",fontsize=9)
        fig.savefig(out.with_suffix(".svg"),metadata={"Date":None})
        fig.savefig(out.with_suffix(".png"),dpi=150)
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    draw(args.csv,args.output)
