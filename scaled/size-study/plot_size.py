"""Show the three paired terminal scores in each ranking condition."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COLORS = ["#276383", "#a94e27", "#38755a"]


def main():
    with (HERE / "endpoints.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    seeds = sorted({int(r["seed"]) for r in rows})
    values = {(r["policy"], int(r["seed"]), r["size"]): float(r["terminal_best"]) for r in rows}
    panels = [("baseline","Likelihood only"), ("fixed","Fixed Gaussian"),
              ("learned","Learned Gaussian")]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), sharey=True)
        for ax,(policy,title) in zip(axes,panels):
            for i,seed in enumerate(seeds):
                jitter = .045 * (i - 1)
                score = [values[policy,seed,size] for size in ("small","medium")]
                ax.plot([jitter,1+jitter], score, marker="o", color=COLORS[i],
                        lw=1.5, markersize=5, zorder=2)
            ax.set_title(title, fontsize=11, pad=7)
            ax.set_xticks([0,1], ["228k","898k"])
            ax.set_xlim(-.22,1.22)
            ax.set_ylim(-.025,1.035)
            ax.set_yticks([0,.25,.5,.75,1])
            ax.grid(axis="y", color="#dadfe2", linewidth=.65)
            ax.tick_params(length=3, colors="#253340")
            ax.spines["bottom"].set_color("#98a6ad")
            ax.spines["left"].set_color("#98a6ad")
        axes[0].set_ylabel("Best score at 30,000 calls")
        fig.supxlabel("Trainable editor parameters", y=.18, fontsize=10)
        legend=[Line2D([0],[0],color=color,marker="o",lw=1.5,markersize=4,
                       label=f"Seed {seed}") for color,seed in zip(COLORS,seeds)]
        fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.52,.0),
                   frameon=False,ncol=3,fontsize=9)
        fig.subplots_adjust(left=.10,right=.98,bottom=.36,top=.87,wspace=.17)
        for ext in ("pdf", "png"):
            fig.savefig(HERE / f"size-pairs.{ext}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()
