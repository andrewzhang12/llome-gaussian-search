"""Plot primary endpoints and trajectories for the six matched experiment seeds."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE/"protocol.json").read_text())
SEEDS = PROTOCOL["paired_seeds"]
METHODS = PROTOCOL["methods"]
COLORS = ["#344A5E","#158382","#BC532D"]
NAMES = ["Likelihood baseline","Fixed Gaussian","Learned Gaussian"]

def main():
    curves = {}
    for method in METHODS:
        traces = []
        for seed in SEEDS:
            rows = json.loads((HERE/"heldout"/f"{seed}-{method}"/"complete.json").read_text())
            traces.append([row["best"] for row in rows])
        curves[method] = np.array(traces)
    fig, (ax, pair) = plt.subplots(1, 2, figsize=(10.2,4.35),
                                   gridspec_kw={"width_ratios":[1.75,1]},layout="constrained")
    for name,method,c,marker in zip(NAMES,METHODS,COLORS,["o","s","D"]):
        ax.plot(np.arange(10,32,2),curves[method].mean(axis=0),label=name,color=c,marker=marker,ms=4,lw=2)
    ax.set(title="Mean of six runs",xlabel="Total evaluations (thousands)",ylabel="Best true score found",ylim=(0,1.04))
    ax.legend(fontsize=9,loc="upper left")
    for i,seed in enumerate(SEEDS):
        a,b = curves["fixed"][i,-1],curves["learned"][i,-1]
        pair.plot([a,b],[i,i],color="#989FA3",zorder=1,lw=1.8)
        pair.scatter([a],[i],s=66,facecolors="none",edgecolors=COLORS[1],linewidths=1.8,marker="s",zorder=2)
        pair.scatter([b],[i],s=25,color=COLORS[2],marker="D",zorder=3)
    pair.set(yticks=range(len(SEEDS)),yticklabels=[str(s) for s in SEEDS],xlabel="Best score at 30,000 evaluations",ylabel="Paired seed",title="Fixed and learned endpoints")
    pair.invert_yaxis()
    for a in (ax,pair):
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.2)
    fig.suptitle("Ehrlich f₂  ·  shared genetic warm start and equal evaluation budgets",fontsize=13)
    fig.savefig(HERE/"heldout"/"comparison.png",dpi=160)


if __name__ == "__main__":
    main()
