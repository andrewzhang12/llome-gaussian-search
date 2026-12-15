"""Best-score trajectories for two separate cohorts of six paired seeds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
studies=[
    ("First comparison · seeds 401–406",range(401,407),
      [("heldout","baseline","Likelihood baseline"),("heldout","fixed","Fixed Gaussian"),("heldout","learned","Learned Gaussian")]),
    ("Feasibility-aware comparison · seeds 501–506", range(501,507),
      [("reference-on-501","fixed","Original fixed Gaussian"),("feasibility/heldout","fixed","Feasibility-aware fixed"),
       ("feasibility/heldout","learned","Feasibility-aware learned")])]
fig,axes=plt.subplots(1,2,figsize=(10.3,4.3),sharey=True,layout="constrained")
for ax,(title,seeds,arms) in zip(axes,studies):
    for (folder,mode,name),color,marker in zip(arms,["#344A5E","#158382","#BC532D"],["o","s","D"]):
        trials=[json.loads((ROOT/folder/f"{s}-{mode}"/"complete.json").read_text()) for s in seeds]
        calls=np.asarray([r["calls"] for r in trials[0]])/1000
        means=np.mean([[r["best"] for r in run] for run in trials],axis=0)
        ax.plot(calls,means,color=color,marker=marker,label=name,ms=4,linewidth=2)
    ax.set(title=title,xlabel="True evaluations (thousands)",ylim=(0,1.02),xticks=[10,14,18,22,26,30])
    ax.grid(axis="y",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(fontsize=9,loc="upper left")
axes[0].set_ylabel("Mean best true score found")
fig.savefig(ROOT/"study-curves.png",dpi=155)
