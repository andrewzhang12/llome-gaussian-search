"""Aggregate paired seeds and plot the four separate score trajectories."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("baseline", "fixed", "learned")


def comparison(left, right):
    d = np.asarray(left) - np.asarray(right)
    samples = np.random.default_rng(421).choice(d, (10000, len(d))).mean(axis=1)
    return dict(delta=float(d.mean()), wins=int((d>0).sum()), ties=int((d==0).sum()),
                losses=int((d<0).sum()), interval=np.quantile(samples,[.025,.975]).tolist())


def read_trials(name):
    trials = {}
    for suffix in ("", "-repeat"):
        folder = ROOT / "results" / (name + suffix)
        seeds = json.loads((folder / "settings.json").read_text())["seeds"]
        for seed in seeds:
            for method in METHODS:
                with (folder / f"{seed}-{method}.csv").open() as file:
                    rows = list(csv.DictReader(file))
                assert [int(r["calls"]) for r in rows] == list(range(64, 161, 16))
                trials[seed, method] = rows
    seeds = sorted(s for s,m in trials if m == "baseline")
    info, final = {}, {}
    for method in METHODS:
        runs = [trials[s, method] for s in seeds]
        scores = np.array([[float(r["best"]) for r in run] for run in runs])
        final[method] = scores[:, -1]
        info[method] = dict(mean_curve=scores.mean(axis=0).tolist(), final_by_seed=final[method].tolist(),
                            improved_seeds=int((scores[:,-1]>scores[:,0]).sum()),
                            feasible_after_start=float(np.mean([float(r["batch_feasible"]) for run in runs for r in run[1:]])),
                            average_trial_seconds=float(np.mean([sum(float(r["elapsed_s"]) for r in run) for run in runs])))
    assert all(trials[s,m][0]["best"] == trials[s,"baseline"][0]["best"] for s in seeds for m in METHODS)
    diffs = {f"{a}_minus_{b}":comparison(final[a],final[b]) for a,b in
             [("fixed","baseline"),("learned","baseline"),("learned","fixed")]}
    return dict(seeds=seeds, methods=info, paired=diffs)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), layout="constrained")
    summary = {}
    tasks = ["compact", "paper-f2", "synthetic_control_summary", "summary"]
    titles = ["Shorter Ehrlich puzzle", "Ehrlich f₂ dimensions · pilot instance",
              "Fixed catalog · synthetic score", "Same catalog · measured TFBind8 score"]
    for j,(name,title,ax) in enumerate(zip(tasks,titles,axes.flat)):
        if j < 2:
            summary[name] = data = read_trials(name)
            curves = {m:data["methods"][m]["mean_curve"] for m in METHODS}
            calls = np.arange(64,161,16)
        else:
            data = json.loads((ROOT/"replay"/(name+".json")).read_text())
            curves = data["mean_best_by_round"]
            calls = np.arange(48,121,12)
        for m,color,style,marker,label in zip(METHODS,["#334155","#007784","#C2601A"],
                                               ["-","--",":"],["o","s","x"],
                                               ["Baseline","Fixed Gaussian","Learned Gaussian"]):
            ax.plot(calls,curves[m],lw=2.3,c=color,ls=style,marker=marker,ms=4,label=label)
        ax.set(title=title, xlabel="Total paid evaluations", ylabel="Mean best score found")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_xticks(calls[::2])
    axes[0,0].legend(fontsize=9)
    fig.suptitle("Best score reached as the evaluation budget grows",fontsize=16)
    fig.savefig(ROOT/"results"/"score-curves.png",dpi=160)
    (ROOT/"results"/"synthetic-summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
