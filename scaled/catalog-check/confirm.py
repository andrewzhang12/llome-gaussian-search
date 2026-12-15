"""Repeat the three frozen retrieval policies on disjoint historical panels.

The original 2,048 records and orientation-equivalent copies are excluded.
Only aggregate scores and panel/seed statistics are stored.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "replay"))
import replay


def load_new_panels():
    x, y = replay.read_array("x"), replay.read_array("y").ravel()
    values, first = np.unique(x, axis=0, return_index=True)
    code = 4**np.arange(8)
    reps = np.flatnonzero(values @ code <= (3-values[:, ::-1]) @ code)
    old_rng = np.random.default_rng(61717)
    old = old_rng.choice(reps, replay.PANEL_SIZE, replace=False)
    projection = old_rng.normal(size=(32,12))
    candidate = np.setdiff1d(reps, old)
    rng = np.random.default_rng(913522)
    chosen = rng.permutation(candidate)[:12*replay.PANEL_SIZE].reshape(12,-1)
    assert np.intersect1d(old, chosen).size == 0 and np.unique(chosen).size == chosen.size
    for ids in chosen:
        z = np.eye(4)[values[ids]].reshape(len(ids),32) @ projection
        z = (z-z.mean(axis=0))/z.std(axis=0)
        yield z, y[first[ids]].astype(float)


def main():
    rows = []
    for panel,(features,scores) in enumerate(load_new_panels()):
        for seed in range(861,869):
            for method in replay.METHODS:
                traj = replay.trial(features,scores,seed,method)
                rows.append(dict(panel=panel,seed=seed,method=method,
                                 start=traj[0]["best"],best=traj[-1]["best"]))
        print("Completed panel", panel+1, flush=True)
    here = Path(__file__).resolve().parent
    with (here/"endpoints.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    groups = {m:np.array([r["best"] for r in rows if r["method"]==m]).reshape(12,8)
              for m in replay.METHODS}
    stats = {"panels":12,"seeds_per_panel":8,"hands_off_endpoint":"best after 120 reveals",
             "mean":{m:float(v.mean()) for m,v in groups.items()},
             "mean_start":float(np.mean([r["start"] for r in rows]))}
    for a,b in [("fixed","baseline"),("learned","fixed")]:
        d = groups[a]-groups[b]
        panel_avg = d.mean(axis=1)
        boot = np.random.default_rng(617).choice(panel_avg, size=(20000,12)).mean(axis=1)
        stats[a+" minus "+b] = {"mean":float(d.mean()),"win_tie_loss":[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())],
                                "by_panel":panel_avg.tolist(),"panel_boot_95":np.quantile(boot,[.025,.975]).tolist()}
    (here/"summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
