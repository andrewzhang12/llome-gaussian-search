"""Transfer the frozen synthetic-development policy to archived, anonymized rows."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from confirm import load_new_panels, replay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from search_policy import fit_controls
from search_choice import CHOICES


def trial(x, y, seed, method):
    known = np.random.default_rng([seed, 1]).choice(len(x), replay.INITIAL, replace=False)
    seen = np.zeros(len(x),dtype=bool)
    seen[known] = True
    for step in range(1,replay.ROUNDS+1):
        remaining = np.flatnonzero(~seen)
        reward, features = replay.acquisition_inputs(x,known,y[known],remaining)
        rng = np.random.default_rng([seed,step,2])
        logits = fit_controls(method,features,reward,reward,rng)
        noise = np.random.default_rng([seed,step,3]).gumbel(size=len(x))
        take = remaining[np.argpartition(logits+noise[remaining],-replay.BATCH)[-replay.BATCH:]]
        assert not seen[take].any()
        seen[take] = True
        known = np.concatenate((known,take))
    assert len(known) == 120 and seen.sum() == 120
    return float(y[known].max())


def main():
    data = []
    for i,(x,y) in enumerate(load_new_panels()):
        for s in range(861,869):
            record = {m:trial(x,y,s,m) for m in replay.METHODS}
            data.append(dict(panel=i,seed=s,**record))
    with (HERE/"locked-endpoints.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    ends = {m:np.array([r[m] for r in data]).reshape(12,8) for m in replay.METHODS}
    stats = {"configs":CHOICES, "means":{k:v.mean() for k,v in ends.items()}}
    for a,b in [("fixed","baseline"),("learned","fixed"),("learned","baseline")]:
        d = ends[a]-ends[b]
        boot = np.random.default_rng(617).choice(d.mean(axis=1),size=(20000,12)).mean(axis=1)
        stats[a+" minus "+b] = dict(mean=d.mean(),panel_boot_95=np.quantile(boot,[.025,.975]).tolist(),
            wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
    (HERE/"locked-summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
