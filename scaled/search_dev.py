"""Development only. Build frozen snapshots from small LLOME-style abstract-symbol runs."""
from pathlib import Path
import itertools
import json
import sys

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiment import features
from model import Editor
from synthetic import EhrlichTask
from search_policy import SearchConfig, solve

SEEDS = [201,202,203,204]
torch.set_num_threads(1)


def sample_pool(seed, task_seed=0, include_history=False):
    task = EhrlichTask(seed=task_seed, length=32, alphabet_size=32, motif_count=4, motif_length=4, quantization=4)
    x, y = task.initial_pool(256,seed)
    rng = np.random.default_rng(seed)
    editor = Editor(task.alphabet_size,task.length,seed)
    project = rng.normal(size=(32,8))/np.sqrt(32)
    for outer in range(4):
        known = set(map(tuple,x))
        labels = np.where(np.isfinite(y), y, -.05)
        editor.fit(x,labels,steps=48)
        model = Ridge(alpha=.3).fit(features(x,32),labels)
        parents = x[rng.choice(np.argsort(-labels)[:64],size=18,replace=False)]
        pool, base = editor.refine(parents,seed=int(rng.integers(2**30)),depth=4,branches=8)
        novel = []
        for i,row in enumerate(pool):
            key = tuple(row)
            if key not in known:
                novel.append(i)
                known.add(key)
        pool, base = pool[novel], base[novel]
        f = features(pool,32)
        predicted = model.predict(f)
        desc = f[:,:32] @ project
        base = (base-base.mean())/max(base.std(),1e-8)
        truth = task.score(pool)
        if include_history:
            yield desc,predicted,base,truth,x,y,pool
        else:
            yield desc,predicted,base,truth
        next_rows = rng.choice(len(pool),48,replace=False,p=softmax(base))
        x, y = np.vstack([x,pool[next_rows]]),np.r_[y,truth[next_rows]]


def main():
    folder = HERE/"development"
    folder.mkdir(exist_ok=True)
    entries = []
    for seed in SEEDS:
        for stage,(desc,pred,base,truth) in enumerate(sample_pool(seed)):
            rng = np.random.default_rng(seed*10+stage)
            # Common Gumbel draws select a batch of 32 without replacement.
            noise = rng.gumbel(size=(16,len(truth)))
            for mode,scale,step in itertools.product(["fixed","diagonal","path"],[.35,.8],[.4,1.0]):
                config = SearchConfig(mode=mode,scale=scale,step=step)
                lp,trace = solve(config,desc,pred,base,np.random.default_rng(seed*10+stage))
                idx = np.argpartition(lp+noise,-32,axis=1)[:,-32:]
                best = np.max(np.where(np.isfinite(truth[idx]),truth[idx],0.),axis=1)
                entries.append(dict(seed=seed,stage=stage,mode=mode,scale=scale,step=step,
                                    best=float(best.mean()), expected_proxy=trace["proxy_expectation"],
                                    cond=trace["condition_number"]))
        print(seed,flush=True)
    (folder/"policy-grid.json").write_text(json.dumps(entries,indent=1))
    ranking = []
    for mode,scale,step in itertools.product(["fixed","diagonal","path"],[.35,.8],[.4,1.0]):
        group = [r for r in entries if (r["mode"],r["scale"],r["step"])==(mode,scale,step)]
        ranking.append(dict(mode=mode,scale=scale,step=step,
                            best=float(np.mean([r["best"] for r in group])),
                            expected_proxy=float(np.mean([r["expected_proxy"] for r in group]))))
    # Selection criterion: mean true batch-best on development, then proxy.
    ranking.sort(key=lambda r:(r["best"],r["expected_proxy"]),reverse=True)
    print(json.dumps(ranking, indent=1))
    (folder/"ranked.json").write_text(json.dumps(ranking,indent=2))
    fixed = next(r for r in ranking if r["mode"]=="fixed")
    # Match the tuned fixed arm's width and mean step exactly for ablation.
    adaptive = next(r for r in ranking if r["mode"]!="fixed" and
                    r["scale"]==fixed["scale"] and r["step"]==fixed["step"])
    choices = {name:{k:row[k] for k in ("mode","scale","step")} for name,row in
               (("fixed",fixed),("learned",adaptive))}
    (HERE/"search_choice.py").write_text("# Selected on seeds 201--204 before confirmatory runs.\nCHOICES = "+repr(choices)+"\n")
    print(choices)


if __name__ == "__main__":
    main()
