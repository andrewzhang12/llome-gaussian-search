"""Evaluate the fixed policies on common held-out abstract-symbol proposal pools."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from search_dev import sample_pool
from search_choice import CHOICES
from search_policy import solve, SearchConfig

SEEDS = tuple(range(611,627))
STAGES = (0, 1, 2, 4, 8)
METRICS = ("proxy_return", "true_return", "true_best", "true_top_4", "feasible")


def interval(means):
    # Paired by seed. Each resampling unit owns four pools and sixteen batch draws per pool.
    means = np.asarray(means)
    samples = np.random.default_rng(518).choice(means,(20000,len(means))).mean(axis=1)
    return dict(mean=float(means.mean()), ci=np.quantile(samples,[.025,.975]).tolist())


def evaluate():
    rows = []
    for seed in SEEDS:
        for t,(x,pred,base,truth) in enumerate(sample_pool(seed,task_seed=50494)):
            key = seed*10+t
            noise = np.random.default_rng(key).gumbel(size=(16,len(truth)))
            feasible = np.isfinite(truth)
            reported = np.where(feasible,truth,0.)
            utility = np.where(feasible,truth,-.05)
            rho = float(spearmanr(pred,utility).statistic)
            for arm, conf in CHOICES.items():
                for stage in STAGES:
                    if stage:
                        logits,trace = solve(SearchConfig(**conf,iterations=stage),x,pred,base,np.random.default_rng(key))
                    else:
                        logits = base
                    ids = np.argpartition(logits+noise,-32,axis=1)[:,-32:]
                    selected = np.sort(reported[ids],axis=1)
                    rows.append(dict(seed=seed,pool=t,method=arm,step=stage,
                                     rho=rho,pool_feasible=feasible.mean(),pool_size=len(truth),
                                     proxy_return=pred@softmax(logits), true_return=utility@softmax(logits),
                                     true_best=selected[:,-1].mean(),true_top_4=selected[:,-4:].mean(),
                                     feasible=feasible[ids].mean()))
        print(seed,flush=True)
    with (HERE/'pools.csv').open('w') as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows


def summarize(rows):
    summary = {'seeds':list(SEEDS),'step':{}}
    for step in STAGES:
        chosen=[r for r in rows if r["step"]==step]
        result={}
        for metric in METRICS:
            fixed=np.array([np.mean([r[metric] for r in chosen if r['seed']==s and r['method']=='fixed']) for s in SEEDS])
            learned=np.array([np.mean([r[metric] for r in chosen if r['seed']==s and r['method']=='learned']) for s in SEEDS])
            result[metric]={"fixed":float(fixed.mean()),"learned":float(learned.mean()),"paired":interval(learned-fixed)}
        summary['step'][step]=result
    chosen=[r for r in rows if r['step']==8 and r['method']=='fixed']
    summary['proxy_true_spearman']=interval([np.nanmean([r['rho'] for r in chosen if r['seed']==s]) for s in SEEDS])
    summary['mean_candidates']=float(np.mean([r['pool_size'] for r in chosen]))
    summary['ranks_undefined']=int(np.sum([not np.isfinite(r['rho']) for r in chosen]))
    summary['global_feasible']=float(np.mean([r['pool_feasible'] for r in chosen]))
    print(summary['step'][8],summary['proxy_true_spearman'],flush=True)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    summarize(evaluate())
