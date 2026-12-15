"""Paired contrasts on fresh seeds, including original-ridge fixed comparator."""
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=json.loads((HERE/'protocol.json').read_text())['paired_seeds']


def measure(folder):
    data=json.loads((folder/'complete.json').read_text())
    best=np.array([r['best'] for r in data])
    calls=np.array([r['calls'] for r in data])
    assert np.array_equal(calls,np.arange(10000,30001,2000))
    return dict(endpoint=float(best[-1]),normalized_area=float(np.trapezoid(best,calls)/20000),
                new_mean=float(np.mean([r['batch_mean_zero_invalid'] for r in data[1:]])),
                feasible=float(np.mean([r['batch_feasible'] for r in data[1:]])))


def delta(a,b):
    diff=np.array(a)-b
    boot=np.random.default_rng(1776).choice(diff,(10000,len(diff))).mean(axis=1)
    perms=np.array(list(product([1,-1],repeat=len(diff))))@diff/len(diff)
    return dict(mean=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((diff>1.e-10).sum()),ties=int((abs(diff)<=1.e-10).sum()),
                losses=int((diff< -1.e-10).sum()),by_seed=diff.tolist(),
                exact_pair_permutation_p=float(np.mean(abs(perms)>=abs(diff.mean())-1.e-12)))


def main():
    scores={}
    for seed in SEEDS:
        scores['original-fixed',seed]=measure(HERE.parent/'reference-on-501'/f'{seed}-fixed')
        for m in ('fixed','learned'):
            scores['feasibility-'+m,seed]=measure(HERE/'heldout'/f'{seed}-{m}')
    methods=['original-fixed','feasibility-fixed','feasibility-learned']
    fields=list(scores[methods[0],SEEDS[0]])
    out=dict(seeds=SEEDS,method_means={},contrasts={})
    for m in methods:
        out['method_means'][m]={f:float(np.mean([scores[m,s][f] for s in SEEDS])) for f in fields}
    for a,b in [(methods[1],methods[0]),(methods[2],methods[1]),(methods[2],methods[0])]:
        out['contrasts'][a+'_minus_'+b]={f:delta([scores[a,s][f] for s in SEEDS],[scores[b,s][f] for s in SEEDS]) for f in fields}
    (HERE/'paired-package.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out['method_means'],indent=2))

if __name__=='__main__':
    main()
