"""Summarize the six paired held-out trials. AUC is normalized trapezoidal area per query."""
import csv,json,itertools
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def main(protocol_file=HERE/'protocol.json', results=HERE/'heldout'):
    protocol=json.loads(protocol_file.read_text())
    seeds=protocol['paired_seeds']
    methods=protocol['methods']
    runs={}
    hits={m:[] for m in methods}
    rows=[]
    for seed in seeds:
        for method in methods:
            folder=results/f'{seed}-{method}'
            curve=json.loads((folder/'complete.json').read_text())
            calls=np.array([r['calls'] for r in curve])
            assert np.array_equal(calls,np.arange(10000,30001,2000))
            best=np.array([r['best'] for r in curve])
            assert (np.diff(best)>=0).all()
            hits[method].append(int(calls[np.argmax(best>=1)]) if np.any(best>=1) else None)
            metrics=dict(best=float(best[-1]),auc=float(np.trapezoid(best,calls)/(calls[-1]-calls[0])),
                         feasible=float(np.mean([r['batch_feasible'] for r in curve[1:]])),
                         mean_new_zero_invalid=float(np.mean([r['batch_mean_zero_invalid'] for r in curve[1:]])),
                         seconds=sum(r['elapsed'] for r in curve[1:]),
                         new_unique=sum(r['new_unique'] for r in curve[1:]))
            rows.append(dict(seed=seed,method=method,**metrics))
            runs[seed,method]=metrics
    with (results/'endpoints.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    out={'methods':{},'comparisons':{},'calls_at_first_optimal_batch_by_seed':hits}
    for method in methods:
        out['methods'][method]={k:float(np.mean([runs[s,method][k] for s in seeds])) for k in metrics}
    for a,b in [('fixed','baseline'),('learned','baseline'),('learned','fixed')]:
        if a not in methods or b not in methods:
            continue
        stats={}
        for metric in ['best','auc','feasible','mean_new_zero_invalid']:
            delta=np.array([runs[s,a][metric]-runs[s,b][metric] for s in seeds])
            bootstrap=np.random.default_rng(644).choice(delta,size=(10000,len(seeds))).mean(1)
            perms=np.asarray(list(itertools.product([1,-1],repeat=len(seeds))))@delta/len(seeds)
            stats[metric]=dict(difference=float(delta.mean()),by_seed=delta.tolist(),
                               wins=int((delta>1e-10).sum()),ties=int((np.abs(delta)<=1e-10).sum()),
                               losses=int((delta< -1e-10).sum()),
                               bootstrap_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
                               exact_sign_flip_p=float((np.abs(perms)>=abs(delta.mean())-1e-12).mean()))
        out['comparisons'][a+'-'+b]=stats
    (results/'summary.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out['methods'],indent=2))

if __name__=='__main__':
    main()
