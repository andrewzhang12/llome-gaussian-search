"""Development lock followed by fresh paired frozen-pool confirmation."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from search_dev import sample_pool
from search_policy import solve,SearchConfig
from proxy import FeasibleProxy,inputs
from covariance import solve_metric


def metric_rows(mode):
    choices=None if mode=='dev' else json.loads((HERE/'lock.json').read_text())
    seeds=[201,202,203,204] if mode=='dev' else list(range(701,717))
    rows=[]
    for seed in seeds:
        for j,(token,original,base,y,x,labels,strings) in enumerate(sample_pool(seed,0 if mode=='dev' else 50494,True)):
            key=10*seed+j
            noise=np.random.default_rng(key).gumbel(size=(16,len(y)))
            true=np.where(np.isfinite(y),y,-.05)
            original_rho=spearmanr(original,true).statistic
            # A paired secondary reference from the earlier single-regression setup.
            original_lp,_=solve(SearchConfig(mode='fixed',scale=.35,step=.4),token,original,base,np.random.default_rng(key))
            original_ids=np.argpartition(original_lp+noise,-32,axis=1)[:,-32:]
            original_best=np.maximum(0,true[original_ids]).max(axis=1).mean()
            original_feasible=np.isfinite(y[original_ids]).mean()
            for prior in ([.25,.60] if choices is None else [choices['unknown_prior']]):
                proxy=FeasibleProxy(x,labels,unknown_prior=prior)
                desc,pred=inputs(proxy,strings,token)
                rho=spearmanr(pred,true).statistic
                for step in ([.4,1.] if choices is None else [choices['step']]):
                    for arm in (('fixed','diagonal','metric') if choices is None else ('fixed',choices['modes'][1])):
                        settings=SearchConfig(mode=arm,scale=.35,step=step)
                        optimizer=solve_metric if arm=="metric" else solve
                        lp,trace=optimizer(settings,desc,pred,base,np.random.default_rng(key))
                        ids=np.argpartition(lp+noise,-32,axis=1)[:,-32:]
                        values=np.sort(np.maximum(0,true[ids]),axis=1)
                        rows.append(dict(seed=seed,pool=j,prior=prior,step=step,method=arm,rho=rho,
                                         original_rho=original_rho,original_best=original_best,original_feasible=original_feasible,proxy=pred@softmax(lp),
                                         true_single=true@softmax(lp),best=values[:,-1].mean(),
                                         top4=values[:,-4:].mean(),feasible=np.isfinite(y[ids]).mean(),
                                         condition=trace['condition_number']))
        print(seed,flush=True)
    with (HERE/f'{mode}-pools.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows


def ci(x):
    return np.quantile(np.random.default_rng(841).choice(x,(20000,len(x))).mean(axis=1),[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','confirm'])
    args=parser.parse_args()
    rows=metric_rows(args.mode)
    if args.mode=='dev':
        # First tune the proxy by arm-neutral ranking, then tune the fixed reference
        # for true best retrieved. Keep both arms identical in scalar settings.
        prior=max((.25,.60),key=lambda v:np.mean([r['rho'] for r in rows if r['prior']==v]))
        step=max((.4,1.),key=lambda v:np.mean([r['best'] for r in rows if r['prior']==prior and r['step']==v and r['method']=='fixed']))
        adaptive=max(('diagonal','metric'),key=lambda arm:np.mean([r['best'] for r in rows if r['prior']==prior and r['step']==step and r['method']==arm]))
        cfg={'unknown_prior':prior,'step':step,'scale':.35,'modes':['fixed',adaptive],'dev_seeds':[201,202,203,204]}
        (HERE/'lock.json').write_text(json.dumps(cfg,indent=2))
    else:
        cfg=json.loads((HERE/'lock.json').read_text())
    matched=[r for r in rows if r['prior']==cfg['unknown_prior'] and r['step']==cfg['step']]
    seeds=sorted({r['seed'] for r in matched})
    out={'config':cfg,'seeds':seeds}
    for metric in ('best','top4','feasible','proxy','true_single','rho','original_rho','condition'):
        vals={a:np.array([np.mean([r[metric] for r in matched if r['method']==a and r['seed']==s]) for s in seeds]) for a in cfg['modes']}
        dif=vals[cfg['modes'][1]]-vals['fixed']
        out[metric]={k:float(v.mean()) for k,v in vals.items()}
        out[metric].update(diff=float(dif.mean()),ci=ci(dif))
    by_seed=lambda name: np.array([np.mean([r[name] for r in matched if r['method']=='fixed' and r['seed']==s]) for s in seeds])
    gain=by_seed('rho')-by_seed('original_rho')
    out['rho_gain']={'mean':float(gain.mean()),'ci':ci(gain)}
    if args.mode=='confirm':
        for m in ['best','feasible']:
            before=by_seed('original_'+m)
            diff=by_seed(m)-before
            out['package_'+m]={'old_fixed':float(before.mean()),'new_fixed':float(by_seed(m).mean()),'gain':float(diff.mean()),'ci':ci(diff)}
    (HERE/f'{args.mode}-summary.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=1),flush=True)


if __name__=='__main__':
    main()
