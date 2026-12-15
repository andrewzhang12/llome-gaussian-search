"""Final predeclared development screen of a deployed Gaussian-mixture CEM policy."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from search_dev import sample_pool
from search_policy import descriptor_matrix
from feasibility.proxy import FeasibleProxy, inputs

P=json.loads((HERE/'protocol.json').read_text())


def fit(x,pred,base,seed,sigma,learned):
    opt=P['optimizer']
    x=descriptor_matrix(x)
    pred=(pred-pred.mean())/max(pred.std(),1e-8)
    rng=np.random.default_rng(seed)
    d=x.shape[1]
    mean=np.zeros(d)
    isotropic=np.eye(d)*sigma**2
    cov=isotropic.copy()

    def draw(pairs):
        e,v=np.linalg.eigh(cov)
        step=rng.normal(size=(pairs,d))@((v*np.sqrt(e))@v.T)
        return mean+np.concatenate((step,-step))
    def probs(points):
        return softmax(base[:,None]+x@points.T,axis=0)

    k=opt['elite_count']
    weight=np.log(k+.5)-np.log(np.arange(1,k+1))
    weight/=weight.sum()
    for _ in range(opt['iterations']):
        points=draw(opt['antithetic_pairs_per_iteration'])
        value=pred@probs(points)
        if np.ptp(value)<1e-12:
            continue
        elite=points[np.argsort(-value,kind='stable')[:k]]
        center=weight@elite
        mean+=(center-mean)*opt['center_rate']
        mean*=min(1,opt['center_radius']/max(np.linalg.norm(mean),1e-12))
        if learned:
            dev=elite-center
            empirical=(dev.T*weight)@dev
            lam=opt['isotropic_shrinkage']
            target=(1-lam)*empirical+lam*isotropic
            cov+=(target-cov)*opt['covariance_rate']
    mass=probs(draw(opt['deployment_antithetic_pairs'])).mean(axis=1)
    return np.log(mass),dict(cond=np.linalg.cond(cov),trace=np.trace(cov),proxy=mass@pred)


def collect(instance,seed,sigmas):
    out=[]
    for j,(token,_,base,y,x,labels,pool) in enumerate(sample_pool(seed,instance,True)):
        desc,pred=inputs(FeasibleProxy(x,labels,unknown_prior=.60),pool,token)
        key=seed*1000+j
        noise=np.random.default_rng(key).gumbel(size=(16,len(y)))
        for sigma in sigmas:
            for method in ('fixed','learned'):
                lp,diag=fit(desc,pred,base,key,sigma,method=='learned')
                ids=np.argpartition(lp+noise,-32,axis=1)[:,-32:]
                sorted_scores=np.sort(np.where(np.isfinite(y[ids]),y[ids],0.),axis=1)
                out.append(dict(instance=instance,seed=seed,pool=j,sigma=sigma,method=method,
                                best=sorted_scores[:,-1].mean(),top4=sorted_scores[:,-4:].mean(),
                                feasible=np.isfinite(y[ids]).mean(),**diag))
    return out


def main(mode):
    if mode=='confirm':
        previous=json.loads((HERE/'dev-summary.json').read_text())
        if not previous['passed']:
            raise ValueError('The predeclared development gate did not pass')
        seeds=P['confirm_seeds']; instances=[P['confirm_instance']];sigmas=[previous['selected_sigma']]
    else:
        seeds=P['dev_seeds'];instances=P['dev_instances'];sigmas=P['fixed_sigma_grid']
    rows=[]
    for instance in instances:
        for seed in seeds:
            rows+=collect(instance,seed,sigmas)
            print(instance,seed,flush=True)
    with (HERE/(mode+'-pools.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    def avg(sample,key='best'):
        return float(np.mean([r[key] for r in sample]))
    sigma=max(sigmas,key=lambda s:avg([r for r in rows if r['sigma']==s and r['method']=='fixed']))
    selected=[r for r in rows if r['sigma']==sigma]
    cells=[]
    for i in instances:
        for seed in seeds:
            pair={arm:avg([r for r in selected if (r['instance'],r['seed'],r['method'])==(i,seed,arm)]) for arm in ('fixed','learned')}
            cells.append(dict(instance=i,seed=seed,**pair,difference=pair['learned']-pair['fixed']))
    diff=np.array([c['difference'] for c in cells])
    means={arm:np.mean([c[arm] for c in cells]) for arm in ('fixed','learned')}
    rel=(means['learned']/means['fixed'])-1.
    win_counts=[sum(c['difference']>0 and c['instance']==i for c in cells) for i in instances]
    summary={'selected_sigma':sigma,'grid':[{'sigma':s,'fixed':avg([r for r in rows if (r['sigma'],r['method'])==(s,'fixed')]),'learned':avg([r for r in rows if (r['sigma'],r['method'])==(s,'learned')])} for s in sigmas], 'means':means,'relative_change':rel,'win_counts':win_counts,'cells':cells,
             'absolute_change':float(diff.mean()),'conditional_95':np.quantile(np.random.default_rng(103).choice(diff,(20000,len(diff))).mean(axis=1),[.025,.975]).tolist()}
    if mode=='dev':
        summary['passed']=bool(rel>=.01 and all(w>=3 for w in win_counts))
    for k in ('top4','proxy','feasible','cond','trace'):
        summary[k]={arm:avg([r for r in selected if r['method']==arm],k) for arm in ('fixed','learned')}
    (HERE/(mode+'-summary.json')).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['dev','confirm'])
    main(parser.parse_args().mode)
