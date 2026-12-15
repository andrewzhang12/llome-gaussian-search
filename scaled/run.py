"""Scale-matched, small-model f2 experiment. All generated strings are abstract puzzle tokens."""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from synthetic import EhrlichTask
from editor import Editor
from warmstart import warm_start, RELEASED_TASK_SEED
from search_policy import solve, SearchConfig
from search_choice import CHOICES

SEEDS=list(range(401,407))
ROUNDS=10
PAID=2000
PARENTS=80
CHILDREN=10
STAGES=10
STEPS=96
TEMPS=np.linspace(.65,1.6,CHILDREN)
PROJECT=np.random.default_rng(3301).normal(size=(32,8))/np.sqrt(32)


def describe(x):
    frequencies=np.zeros((len(x),32),dtype=np.float32)
    np.add.at(frequencies,(np.arange(len(x))[:,None],x),1/32)
    return frequencies @ PROJECT


def proxy_features(x):
    x=x.astype(np.int32)
    cols=[x]
    for lag in (1,2,3):
        cols.append(32+(lag-1)*1024+x[:,:-lag]*32+x[:,lag:])
    ids=np.column_stack(cols)
    return sparse.csr_matrix((np.ones(ids.size,dtype='float64')/np.sqrt(32),ids.flatten(),
                              np.arange(0,ids.size+1,ids.shape[1])),shape=(len(x),3104))


def fit_proxy(x,y):
    idx=np.unique(x,axis=0,return_index=True)[1]
    labels=np.where(np.isfinite(y[idx]),y[idx],-.05)
    return Ridge(alpha=.3,solver='lsqr').fit(proxy_features(x[idx]),labels)


def policy(method,x,ll,proxy,rng):
    base=(ll-ll.mean())/max(ll.std(),1.e-6)
    if method=='baseline':
        return base,{}
    return solve(SearchConfig(**CHOICES[method]),describe(x),proxy.predict(proxy_features(x)),base,rng)


def do_round(model,method,known_x,known_y,round_id,seed,proxy_fit=fit_proxy,rank=policy):
    gen_rng=np.random.default_rng(seed*1000+round_id)
    choose_rng=np.random.default_rng(seed*1000+round_id+40000)
    policy_rng=np.random.default_rng(seed*1000+round_id+50000)
    proxy=None if method=='baseline' else proxy_fit(known_x,known_y)
    idx=np.unique(known_x,axis=0,return_index=True)[1]
    top=idx[np.argsort(-known_y[idx],kind='stable')[:200]]
    parents=known_x[gen_rng.choice(top,size=PARENTS,replace=len(top)<PARENTS)]
    pools=[]; likelihood=[]; diagnostics=[]
    for stage in range(STAGES):
        inp=np.repeat(parents,CHILDREN,axis=0)
        temp=np.tile(TEMPS,len(parents))
        generated=[]; scores=[]
        for start in range(0,len(inp),256):
            block=slice(start,start+256)
            new,ll=model.propose(inp[block],int(gen_rng.integers(2**31)),temp[block])
            generated.append(new);scores.append(ll)
        x=np.concatenate(generated); ll=np.concatenate(scores)
        logits,diag=rank(method,x,ll,proxy,policy_rng)
        # Highest-ranked child of each seed continues its chain, as in iterative refinement.
        parents=x.reshape(PARENTS,CHILDREN,32)[np.arange(PARENTS),logits.reshape(PARENTS,CHILDREN).argmax(1)]
        pools.append(x);likelihood.append(ll); diagnostics.append(diag)
    pool=np.concatenate(pools)
    ll=np.concatenate(likelihood)
    known=set(r.tobytes() for r in known_x.astype(np.uint8))
    candidates=[]
    for i in np.argsort(-ll,kind='stable'):
        key=pool[i].astype(np.uint8).tobytes()
        if key not in known:
            candidates.append(i);known.add(key)
    novel=len(candidates)
    # Budget-limited replay: charge repeated proposals only if pool exhaustion makes them necessary.
    if novel<PAID:
        keep=np.ones(len(pool),dtype=bool);keep[candidates]=False
        candidates.extend(np.flatnonzero(keep).tolist())
    x=pool[candidates]
    logits,diag=rank(method,x,ll[candidates],proxy,policy_rng)
    pick=np.argpartition(logits+choose_rng.gumbel(size=len(x)),-PAID)[-PAID:]
    return x[pick],dict(proposed=len(pool),novel_available=novel,policy=diag)


def run(seed,method,task,initial,out,proxy_fit=fit_proxy,rank=policy):
    x,y=initial
    m=Editor(seed)
    results=[dict(round=0,calls=len(y),best=float(y.max()),unique=len(np.unique(x,axis=0)))]
    folder=out/f"{seed}-{method}"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'complete.json').exists():
        return
    history=set(r.tobytes() for r in x.astype(np.uint8))
    for i in range(1,ROUNDS+1):
        start=time.monotonic()
        # The release formats the previous round's labeled data for each training epoch.
        fit=m.fit(x if i==1 else new,y if i==1 else score,steps=STEPS)
        new,diag=do_round(m,method,x,y,i,seed,proxy_fit,rank)
        score=task.score(new)
        old=len(history);history.update(r.tobytes() for r in new.astype(np.uint8))
        x=np.vstack([x,new]); y=np.r_[y,score]
        elapsed=time.monotonic()-start
        row=dict(round=i,calls=len(y),best=float(y.max()),new_best=float(np.max(np.where(np.isfinite(score),score,-1))),
                 batch_feasible=float(np.isfinite(score).mean()),batch_mean_zero_invalid=float(np.where(np.isfinite(score),score,0).mean()),
                 new_unique=len(history)-old,elapsed=elapsed,fit=fit,**diag)
        results.append(row)
        np.savez_compressed(folder/f"round-{i}.npz",x=new.astype(np.uint8),y=score)
        (folder/'progress.json').write_text(json.dumps(results,indent=1))
        print(seed,method,i,"best",row["best"],"novel",row["new_unique"],"feasible",round(row["batch_feasible"],3),"s",round(elapsed,2),flush=True)
    (folder/'complete.json').write_text(json.dumps(results,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--methods',nargs='+',default=['baseline','fixed','learned'])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out',type=Path,default=HERE/'heldout')
    a=p.parse_args();torch.set_num_threads(a.threads);a.out.mkdir(exist_ok=True,parents=True)
    task=EhrlichTask(seed=RELEASED_TASK_SEED,length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    x,y=warm_start(task,RELEASED_TASK_SEED)
    for seed in a.seeds:
        for method in a.methods:
            run(seed,method,task,(x,y),a.out)
