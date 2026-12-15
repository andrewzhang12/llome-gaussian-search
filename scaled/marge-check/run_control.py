"""One paired SFT -> MargE outer-loss ablation using the scaled baseline inner loop."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run as study
from editor import Editor, training_pairs

def logp_sum(net,parent,child):
    prompt=torch.cat((parent,torch.full_like(parent[:,:1],32),child[:,:-1]),1)
    logits,_=net(prompt)
    logits=logits[:,32:]+2*F.one_hot(parent,32)
    return logits.log_softmax(-1).gather(-1,child[...,None]).sum(dim=(1,2))

def marge_loss(logp, ref, rewards, n_tokens):
    # Stabilized equivalent of normalized exp(log p - log ref); keep gradient through w.
    w=(logp-ref).softmax(dim=0)
    per_token=logp/n_tokens
    return (w*(per_token-rewards) - 10*per_token).mean(), w

def fit_marge(editor,x,y):
    pairs=training_pairs(x,y,editor.rng)
    # The released trainer resets its reference to the current checkpoint each outer round.
    ref=deepcopy(editor.net).requires_grad_(False).eval()
    editor.net.train()
    losses=[]; ess=[]
    for _ in range(study.STEPS):
        src,tgt=pairs[editor.rng.integers(len(pairs),size=32)].T
        parent=torch.as_tensor(x[src],dtype=torch.long)
        child=torch.as_tensor(x[tgt],dtype=torch.long)
        # Our scores are higher-is-better. The upstream file stores their negatives as losses.
        sx=np.where(np.isfinite(y[src]),y[src],0)
        sy=np.where(np.isfinite(y[tgt]),y[tgt],0)
        reward=torch.as_tensor(np.maximum(sy-sx,0),dtype=torch.float32)
        policy=logp_sum(editor.net,parent,child)
        with torch.no_grad():
            old=logp_sum(ref,parent,child)
        loss,w=marge_loss(policy,old,reward,child.shape[1])
        assert bool(torch.isfinite(loss))
        editor.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.net.parameters(),1.)
        editor.opt.step()
        ess.append(float(1./w.detach().square().sum()))
        losses.append(float(loss.detach()))
    return dict(pairs=len(pairs),steps=study.STEPS,mean_loss=float(np.mean(losses)),
                mean_effective_importance_batch=float(np.mean(ess)))

def main(method):
    torch.set_num_threads(2)
    seed=401
    task=study.EhrlichTask(seed=study.RELEASED_TASK_SEED,length=32,alphabet_size=32,
                           motif_count=4,motif_length=4,quantization=4)
    x,y=study.warm_start(task,study.RELEASED_TASK_SEED)
    train_x,train_y=x,y
    model=Editor(seed)
    # Match the three-arm seed-401 baseline thread count for exact SFT warm-up.
    thread_count=3
    torch.set_num_threads(thread_count)
    results=[dict(round=0,calls=len(y),best=float(y.max()))]
    out=HERE/("matched" if method=="baseline" else method)
    out.mkdir(exist_ok=True)
    for i in range(1,study.ROUNDS+1):
        start=time.monotonic()
        fit=model.fit(train_x,train_y,steps=study.STEPS) if i==1 else fit_marge(model,train_x,train_y)
        new,diag=study.do_round(model,method,x,y,i,seed)
        scores=task.score(new)
        x=np.vstack((x,new));y=np.r_[y,scores]
        train_x,train_y=new,scores
        row=dict(round=i,calls=len(y),best=float(y.max()),batch_best=float(scores.max()),
                 batch_feasibility=float(np.isfinite(scores).mean()),fit=fit,
                 mean_score_zero_invalid=float(np.where(np.isfinite(scores),scores,0.).mean()),
                 elapsed_seconds=time.monotonic()-start)
        results.append(row)
        np.savez_compressed(out/f"round-{i}.npz",x=new.astype(np.uint8),y=scores)
        (out/'progress.json').write_text(json.dumps(results,indent=2))
        print(i,row['best'],row['elapsed_seconds'],flush=True)
    (out/'complete.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=["baseline","fixed","learned"],default="baseline")
    main(parser.parse_args().method)
