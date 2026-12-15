"""Validate optional released loss source, the common SFT round and all scored batches."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

import run_control as control

def check_loss(source):
    # Execute only the upstream marge_loss definition, avoiding its GPU/HF trainer dependencies.
    module=ast.parse(source.read_text())
    method=next(n for n in ast.walk(module) if isinstance(n,ast.FunctionDef) and n.name=="marge_loss")
    method.returns=None
    for arg in method.args.args:
        arg.annotation=None
    env={"torch":torch}
    exec(compile(ast.Module([method],type_ignores=[]),str(source),"exec"),env)
    args=SimpleNamespace(self_normalize_weights=True,reinforce_style=False)
    proxy=SimpleNamespace(args=args,alpha=1.,beta=10.)
    scores=torch.tensor([-.5,.2,-2.,-1.],dtype=torch.float64,requires_grad=True)
    ref=torch.tensor([-.4,-.2,-1.4,-2.],dtype=torch.float64)
    rewards=torch.tensor([0.,.3,.25,.4],dtype=torch.float64)
    exact=env['marge_loss'](proxy,scores,torch.exp(scores-ref),rewards,torch.full((4,),32.))[0].mean()
    local=control.marge_loss(scores,ref,rewards,32)[0]
    torch.testing.assert_close(local,exact)
    c1=torch.autograd.grad(local,scores)[0]
    c2=torch.autograd.grad(exact,scores)[0]
    torch.testing.assert_close(c1,c2)
    return {"loss_abs_error":abs(float((local-exact).detach())),"max_gradient_error":float((c1-c2).abs().max())}

def check_runs(method):
    torch.set_num_threads(1)
    study=control.study
    root=control.HERE/('matched' if method=='baseline' else method)
    base=control.HERE.parent/'heldout'/f'401-{method}'
    common=np.load(base/'round-1.npz')
    test=np.load(root/'round-1.npz')
    for k in ['x','y']:
        np.testing.assert_array_equal(test[k],common[k])
    logs=json.loads((root/'complete.json').read_text())
    task=study.EhrlichTask(seed=50494,length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    _,initial=study.warm_start(task,study.RELEASED_TASK_SEED)
    best=float(initial.max())
    for i in range(1,11):
        q=np.load(root/f'round-{i}.npz')
        y=task.score(q['x'])
        assert len(y)==2000
        np.testing.assert_array_equal(y,q['y'])
        best=max(best,float(y.max()))
        assert best==logs[i]['best'] and logs[i]['calls']==10000+2000*i
    baseline=json.loads((base/'complete.json').read_text())
    return dict(warmup_rows_identical=True,new_labels_rescored=20000,total_queries=30000,
                mean_feasible_marge=float(np.mean([r['batch_feasibility'] for r in logs[1:]])),
                mean_feasible_sft=float(np.mean([r['batch_feasible'] for r in baseline[1:]])),
                marge_best=[r['best'] for r in logs],sft_best=[r['best'] for r in baseline])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--upstream-trainer',type=Path)
    cli.add_argument('--method',default='baseline',choices=['baseline','fixed','learned'])
    cli.add_argument('--loss-only',action='store_true')
    a=cli.parse_args()
    result=check_loss(a.upstream_trainer) if a.upstream_trainer else {}
    if not a.loss_only:
        result.update(check_runs(a.method))
        (control.HERE/('verification.json' if a.method=='baseline' else a.method+'-verification.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(result)
