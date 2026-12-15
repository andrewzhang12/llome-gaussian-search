"""Re-score the sealed batches, check budgets, and calculate paired comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from scaled.warmstart import warm_start,RELEASED_TASK_SEED
from synthetic import EhrlichTask

def summarize(runs, methods, seeds):
    out={}
    for m in methods:
        treated=[runs[s,m] for s in seeds]
        out[m]={col:float(np.mean([r[col] for r in treated])) for col in treated[0]}
    if 'learned' not in methods or 'fixed' not in methods:
        return dict(by_method=out)
    a=[runs[s,"learned"] for s in seeds]
    b=[runs[s,"fixed"] for s in seeds]
    paired={}
    for metric in a[0]:
        deltas=np.asarray([ra[metric]-rb[metric] for ra,rb in zip(a,b)])
        paired[metric]=dict(mean=float(deltas.mean()),deltas=deltas.tolist(),
                            wins=int(sum(deltas>0)),ties=int(sum(deltas==0)),losses=int(sum(deltas<0)))
    return dict(by_method=out,learned_minus_fixed=paired)

def main(root,partial,reference_only=False):
    torch.set_num_threads(1)
    proto=json.loads((root/'protocol.json').read_text())
    for path, digest in proto.get('source_sha256',{}).items():
        assert hashlib.sha256((HERE.parent/path).read_bytes()).hexdigest()==digest, path
    task=EhrlichTask(seed=proto['effective_task_seed'],length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    x0,y0=warm_start(task,proto['shared_ga_seed'],10000)
    warm=float(y0.max())
    history0=set(map(bytes,x0.astype(np.uint8)))
    runs={};total=0
    arm_names=['fixed'] if reference_only else proto['methods']
    results_root=HERE.parent/'reference-on-501' if reference_only else root/'heldout'
    for s in proto['paired_seeds']:
        for m in arm_names:
            fold=results_root/f'{s}-{m}' 
            complete=fold/'complete.json'
            if partial and not complete.exists(): continue
            log=json.loads(complete.read_text())
            assert len(log)==1+proto['outer_rounds']
            assert log[0]['best']==warm and log[0]['calls']==len(y0)
            assert log[0]['unique']==len(history0)
            best=warm
            history=history0.copy()
            batch_scores=[];bests=[];feasible=[]
            for step in range(1,1+proto['outer_rounds']):
                row=log[step]
                archive=np.load(fold/f'round-{step}.npz')
                x,y=archive['x'],archive['y']
                assert x.shape==(proto['labels_per_round'],32)
                np.testing.assert_array_equal(y,task.score(x))
                assert row['calls']==10000+step*len(y)
                assert row['proposed']==proto['parents']*proto['children']*proto['refinement_stages']
                keys=set(map(bytes,x.astype(np.uint8)))
                assert len(keys-history)==row['new_unique']
                history.update(keys)
                best=max(best,float(y.max()))
                assert best==row['best']
                is_feasible=np.isfinite(y)
                assert np.isclose(is_feasible.mean(),row['batch_feasible'])
                assert np.isclose(np.where(is_feasible,y,0.).mean(),row['batch_mean_zero_invalid'])
                if m!="baseline":
                    assert row['policy']['calls']>0
                    assert row['policy']['condition_number']>=1.
                    if m=='fixed': assert np.isclose(row['policy']['condition_number'],1.)
                feasible.extend(is_feasible.tolist())
                batch_scores.extend(np.where(is_feasible,y,0.).tolist())
                bests.append(best)
                total+=len(y)
            runs[s,m]=dict(endpoint=best,averaged_round_best=np.mean(bests),
                           auc=float(np.trapezoid([warm,*bests],dx=2000)/20000),feasible=np.mean(feasible),
                           average_batch_zero_invalid=np.mean(batch_scores),unique_total=len(history))
    out=dict(complete_runs=len(runs),new_paid_records_rescored=total,
             warm_raw=len(y0),warm_unique=len(history0),warm_best=warm)
    if len(runs)==len(arm_names)*len(proto['paired_seeds']):
        out.update(summarize(runs,arm_names,proto['paired_seeds']))
        (HERE/('reference501_verification.json' if reference_only else 'heldout_verification.json' if root==HERE.parent else root.name+'_verification.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--reference-only',action='store_true')
    args=p.parse_args()
    main(args.root.resolve(),args.partial,args.reference_only)
