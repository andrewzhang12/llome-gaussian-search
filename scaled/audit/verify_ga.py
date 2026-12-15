"""Compare our 30K CPU archive with the authors' pinned wheel and generator update.

Pass the unmodified public pytorch-holo 0.0.1 wheel; the temporary module table
supplies only the BoTorch initializer. All objective/optimizer operations in the
reference pass use the wheel sources. No package installation is needed.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import types
from zipfile import ZipFile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from scaled.warmstart import RELEASED_TASK_SEED,warm_start
from synthetic import EhrlichTask

def load(name,code):
    mod=types.ModuleType(name)
    exec(compile(code,name,'exec'),mod.__dict__)
    return mod

def main(wheel):
    digest=hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert digest=='ffae0614431381ab59efed0af5f60b2d5ad3e6a901f64e4bffdb46a7702da28e'
    with ZipFile(wheel) as z:
        sources={name:z.read(name) for name in [
            "holo/test_functions/elemental/_discrete_markov_process.py",
            "holo/test_functions/elemental/_motif.py",
            "holo/test_functions/closed_form/_ehrlich.py",
            "holo/optim/_discrete_evolution.py"]}
    elem=types.ModuleType("holo.test_functions.elemental")
    for k in list(sources)[:2]:
        elem.__dict__.update(load(k,sources[k]).__dict__)
    sys.modules["holo.test_functions.elemental"]=elem
    stub=types.ModuleType("botorch.test_functions")
    class EmptyBase:
        def __init__(self,**kw): pass
    stub.SyntheticTestFunction=EmptyBase
    sys.modules["botorch.test_functions"]=stub
    keys=list(sources)
    truth=load(keys[2],sources[keys[2]]).Ehrlich
    ga_class=load(keys[3],sources[keys[3]]).DiscreteEvolution
    torch.set_num_threads(1)
    seed=RELEASED_TASK_SEED
    task=EhrlichTask(seed=seed,length=32,alphabet_size=32,motif_count=4,motif_length=4,quantization=4)
    x,y=warm_start(task,seed,30000)
    with contextlib.redirect_stdout(io.StringIO()):
        reference=truth(num_states=32,dim=32,num_motifs=4,motif_length=4,quantization=4,random_seed=seed)
    p=torch.nn.Parameter(reference.initial_solution().float())
    torch.manual_seed(seed)
    opt=ga_class([p],vocab=list(range(32)),num_particles=1000,survival_quantile=.1,
                 recombine_prob=.0882,mutation_prob=.005)
    for gen in range(30):
        # Upstream callback sees all current particles. The data generator then
        # appends the particles AFTER evolution and scores them for its history.
        opt.step(lambda items:-reference.evaluate_true(items[0]))
        particles=opt.state[p]["particles"]
        scores=reference.evaluate_true(particles)
        sl=slice(gen*1000,(gen+1)*1000)
        np.testing.assert_array_equal(x[sl],particles.long().numpy())
        np.testing.assert_array_equal(y[sl],scores.numpy())
    results={"wheel":"pytorch-holo==0.0.1","wheel_sha256":digest,"same_cpu_trajectory":True,
             "matching_raw_particle_rows_and_scores":len(x),"effective_seed":seed,
             "warm_best":float(y[:10000].max()),"terminal_ga_best":float(y.max()),
             "torch":str(torch.__version__)}
    (HERE/'ga_verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('wheel',type=Path)
    main(p.parse_args().wheel)
