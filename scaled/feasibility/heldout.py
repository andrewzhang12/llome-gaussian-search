"""Fresh two-arm paired check of the feasibility-aware acquisition design."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import torch
from run import run
from synthetic import EhrlichTask
from warmstart import RELEASED_TASK_SEED,warm_start
from feasibility.driver import fit_proxy,policy


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--threads',type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    task=EhrlichTask(seed=RELEASED_TASK_SEED,length=32,alphabet_size=32,motif_count=4,
                     motif_length=4,quantization=4)
    initial=warm_start(task,RELEASED_TASK_SEED)
    for seed in args.seeds:
        for method in ('fixed','learned'):
            run(seed,method,task,initial,HERE/'heldout',proxy_fit=fit_proxy,rank=policy)


if __name__=='__main__':
    main()
