"""Change only transformer width, head count and FFN width."""
import argparse
import sys
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run as engine
from editor import Editor
from medium import MediumEditor
from feasibility.driver import fit_proxy, policy
from synthetic import EhrlichTask
from warmstart import RELEASED_TASK_SEED, warm_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503])
    parser.add_argument("--size", choices=["small", "medium"], required=True)
    parser.add_argument("--methods", nargs="+", choices=["baseline", "fixed", "learned"],
                        default=["baseline", "fixed", "learned"])
    parser.add_argument("--out", type=Path, help="Trajectory directory (default: this study / selected size)")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=["cpu","mps"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    # Process-local class substitution preserves the hashed, published experiment source.
    engine.Editor = partial(MediumEditor if args.size == "medium" else Editor, device=args.device)
    task = EhrlichTask(seed=RELEASED_TASK_SEED, length=32, alphabet_size=32,
                       motif_count=4, motif_length=4, quantization=4)
    initial = warm_start(task, RELEASED_TASK_SEED)
    out = args.out if args.out else HERE / args.size
    for seed in args.seeds:
        for method in args.methods:
            engine.run(seed, method, task, initial, out, proxy_fit=fit_proxy, rank=policy)


if __name__ == "__main__":
    main()
