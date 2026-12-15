"""Published LLOME genetic warm-start procedure for an abstract-symbol Ehrlich puzzle.

Uses the pinned upstream DiscreteEvolution optimizer under the MIT license.
Accounting follows the paper: the returned archive contains 1,000 proposals per
generation, including duplicates, after mutation/recombination. Cache labels
for the survivor-selection step (the first step begins at one feasible seed).
"""
from pathlib import Path
import random
import sys

import numpy as np
import torch

SCALED = Path(__file__).resolve().parent
if str(SCALED) not in sys.path:
    sys.path.insert(0, str(SCALED))
if str(SCALED.parent) not in sys.path:
    sys.path.insert(0, str(SCALED.parent))

from audit.discrete_evolution import DiscreteEvolution
from vendor.holo_bench.discrete_markov import sample_dmp

RELEASED_TASK_SEED = random.Random(0).randint(0, 2**16)


def warm_start(task, seed, initial_budget=10000):
    """Return raw, repeated particle trials and scores; seed controls initial draw and optimizer."""
    if initial_budget < 1000 or initial_budget % 1000:
        raise ValueError("Full particle generations use multiples of 1000 evaluations.")
    generator = torch.Generator().manual_seed(int(seed))
    start = sample_dmp(task.stationary, task.transition, task.length, generator=generator).float().reshape(-1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        parameter = torch.nn.Parameter(start)
        optimizer = DiscreteEvolution(
            [parameter], vocab=list(range(task.alphabet_size)), mutation_prob=.005,
            recombine_prob=.0882, num_particles=1000, survival_quantile=.1,
        )
        # The first population repeats this single seed; all losses are equal,
        # hence universally zero placeholders leave first-generation evolution identical.
        last_losses = torch.zeros(1000)
        designs, labels = [], []
        for _ in range(initial_budget // 1000):
            optimizer.step(lambda _: last_losses)
            generated = optimizer.state[parameter]["particles"].long().numpy().copy()
            scores = task.score(generated)
            last_losses = torch.from_numpy(-scores)
            designs.append(generated)
            labels.append(scores)
    return np.concatenate(designs), np.concatenate(labels)
