"""Synthetic integer-string oracle for reduced LLOME experiments.

The task construction and scoring follow Prescient Design's holo-bench,
commit a58d03ed7edfadb56f88483b3444b8d8fede6a95. The two vendored
elemental routines and their MIT license are under vendor/holo_bench/.
This wrapper removes the BoTorch problem-class dependency. It uses the
authors' PyTorch generator order and zero epistasis setting.
https://github.com/prescient-design/holo-bench/tree/a58d03ed7edfadb56f88483b3444b8d8fede6a95
"""
import numpy as np
import torch

from vendor.holo_bench.discrete_markov import (
    dmp_stationary_dist, sample_dmp, sample_sparse_ergodic_transition_matrix,
)
from vendor.holo_bench.motif import motif_search


class EhrlichTask:
    def __init__(self, seed=0, length=16, alphabet_size=8, motif_count=2,
                 motif_length=3, quantization=3):
        if motif_count < 1 or motif_length < 2 or length < motif_count * motif_length:
            raise ValueError("The sequence must have room for all motifs.")
        if quantization < 1 or motif_length % quantization:
            raise ValueError("Quantization must positively divide motif length.")
        self.length = length
        self.alphabet_size = alphabet_size
        self.quantization = quantization
        generator = torch.Generator().manual_seed(seed)
        self.transition = sample_sparse_ergodic_transition_matrix(
            alphabet_size, int(alphabet_size * 0.4), softmax_temp=0.5,
            generator=generator, repeats_always_possible=True,
        )
        self.stationary = dmp_stationary_dist(self.transition).squeeze(-1)
        motifs = sample_dmp(self.stationary, self.transition, motif_count * motif_length,
                            generator=generator)
        self.motifs = motifs.reshape(motif_count, motif_length)
        self.spacings = []
        slack_per_motif = (length - motif_count * motif_length) // motif_count
        for _ in self.motifs:
            weights = torch.rand(motif_length - 1, generator=generator)
            self.spacings.append(1 + (slack_per_motif * weights.div(weights.sum())).long())

    @torch.no_grad()
    def score(self, sequences):
        """Evaluate completed strings only. An illegal transition gets -inf."""
        x = torch.as_tensor(np.asarray(sequences))
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.length or x.is_floating_point():
            raise ValueError("Expected a batch of complete, fixed-length integer strings.")
        x = x.long()
        if ((x < 0) | (x >= self.alphabet_size)).any():
            raise ValueError("Symbol outside the task alphabet.")
        if len(x) == 0:
            return np.empty(0)
        feasible = (self.transition[x[:, :-1], x[:, 1:]] > 0).all(dim=1)
        values = torch.ones(len(x))
        for motif, spacing in zip(self.motifs, self.spacings):
            values *= motif_search(x, motif, spacing, quantization=self.quantization)
        return values.masked_fill(~feasible, -torch.inf).numpy()

    def initial_pool(self, n, seed):
        """Return n unique unlabeled-prior draws from the feasible Markov chain and their scores.

        Every returned score is charged to the starting budget. Duplicates are
        removed before scoring and no candidate is accepted based on its score.
        """
        if n <= 0:
            raise ValueError("Initial pool size must be positive.")
        generator = torch.Generator().manual_seed(int(seed))
        unique = {}
        for _ in range(100):
            samples = sample_dmp(self.stationary, self.transition, self.length,
                                 num_samples=n-len(unique), generator=generator)
            for seq in samples.tolist():
                unique[tuple(seq)] = None
            if len(unique) == n:
                break
        else:
            raise ValueError("Could not draw enough unique feasible initial strings.")
        x = np.asarray(list(unique), dtype=np.int64)
        return x, self.score(x)
