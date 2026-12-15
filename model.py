"""Small supervised LLOME-style editor for fixed-length synthetic symbol puzzles.

Chen et al. (2025), Algorithm 1 and Appendix A.6: train on a seed paired with
a nearby better sequence; sample revisions and continue from a likely child.
This model uses an aligned parent input, a causal Transformer decoder,
and integer puzzle tokens. It is trained from scratch, without a language
checkpoint. It does not use the evaluator during training or generation.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Decoder(nn.Module):
    def __init__(self, alphabet_size, length, width):
        super().__init__()
        self.start = alphabet_size
        self.embedding = nn.Embedding(alphabet_size + 1, width)
        self.parent_embedding = nn.Embedding(alphabet_size, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, 4, dim_feedforward=width * 4, dropout=0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, alphabet_size))
        self.register_buffer("positions", torch.arange(length))
        self.register_buffer("mask", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, parents, previous):
        n = previous.shape[1]
        parent_tokens = self.parent_embedding(parents)
        x = self.embedding(previous) + self.position(self.positions[:n])
        x = x + parent_tokens[:, :n] + parent_tokens.mean(dim=1, keepdim=True)
        for block in self.blocks:
            x = block(x, src_mask=self.mask[:n, :n])
        # A fixed copy preference makes local edits available even before many
        # improving pairs have accumulated. The same prior applies to all arms.
        copy = F.one_hot(parents[:, :n], self.start).to(x.dtype)
        return self.out(x) + 1.5 * copy


class Editor:
    """CPU model. Same constructor seed produces the same model and fit RNG."""

    def __init__(self, alphabet_size, length, seed, width=96):
        self.alphabet_size = alphabet_size
        self.length = length
        self.rng = np.random.default_rng(seed)
        # Small batches are substantially faster on a single CPU worker.
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = _Decoder(alphabet_size, length, width)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.001)
        self.fit_kind = "untrained"
        self.parameter_count = sum(p.numel() for p in self.net.parameters())

    def _strings(self, strings):
        strings = np.asarray(strings)
        if strings.ndim != 2 or strings.shape[1] != self.length or len(strings) == 0:
            raise ValueError("Provide a nonempty matrix of fixed-length puzzle strings.")
        if not np.issubdtype(strings.dtype, np.integer):
            raise ValueError("Tokens must be integers.")
        if (strings < 0).any() or (strings >= self.alphabet_size).any():
            raise ValueError("Token outside puzzle alphabet.")
        return strings.astype(np.int64, copy=False)

    def fit(self, strings, scores, steps=80):
        """Continue training using only supplied observations.

        For each source use up to four nearest strictly better scored outputs.
        This is a nearest-neighbor approximation to PropEn's distance cutoff.
        If no improvement exists, use identity examples for this fit only.
        Returns the number of distinct pairs, strategy, and last batch loss.
        """
        strings = self._strings(strings)
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (len(strings),) or np.isnan(scores).any():
            raise ValueError("Supply one observed score per puzzle string.")
        pairs = []
        for i, score in enumerate(scores):
            better = np.flatnonzero(scores > score)
            if len(better):
                distance = np.count_nonzero(strings[better] != strings[i], axis=1)
                nearest = better[np.argsort(distance, kind="stable")[:4]]
                pairs.extend((i, j) for j in nearest)

        self.fit_kind = "improving-pairs" if pairs else "identity-only"
        if not pairs:
            pairs = [(i, i) for i in range(len(strings))]
        pairs = np.asarray(pairs)
        x = torch.tensor(strings)
        self.net.train()
        loss_value = None
        for _ in range(steps):
            source, target = pairs[self.rng.integers(len(pairs), size=24)].T
            y = x[target]
            previous = F.pad(y[:, :-1], (1, 0), value=self.alphabet_size)
            logits = self.net(x[source], previous)
            loss = F.cross_entropy(logits.reshape(-1, self.alphabet_size), y.reshape(-1))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()
            loss_value = loss.item()
        return {"pairs": len(pairs), "fit_kind": self.fit_kind, "loss": loss_value}

    @torch.no_grad()
    def generate(self, parents, biases=None, seed=0, temperature=0.9):
        """Sample one complete revision per parent, returning mean base log p.

        Bias vector(s) shift the sampling logits. Ranking uses the unmodified
        model's log probabilities under teacher conditioning on sampled tokens.
        """
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")
        parents = torch.tensor(self._strings(parents))
        n = len(parents)
        bias = torch.zeros(self.alphabet_size) if biases is None else torch.as_tensor(
            np.array(biases, copy=True), dtype=torch.float32
        )
        bias = torch.broadcast_to(bias, (n, self.alphabet_size))
        generator = torch.Generator().manual_seed(int(seed))
        self.net.eval()
        previous = torch.full((n, self.length + 1), self.alphabet_size)
        total = torch.zeros(n)
        for pos in range(self.length):
            base = self.net(parents, previous[:, :pos + 1])[:, -1, :]
            prob = torch.softmax((base + bias) / temperature, dim=-1)
            # Use one uniform variate per draw, enabling paired-noise comparisons.
            u = torch.rand((n, 1), generator=generator)
            token = (prob.cumsum(dim=1) <= u).sum(dim=1).clamp_max(self.alphabet_size - 1)
            previous[:, pos + 1] = token
            total += base.log_softmax(dim=-1).gather(1, token[:, None]).squeeze(1)
        return previous[:, 1:].numpy().copy(), (total / self.length).numpy()

    def refine(self, parents, seed=0, branches=4, depth=2):
        """Collect all children and continue each chain from its most likely one."""
        if branches < 1 or depth < 1:
            raise ValueError("Refinement needs at least one branch and one level.")
        parents = self._strings(parents)
        rng = np.random.default_rng(seed)
        candidates, ranks = [], []
        for _ in range(depth):
            origins = np.repeat(parents, branches, axis=0)
            children, scores = self.generate(origins, seed=rng.integers(2**31))
            candidates.append(children)
            ranks.append(scores)
            best = scores.reshape(-1, branches).argmax(axis=1)
            parents = children[np.arange(len(parents)) * branches + best]
        return np.concatenate(candidates), np.concatenate(ranks)
