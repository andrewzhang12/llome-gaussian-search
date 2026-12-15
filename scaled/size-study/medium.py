"""Widen the frozen small editor while using its original training/generation code."""
import numpy as np
import torch
from torch import nn
from editor import Editor, Layer, SmallLM


class MediumLM(SmallLM):
    def __init__(self):
        nn.Module.__init__(self)
        width, heads, hidden, alphabet = 192, 8, 512, 32
        self.emb = nn.Embedding(alphabet + 1, width)
        self.layers = nn.ModuleList(Layer(width, heads=heads, hidden=hidden) for _ in range(2))
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, alphabet, bias=False)
        head_width = width // heads
        phase = torch.arange(100)[:, None] * 10000 ** (-torch.arange(0, head_width, 2)/head_width)[None, :]
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())


class MediumEditor(Editor):
    def __init__(self, seed, device="cpu"):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.net = MediumLM().to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=8e-4)
        self.rng = np.random.default_rng(seed)
        self.alphabet_size = 32
