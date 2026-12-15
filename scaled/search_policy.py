"""Zeroth-order search over the controls for resampling a finite candidate pool."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class SearchConfig:
    scale: float = .65
    step: float = .65
    pairs: int = 8
    iterations: int = 8
    radius: float = 3.0
    mode: str = "fixed"


def descriptor_matrix(data):
    x = np.asarray(data, dtype=float)
    sd = x.std(axis=0)
    return np.clip((x - x.mean(axis=0)) / np.maximum(sd, 1e-6), -4., 4.)


def solve(config, descriptors, predicted, base_logits, rng):
    x = descriptor_matrix(descriptors)
    reward = np.asarray(predicted, dtype=float)
    base = np.asarray(base_logits, dtype=float)
    if reward.shape != base.shape or x.shape[0] != reward.size or not np.all(np.isfinite(reward)):
        raise ValueError("Supply one finite proxy reward per candidate.")
    reward = (reward - reward.mean()) / max(reward.std(), 1e-8)
    d = x.shape[1]
    identity = np.eye(d)
    mean = np.zeros(d)
    path = np.zeros(d)
    covariance = identity.copy()
    ratios = []
    for _ in range(config.iterations):
        eigen, vectors = np.linalg.eigh(covariance)
        root = (vectors * np.sqrt(eigen)) @ vectors.T
        z = rng.normal(size=(config.pairs, d))
        steps = z @ root.T
        perturb = config.scale * steps
        point = np.concatenate([mean + perturb, mean - perturb])
        prob = softmax(base[:,None] + x @ point.T, axis=0)
        values = reward @ prob
        a, b = np.split(values, 2)
        # Natural-gradient direction in the current covariance metric, divided
        # by the scalar variance so the fixed arm has the ordinary gradient.
        direction = ((a-b) @ steps) / (2 * config.pairs * config.scale)
        mean += config.step * direction
        norm = np.linalg.norm(mean)
        if norm > config.radius:
            mean *= config.radius / norm
        if config.mode != "fixed":
            # Learn the orientation of successful steps, regularized by identity.
            unit = direction / max(np.linalg.norm(direction), 1e-9)
            path = .55 * path + .45 * unit
            u = path / max(np.linalg.norm(path), 1e-9)
            if config.mode == "path":
                target = .50 * identity + .50 * d * np.outer(u, u)
            elif config.mode == "diagonal":
                target = .50 * identity + .50 * d * np.diag(u*u)
            else:
                raise ValueError(config.mode)
            covariance = .50 * covariance + .50 * target
            # Fix trace so exploratory power is shared across coordinates.
            covariance *= d/np.trace(covariance)
        ratios.append(float(np.linalg.cond(covariance)))
    logits = base + x @ mean
    return logits, dict(proxy_expectation=float(reward @ softmax(logits)),
                        condition_number=ratios[-1], mean_norm=float(np.linalg.norm(mean)),
                        covariance_trace=float(np.trace(covariance)), calls=2*config.pairs*config.iterations)


def fit_controls(method, descriptors, predicted, base_logits, rng):
    if method == "baseline":
        return np.asarray(base_logits, dtype=float)
    from search_choice import CHOICES
    return solve(SearchConfig(**CHOICES[method]), descriptors, predicted, base_logits, rng)[0]
