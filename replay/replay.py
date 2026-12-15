"""Compare acquisition policies by revealing measured values of existing catalog rows."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PANEL_SIZE = 2048
INITIAL = 48
ROUNDS = 6
BATCH = 12
SEEDS = tuple(range(20))
METHODS = ("baseline", "fixed", "learned")
DIGESTS = {
    "x": "8957a728704d2e6c5dbba921dd9e16cbd76797489b081c5dc7f39ca23582d95d",
    "y": "a61dd97796a4173d3a2a3d016db44e5d42e1f1d6a39d9f1ad2465d2c6b94fcb7",
}


def read_array(axis):
    path = HERE / "data" / f"tf_bind_8-{axis}-0.npy"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[axis]:
        raise ValueError(f"Unexpected {axis} file identity")
    return np.load(path, allow_pickle=False)


def load_panel():
    """Freeze existing rows without using their scores for selection or features."""
    x = read_array("x")
    y = read_array("y").ravel()
    if x.shape != (65792, 8) or y.size != len(x) or not np.isfinite(y).all():
        raise ValueError("Unexpected benchmark shape or invalid scores")
    unique, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(y[first[inverse]], y):
        raise ValueError("Conflicting duplicate measurements")
    codes = unique @ (4 ** np.arange(8))
    paired_codes = (3 - unique[:, ::-1]) @ (4 ** np.arange(8))
    labels_by_code = y[first[np.argsort(codes)]]
    if not np.array_equal(labels_by_code[codes], labels_by_code[paired_codes]):
        raise ValueError("Expected identical paired-orientation measurements")
    groups = np.flatnonzero(codes <= paired_codes)
    rng = np.random.default_rng(61717)
    panel = rng.choice(groups, PANEL_SIZE, replace=False)
    grouped = unique[panel]
    encoded = np.eye(4)[grouped].reshape(PANEL_SIZE, -1)
    # Compress recorded categorical descriptors. No sequence-valued outputs.
    projection = rng.normal(size=(encoded.shape[1], 12))
    features = encoded @ projection
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    return features, y[first[panel]].astype(float), len(groups)


def acquisition_inputs(features, known, measurements, candidates):
    """Shared score proxy learned anew each round from revealed measurements."""
    train = features[known]
    mean = train.mean(axis=0)
    train = train - mean
    centered = measurements - measurements.mean()
    weight = np.linalg.solve(train.T @ train + 4.0 * np.eye(train.shape[1]), train.T @ centered)
    predictions = (features[candidates] - mean) @ weight + measurements.mean()
    reward = (predictions - predictions.mean()) / max(predictions.std(), 1e-10)
    # All arms start with the same proxy-weighted distribution over archived IDs.
    return reward, features[candidates, :6]


def fit_controls(reward, descriptors, deviate, learn_scale):
    """Antithetic Gaussian ascent on expected proxy score over remaining rows."""
    center = np.zeros(descriptors.shape[1])
    scale = np.full_like(center, 0.45)
    for directions in deviate:
        controls = np.vstack((center + scale * directions, center - scale * directions))
        probabilities = softmax(reward[:, None] + descriptors @ controls.T, axis=0)
        scores = reward @ probabilities
        positive, negative = np.split(scores, 2)
        center_before_update = center
        grad_mean = ((positive - negative)[:, None] * directions).mean(axis=0) / (2 * scale)
        center = np.clip(center + 0.30 * grad_mean, -2.5, 2.5)
        if learn_scale:
            # Subtract a baseline independent of these directions. Centering with
            # the sample batch itself would bias this score-function estimator.
            baseline = reward @ softmax(reward + descriptors @ center_before_update)
            grad_log_scale = (((positive + negative) / 2 - baseline)[:, None]
                              * (directions ** 2 - 1)).mean(axis=0)
            scale = np.clip(scale * np.exp(0.20 * np.clip(grad_log_scale, -2, 2)), 0.15, 1.0)
    return center, scale


def trial(features, labels, seed, method):
    initial_rng = np.random.default_rng([seed, 1])
    known = initial_rng.choice(len(labels), INITIAL, replace=False)
    seen = np.zeros(len(labels), dtype=bool)
    seen[known] = True
    history = []

    def record(step, scale=None):
        assert len(known) == INITIAL + step * BATCH
        assert int(seen.sum()) == len(known)
        history.append({"seed": seed, "method": method, "round": step,
                        "calls": len(known), "best": float(labels[known].max()),
                        "mean_scale": float(scale.mean()) if scale is not None else None,
                        "spread_in_scales": float(np.ptp(scale)) if scale is not None else None})

    record(0)
    for step in range(1, ROUNDS + 1):
        remaining = np.flatnonzero(~seen)
        reward, descriptors = acquisition_inputs(features, known, labels[known], remaining)
        logits = reward
        scale = None
        if method != "baseline":
            directions = np.random.default_rng([seed, step, 2]).normal(size=(8, 8, 6))
            center, scale = fit_controls(reward, descriptors, directions, method == "learned")
            logits = reward + descriptors @ center
        # Common per-row Gumbel draws pair batch-sampling randomness across arms.
        # Top-k implements weighted sampling without replacement from a fixed panel.
        noise = np.random.default_rng([seed, step, 3]).gumbel(size=len(labels))
        take = remaining[np.argpartition(logits + noise[remaining], -BATCH)[-BATCH:]]
        assert not seen[take].any()
        seen[take] = True
        known = np.concatenate((known, take))
        record(step, scale)
    return history


def synthetic_scores(features):
    """Two fixed radial peaks in anonymous feature space. No historical labels enter."""
    z = features[:, :3]
    peaks = np.array([[1.1, -0.8, 1.4], [-1.4, 1.0, -0.6]])
    squared_distances = ((z[:, None, :] - peaks[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-0.5 * squared_distances.min(axis=1))


def evaluate(features, labels, groups, prefix):
    histories = [row for seed in SEEDS for method in METHODS
                 for row in trial(features, labels, seed, method)]
    file = HERE / f"{prefix}trajectory.csv"
    with file.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(histories[0]))
        writer.writeheader()
        writer.writerows(histories)
    endpoints = {m: np.array([r["best"] for r in histories if r["method"] == m
                             and r["round"] == ROUNDS]) for m in METHODS}
    averages = {m: [float(np.mean([r["best"] for r in histories if r["method"] == m
                                   and r["round"] == rd])) for rd in range(ROUNDS + 1)]
                for m in METHODS}
    diffs = {}
    for a, b in (("fixed", "baseline"), ("learned", "baseline"), ("learned", "fixed")):
        delta = endpoints[a] - endpoints[b]
        bootstrap = np.random.default_rng(923).choice(delta, size=(20000, len(delta)), replace=True)
        ci = np.quantile(bootstrap.mean(axis=1), [0.025, 0.975])
        diffs[f"{a}_minus_{b}"] = {"mean": float(delta.mean()), "median": float(np.median(delta)),
                                   "paired_bootstrap_95": ci.tolist(),
                                   "wins_ties_losses": [int(np.sum(delta > 0)), int(np.sum(delta == 0)),
                                                        int(np.sum(delta < 0))]}
    summary = {"input_hashes": DIGESTS, "unique_orientation_groups": groups,
               "panel_size": PANEL_SIZE, "initial": INITIAL, "rounds": ROUNDS, "batch": BATCH,
               "seeds": list(SEEDS), "panel_best_available": float(labels.max()),
               "mean_best_by_round": averages, "paired_final": diffs}
    (HERE / f"{prefix}summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    features, measured, groups = load_panel()
    evaluate(features, measured, groups, "")
    evaluate(features, synthetic_scores(features), groups, "synthetic_control_")


if __name__ == "__main__":
    main()
