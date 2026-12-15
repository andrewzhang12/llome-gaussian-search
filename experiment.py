"""Paired inner-loop policies on fixed-length abstract symbol puzzles."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from model import Editor
from synthetic import EhrlichTask

METHODS = ("baseline", "fixed", "learned")


def features(strings, alphabet):
    """Frequency features independent of the oracle rules."""
    parts = [np.eye(alphabet)[strings].mean(axis=1)]
    for lag in (1, 2, 3):
        pairs = strings[:, :-lag] * alphabet + strings[:, lag:]
        counts = np.zeros((len(strings), alphabet ** 2))
        np.add.at(counts, (np.arange(len(strings))[:, None], pairs), 1)
        parts.append(counts / np.sqrt(pairs.shape[1]))
    return np.column_stack(parts)


def select(pool, logp, known, size, rng):
    novel = []
    seen = set(map(tuple, known))
    for i in np.argsort(-logp, kind="stable"):
        key = tuple(pool[i])
        if key not in seen:
            seen.add(key)
            novel.append(i)
    if len(novel) < size:
        raise RuntimeError(f"Only {len(novel)} unique new candidates, need {size}")
    top = size // 2
    pick = novel[:top] + rng.choice(novel[top:], size-top, replace=False).tolist()
    return pool[pick]


def search(editor, parents, proxy, center_reward, method, rng):
    alphabet = editor.alphabet_size
    mean = np.zeros(alphabet)
    scales = np.full(alphabet, .65)
    directions_per_step = 5
    children = 2
    shape = (directions_per_step, len(parents), children)
    pool, ranks, trace = [], [], []
    for step in range(4):
        directions = rng.normal(size=(directions_per_step, alphabet))
        sample_seed = int(rng.integers(2**30))
        perturb = method != "baseline" and step < 3
        origins = np.tile(np.repeat(parents, children, axis=0), (directions_per_step, 1))
        predictions, strings, logps = [], [], []
        for sign in (1, -1):
            offsets = mean + (sign * scales * directions if perturb else np.zeros_like(directions))
            biases = np.repeat(offsets, len(parents) * children, axis=0)
            # Common randomness across antipodal probes; independent draws at the mean.
            seed = sample_seed if perturb else sample_seed + int(sign == -1)
            x, lp = editor.generate(origins, biases=biases, seed=seed)
            if perturb:
                pred = proxy.predict(features(x, alphabet))
                predictions.append(pred.reshape(directions_per_step, -1).mean(axis=1))
            strings.append(x.reshape(*shape, -1))
            logps.append(lp.reshape(shape))
            pool.append(x)
            ranks.append(lp)
        if perturb:
            delta = (predictions[0] - predictions[1]) / 2
            grad = np.mean(delta[:, None] * directions / scales, axis=0)
            mean = np.clip(mean + 2 * grad, -2, 2)
            if method == "learned":
                reward = (predictions[0] + predictions[1])/2 - center_reward
                grad_log_scale = np.mean(reward[:, None] * (directions**2 - 1), axis=0)
                scales = np.exp(np.clip(np.log(scales) + grad_log_scale, np.log(.25), np.log(1.5)))
        xs = np.concatenate(strings).transpose(1, 0, 2, 3).reshape(len(parents), -1, parents.shape[1])
        lp = np.concatenate(logps).transpose(1, 0, 2).reshape(len(parents), -1)
        parents = xs[np.arange(len(parents)), np.argmax(lp, axis=1)]
        trace.append([float(np.linalg.norm(mean)), float(scales.min()), float(scales.max())])
    return np.concatenate(pool), np.concatenate(ranks), trace


def run(task, initial, seed, method, rounds, batch, steps):
    rng = np.random.default_rng(seed + 717)
    strings, scores = (a.copy() for a in initial)
    editor = Editor(task.alphabet_size, task.length, seed)
    rows, audits = [], []
    def record(index, new, elapsed, n):
        valid = np.isfinite(new)
        return dict(seed=seed, method=method, round=index, calls=len(scores), best=float(np.max(scores)),
                    batch_feasible=float(valid.mean()), batch_mean_zero_infeasible=float(np.where(valid, new, 0).mean()),
                    proposals=n, elapsed_s=round(elapsed, 3))
    rows.append(record(0, scores, 0, 0))
    for index in range(1, rounds+1):
        start = time.perf_counter()
        round_rng = np.random.default_rng(rng.integers(2**32))
        labels = np.where(np.isfinite(scores), scores, -1.)
        fit = editor.fit(strings, labels, steps=steps)
        proxy = Ridge(alpha=1.).fit(features(strings, task.alphabet_size), labels)
        order = np.argsort(-scores, kind="stable")
        seeds = round_rng.choice(order[:max(8, len(order)//4)], 4, replace=False)
        pool, lp, trace = search(editor, strings[seeds], proxy, labels.mean(), method, round_rng)
        new = select(pool, lp, strings, batch, round_rng)
        values = task.score(new)
        audits.append(dict(round=index, parent_indices=seeds.tolist(), batch=new.tolist(), fit=fit,
                           scores=[float(v) if np.isfinite(v) else None for v in values],
                           control_norm_scale_min_max=trace))
        strings, scores = np.concatenate((strings, new)), np.concatenate((scores, values))
        rows.append(record(index, values, time.perf_counter()-start, len(pool)))
    assert len(set(map(tuple, strings))) == len(strings)
    return rows, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11,22,33,44,55,66])
    parser.add_argument("--task-seed", type=int, default=123)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--alphabet", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--initial", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    task = EhrlichTask(seed=args.task_seed, length=args.length, alphabet_size=args.alphabet,
                       motif_count=4, motif_length=4, quantization=4)
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for seed in args.seeds:
        initial = task.initial_pool(args.initial, seed)
        init_rows = [{"x":x.tolist(),"score":float(y)} for x,y in zip(*initial)]
        (args.output / f"initial-{seed}.json").write_text(json.dumps(init_rows))
        for method in METHODS:
            rows, audits = run(task, initial, seed, method, args.rounds, args.batch, args.steps)
            path = args.output / f"{seed}-{method}.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            path.with_suffix(".json").write_text(json.dumps(audits))
            print(seed, method, "best", rows[-1]["best"], "seconds", round(sum(r["elapsed_s"] for r in rows),1), flush=True)


if __name__ == "__main__":
    main()
