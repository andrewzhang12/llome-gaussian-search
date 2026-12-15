"""Re-score every saved batch and compare the two editor sizes on paired seeds."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from editor import SmallLM, training_pairs
from medium import MediumLM
from warmstart import RELEASED_TASK_SEED, warm_start
from synthetic import EhrlichTask


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_folder(size, policy, seed):
    local = HERE / size / f"{seed}-{policy}"
    if (local / "complete.json").exists():
        return local
    if size == "small" and policy != "baseline":
        return HERE.parent / "feasibility" / "heldout" / f"{seed}-{policy}"
    raise FileNotFoundError(local / "complete.json")


def audit(size, policy, seed, task, warm):
    folder = run_folder(size, policy, seed)
    rows = json.loads((folder / "complete.json").read_text())
    warm_x, warm_y = warm
    best = float(warm_y.max())
    seen = set(map(bytes, warm_x.astype(np.uint8)))
    assert len(rows) == 11 and rows[0]["calls"] == 10000
    assert rows[0]["unique"] == len(seen) and rows[0]["best"] == best
    key = {"size": size, "policy": policy, "seed": seed}
    curve = []
    avg_score, avg_feasible, elapsed = [], [], []
    warm_unique = len(seen)
    unique_scores, unique_feasible = [], []
    repeats_by_round, fallback_rounds, empty_rounds = [], [], []
    previous_x, previous_y = warm_x, warm_y
    curve.append(dict(**key, round=0, calls=10000, best=best, novel_available="", new_distinct="", repeats=""))
    for step, row in enumerate(rows[1:], 1):
        pairs = training_pairs(previous_x, previous_y, np.random.default_rng(1))
        assert len(pairs) == row["fit"]["pairs"] and len(pairs) > 0
        assert np.isfinite(row["fit"]["mean_loss"])
        if np.all(pairs[:,0] == pairs[:,1]):
            fallback_rounds.append(step)
        with np.load(folder / f"round-{step}.npz") as archive:
            x, y = archive["x"], archive["y"]
        assert x.shape == (2000,32) and y.shape == (2000,)
        assert np.all(x < 32)
        np.testing.assert_array_equal(task.score(x), y)
        new_indices = []
        for pos, key_bytes in enumerate(map(bytes, x.astype(np.uint8))):
            if key_bytes not in seen:
                seen.add(key_bytes)
                new_indices.append(pos)
        assert len(new_indices) == row["new_unique"]
        new_y = y[new_indices]
        unique_feasible.extend(np.isfinite(new_y).tolist())
        unique_scores.extend(np.where(np.isfinite(new_y), new_y, 0.).tolist())
        repeats_by_round.append(len(y) - len(new_indices))
        if len(new_indices) == 0:
            empty_rounds.append(step)
        previous_x, previous_y = x, y
        is_feasible = np.isfinite(y)
        feasible = float(is_feasible.mean())
        score = float(np.where(is_feasible, y, 0.).mean(dtype=np.float64))
        best = max(best, float(y.max()))
        calls = 10000 + 2000 * step
        assert best == row["best"] and row["calls"] == calls and row["round"] == step
        assert row["proposed"] == 8000 and row["fit"]["steps"] == 96
        assert np.isclose(feasible, row["batch_feasible"])
        assert np.isclose(score, row["batch_mean_zero_invalid"])
        if policy != "baseline":
            assert row["policy"]["calls"] == 128
            if policy == "fixed":
                assert row["policy"]["condition_number"] == 1.
        curve.append(dict(**key, round=step, calls=calls, best=best, novel_available=row["novel_available"],
                          new_distinct=len(new_indices), repeats=len(y)-len(new_indices)))
        avg_score.append(score)
        avg_feasible.append(feasible)
        elapsed.append(row["elapsed"])
    auc = np.trapezoid([r["best"] for r in curve], dx=.1)
    details = dict(**key,
        unique_new=len(seen)-warm_unique, cumulative_repeats=sum(repeats_by_round),
        repeat_rounds=sum(r>0 for r in repeats_by_round), max_round_repeats=max(repeats_by_round),
        empty_query_rounds=" ".join(map(str, empty_rounds)),
        identity_train_rounds=" ".join(map(str, fallback_rounds)),
        unique_feasibility=float(np.mean(unique_feasible)), unique_avg_score=float(np.mean(unique_scores)))
    return dict(**key, terminal_best=best, auc=float(auc), feasibility=float(np.mean(avg_feasible)),
                avg_score=float(np.mean(avg_score)), elapsed_s=float(np.sum(elapsed)),
                total_distinct=len(seen)), curve, details


def main():
    torch.set_num_threads(1)
    protocol = json.loads((HERE / "protocol.json").read_text())
    source = json.loads((HERE.parent / "feasibility" / "protocol.json").read_text())
    for name, expected in source["source_sha256"].items():
        assert hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() == expected, name
    seeds = protocol["seeds"]
    methods = ["baseline", "fixed", "learned"]
    task = EhrlichTask(seed=RELEASED_TASK_SEED, length=32, alphabet_size=32,
                       motif_count=4, motif_length=4, quantization=4)
    warm = warm_start(task, RELEASED_TASK_SEED)
    endpoints, curves, means, deltas, uniqueness = [], [], [], [], []
    metrics = ["terminal_best", "auc", "feasibility", "avg_score", "elapsed_s","total_distinct"]
    for size in ("small", "medium"):
        for policy in methods:
            rows = []
            for seed in seeds:
                row, curve, details = audit(size, policy, seed, task, warm)
                uniqueness.append(details)
                endpoints.append(row)
                rows.append(row)
                curves.extend(curve)
            means.append(dict(size=size, policy=policy, **{
                m: float(np.mean([r[m] for r in rows])) for m in metrics
            }))
    by_key = {(r["size"], r["policy"], r["seed"]):r for r in endpoints}
    for policy in methods:
        for seed in seeds:
            small, medium = (by_key[size, policy, seed] for size in ("small","medium"))
            deltas.append(dict(policy=policy, seed=seed, **{
                m:medium[m] - small[m] for m in metrics
            }))
    write_csv("endpoints.csv", endpoints)
    write_csv("curves.csv", curves)
    write_csv("unique_queries.csv", uniqueness)
    write_csv("paired_differences.csv", deltas)
    n = {size:sum(p.numel() for p in model().parameters() if p.requires_grad)
         for size,model in (("small",SmallLM),("medium",MediumLM))}
    report = dict(seeds=seeds, models=n, runs=len(endpoints), rescored=len(endpoints)*20000,
                  distinct_warm=len(np.unique(warm[0],axis=0)), initial_best=float(warm[1].max()),
                  means=means,
                  unique_means=[dict(size=size,policy=method,**{
                      name:float(np.mean([r[name] for r in uniqueness if r["size"] == size and r["policy"] == method]))
                      for name in ("unique_new","cumulative_repeats","unique_avg_score","unique_feasibility")
                  }) for size in ("small","medium") for method in methods])
    (HERE / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
