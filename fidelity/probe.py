"""Reduced SFT-style baseline diagnostic at easy and published f2 dimensions.

Run from any directory with the main experiment's Python environment:
    python /path/to/Project-2-LLOME/fidelity/probe.py

The public YAML (adjacent) is an input reference; no authors' model weights
are loaded. Scoring implements holo-bench's Ehrlich oracle. Local fits use
a scratch causal Transformer, feasible seed draws, and a smaller budget.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from model import Editor
from synthetic import EhrlichTask


SEEDS = [101, 202, 303]
SHAPES = {"reduced": (16, 8, 2, 3, 3), "f2_dimensions": (32, 32, 4, 4, 4)}
START = 64
ROUNDS = 4
BATCH = 12
PARENTS = 8
BRANCHES = 4
DEPTH = 2
STEPS = 20


def run(condition, params, seed):
    start = time.perf_counter()
    task = EhrlichTask(0, *params)
    model = Editor(task.alphabet_size, task.length, seed)
    rng = np.random.default_rng(seed)
    x, y = task.initial_pool(START, seed)
    seen = {s.tobytes() for s in x}
    score_values, count_values = np.unique(y, return_counts=True)
    result = dict(
        condition=condition, seed=seed, parameters=model.parameter_count,
        initial_unique=len(seen), initial_positive=int((y > 0).sum()),
        initial_feasible=int(np.isfinite(y).sum()), initial_best=float(y.max()),
        initial_score_histogram=dict(zip(map(str, score_values), map(int, count_values))),
        rounds=[],
    )
    for nr in range(ROUNDS):
        fit = model.fit(x, y, steps=STEPS)
        # Shuffle first so ties do not preferentially select early observations.
        order = rng.permutation(len(y))
        top = order[np.argsort(-y[order], kind="stable")[:PARENTS]]
        candidates, logp = model.refine(
            x[top], seed=rng.integers(2**31), branches=BRANCHES, depth=DEPTH
        )
        queried = []
        for idx in np.argsort(-logp, kind="stable"):
            key = candidates[idx].tobytes()
            if key in seen:
                continue
            queried.append(candidates[idx])
            seen.add(key)
            if len(queried) == BATCH:
                break
        if len(queried) != BATCH:
            raise ValueError("Too few distinct proposals for the declared budget.")
        q = np.asarray(queried)
        scores = task.score(q)
        x = np.vstack((x, q))
        y = np.r_[y, scores]
        result["rounds"].append(dict(
            round=nr+1, generated=len(candidates), queried=len(q),
            feasible=int(np.isfinite(scores).sum()), positive=int((scores > 0).sum()),
            best_so_far=float(y.max()), training=fit,
        ))
    result.update(
        final_best=float(y.max()),
        gain=float(y.max()) - result["initial_best"],
        new_feasible=sum(r["feasible"] for r in result["rounds"]),
        new_positive=sum(r["positive"] for r in result["rounds"]),
        elapsed_seconds=time.perf_counter() - start,
    )
    return result


def main():
    torch.set_num_threads(1)
    runs = [run(name, dims, s) for name, dims in SHAPES.items() for s in SEEDS]
    results = {
        "scope": "Reduced SFT-style baseline. Shared budgeting protocol across two shape settings. Task seed fixed at 0 for each shape. Independent run seeds change initial data, model and sampling.",
        "sources": {
            "authors_config": "https://github.com/prescient-design/llome/blob/c15ef89dba98193110eda2b000c9cd30a73f3fd3/config/pipeline_sft_f2.yaml",
            "scoring": "https://github.com/prescient-design/holo-bench/tree/a58d03ed7edfadb56f88483b3444b8d8fede6a95",
            "paper": "https://arxiv.org/html/2410.22296v5",
        },
        "settings": dict(initial=START, rounds=ROUNDS, new_labels_per_round=BATCH,
                         top_parents=PARENTS, branches=BRANCHES, refinement_depth=DEPTH,
                         optimizer_steps_per_fit=STEPS, shapes=SHAPES, seeds=SEEDS),
        "runs": runs,
    }
    out = FOLDER / "summary.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False))
    tmp.replace(out)
    for r in runs:
        print(r["condition"], r["seed"], r["initial_positive"], r["initial_best"],
              r["final_best"], r["new_feasible"], round(r["elapsed_seconds"], 2))


if __name__ == "__main__":
    main()
