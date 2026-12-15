"""Targeted sensitivity run on the first observed underfilled medium fixed arm."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as engine
from feasibility.driver import fit_proxy, policy
from medium import MediumEditor
from synthetic import EhrlichTask
from warmstart import RELEASED_TASK_SEED, warm_start


class NovelFirst:
    def fit(self, strings, scores):
        self.history = {row.tobytes() for row in strings.astype(np.uint8)}
        return fit_proxy(strings, scores)

    def rank(self, method, strings, likelihood, proxy, rng):
        logits, diagnostics = policy(method, strings, likelihood, proxy, rng)
        # Each intermediate pool has 800 children; a paid selection has at least 2,000.
        if len(strings) < engine.PAID:
            return logits, diagnostics
        seen = self.history.copy()
        distinct_new = []
        for index, row in enumerate(strings.astype(np.uint8)):
            key = row.tobytes()
            if key not in seen:
                seen.add(key)
                distinct_new.append(index)
        if len(distinct_new) < engine.PAID:
            # The runner adds finite Gumbel noise before taking the top 2,000.
            # Reserve one slot for each novel design. Fill the rest at original weights.
            logits[distinct_new] = np.inf
        return logits, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=HERE / "novelty-check")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    engine.Editor = MediumEditor
    task = EhrlichTask(seed=RELEASED_TASK_SEED, length=32, alphabet_size=32,
                       motif_count=4, motif_length=4, quantization=4)
    start = warm_start(task, RELEASED_TASK_SEED)
    preference = NovelFirst()
    engine.run(502, "fixed", task, start, args.out, proxy_fit=preference.fit, rank=preference.rank)
    old, new = [folder / "502-fixed" for folder in (HERE / "medium", args.out)]
    curves = [json.loads((folder / "complete.json").read_text()) for folder in (old, new)]
    rows = []
    for index, (before, after) in enumerate(zip(*curves)):
        if index == 0:
            continue
        with np.load(old / f"round-{index}.npz") as a, np.load(new / f"round-{index}.npz") as b:
            same = all(np.array_equal(a[key], b[key]) for key in ("x", "y"))
            assert np.array_equal(b["y"], task.score(b["x"]))
        assert after["new_unique"] == min(engine.PAID, after["novel_available"])
        rows.append({"round":index, "original_new":before["new_unique"],
                     "novel_first_new":after["new_unique"], "identical_arrays":same,
                     "original_best":before["best"], "novel_first_best":after["best"]})
    assert all(r["identical_arrays"] for r in rows[:8])
    (args.out / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
