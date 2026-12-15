"""Verify the six-seed ordinary-editor reference and compare the four small-model arms."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCALED = HERE.parent
sys.path.insert(0, str(SCALED.parent))
from scaled.feasibility.compare_package import delta, measure
from scaled.warmstart import RELEASED_TASK_SEED, warm_start
from synthetic import EhrlichTask


def verify_reference(folder, oracle, starting_strings, starting_scores):
    rows = json.loads((folder / "complete.json").read_text())
    history = set(map(bytes, starting_strings.astype(np.uint8)))
    incumbent = float(starting_scores.max())
    assert len(rows) == 11
    assert rows[0] == {"round": 0, "calls": 10000, "best": incumbent, "unique": len(history)}
    for index, row in enumerate(rows[1:], 1):
        with np.load(folder / f"round-{index}.npz") as batch:
            strings, scores = batch["x"], batch["y"]
        assert strings.shape == (2000, 32)
        np.testing.assert_array_equal(scores, oracle.score(strings))
        assert row["calls"] == 10000 + index * 2000
        assert row["proposed"] == 8000 and row["policy"] == {}
        new_strings = set(map(bytes, strings))
        assert len(new_strings - history) == row["new_unique"]
        history.update(new_strings)
        incumbent = max(incumbent, float(scores.max()))
        assert row["best"] == incumbent
        valid = np.isfinite(scores)
        np.testing.assert_allclose(valid.mean(), row["batch_feasible"])
        np.testing.assert_allclose(np.where(valid, scores, 0).mean(), row["batch_mean_zero_invalid"])
    return len(history) - rows[0]["unique"]


def main():
    torch.set_num_threads(1)
    seeds = list(range(501, 507))
    oracle = EhrlichTask(seed=RELEASED_TASK_SEED, length=32, alphabet_size=32,
                         motif_count=4, motif_length=4, quantization=4)
    x0, y0 = warm_start(oracle, RELEASED_TASK_SEED)
    records = {}
    unique_counts = []
    for seed in seeds:
        baseline = HERE / "small" / f"{seed}-baseline"
        unique_counts.append(verify_reference(baseline, oracle, x0, y0))
        records[seed] = {
            "likelihood": measure(baseline),
            "original-fixed": measure(SCALED / "reference-on-501" / f"{seed}-fixed"),
            "feasibility-fixed": measure(SCALED / "feasibility" / "heldout" / f"{seed}-fixed"),
            "feasibility-learned": measure(SCALED / "feasibility" / "heldout" / f"{seed}-learned"),
        }
    methods = records[seeds[0]]
    means = {}
    contrasts = {}
    for name, metrics in methods.items():
        means[name] = {key: float(np.mean([records[s][name][key] for s in seeds])) for key in metrics}
        if name != "likelihood":
            contrasts[name + "_minus_likelihood"] = {
                key: delta([records[s][name][key] for s in seeds],
                           [records[s]["likelihood"][key] for s in seeds])
                for key in metrics
            }
    receipt = {
        "scope": "Secondary, matched ordinary-likelihood reference for the small-model study. "
                 "Seeds 501-503 also appear in the prespecified three-seed size study. "
                 "Seeds 504-506 extend only this ordinary-editor comparison.",
        "seeds": seeds, "likelihood_paid_records_rescored": 120000,
        "likelihood_distinct_new_strings_by_seed": unique_counts, "method_means": means,
        "contrasts": contrasts, "by_seed": records,
        "intervals": "95% percentile bootstrap of six paired search seeds conditional on shared instance and warm start.",
    }
    (HERE / "plain-comparison.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
