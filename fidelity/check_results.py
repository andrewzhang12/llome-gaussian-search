"""Replay the saved oracle queries and check per-method accounting."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic import EhrlichTask


def check(dataset_dir):
    settings = json.loads((dataset_dir / "settings.json").read_text())
    task = EhrlichTask(seed=settings["task_seed"], length=settings["length"],
                       alphabet_size=settings["alphabet"], motif_count=4,
                       motif_length=4, quantization=4)
    total = 0
    runs = 0
    for seed in settings["seeds"]:
        pool = json.loads((dataset_dir / f"initial-{seed}.json").read_text())
        initial_x, initial_y = task.initial_pool(settings["initial"], seed)
        np.testing.assert_array_equal([p["x"] for p in pool], initial_x)
        np.testing.assert_array_equal([p["score"] for p in pool], initial_y)
        first_parent_indices = None
        for arm in ("baseline", "fixed", "learned"):
            audit = json.loads((dataset_dir / f"{seed}-{arm}.json").read_text())
            with (dataset_dir / f"{seed}-{arm}.csv").open() as f:
                metrics = list(csv.DictReader(f))
            assert len(audit) == settings["rounds"] == len(metrics) - 1
            known = set(map(tuple, initial_x))
            scores = list(initial_y)
            assert len(known) == int(metrics[0]["calls"]) == len(scores)
            assert float(metrics[0]["best"]) == max(scores)
            for i, entry in enumerate(audit, 1):
                parents = entry["parent_indices"]
                assert len(parents) == len(set(parents)) == 4
                if i == 1:
                    if first_parent_indices is None:
                        first_parent_indices = parents
                    assert parents == first_parent_indices
                best_quarter = np.argsort(-np.asarray(scores), kind="stable")[:max(8, len(scores)//4)]
                assert set(parents) <= set(best_quarter)
                x = np.array(entry["batch"], dtype=np.int64)
                y = task.score(x)
                seen = set(map(tuple, x))
                assert len(x) == len(seen) == settings["batch"]
                assert seen.isdisjoint(known)
                np.testing.assert_array_equal(y, [-np.inf if s is None else s for s in entry["scores"]])
                known.update(seen)
                scores.extend(y)
                row = metrics[i]
                assert i == int(row["round"]) == entry["round"]
                assert row["method"] == arm and int(row["seed"]) == seed
                assert len(scores) == int(row["calls"]) == len(known)
                assert max(scores) == float(row["best"])
                assert np.isfinite(y).mean() == float(row["batch_feasible"])
                assert np.isclose(np.where(np.isfinite(y), y, 0).mean(), float(row["batch_mean_zero_infeasible"]))
                assert int(row["proposals"]) == 320
                trace = np.array(entry["control_norm_scale_min_max"])
                assert trace.shape == (4, 3)
                assert np.isfinite(trace).all()
                if arm == "baseline":
                    assert (trace[:, 0] == 0).all()
                if arm in ("fixed", "baseline"):
                    assert (trace[:, 1:] == .65).all()
                else:
                    assert (trace[:, 1:] >= .25 - 1e-9).all()
                    assert (trace[:, 1:] <= 1.5 + 1e-9).all()
                    assert (trace[:, 1] <= trace[:, 2]).all()
                total += len(x)
            runs += 1
    return {"task": dataset_dir.name, "runs": runs, "rescored_new_observations": total,
            "rescored_unique_initial_observations": settings["initial"] * len(settings["seeds"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for directory in args.result_dirs:
        print(json.dumps(check(directory)))
