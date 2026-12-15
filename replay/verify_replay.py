"""Repeat recorded catalog selections and compare predictions to per-run endpoints."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "scaled" / "catalog-check"
sys.path.insert(0, str(CHECKS))
import replay
import test_locked_policy as locked


def rows_at(path, key):
    with path.open(newline="") as handle:
        return {key(row): row for row in csv.DictReader(handle)}


def verify_pilot(features, measured):
    trials = 0
    for name, y in (("", measured), ("synthetic_control_", replay.synthetic_scores(features))):
        path = HERE / f"{name}trajectory.csv"
        reference = rows_at(path, lambda r: (int(r["seed"]), r["method"], int(r["round"])))
        for method in replay.METHODS:
            for seed in replay.SEEDS:
                for item in replay.trial(features, y, seed, method):
                    row = reference[(seed, method, item["round"])]
                    for field in ("calls", "best", "mean_scale", "spread_in_scales"):
                        observed = item[field]
                        if observed is None:
                            assert row[field] == ""
                        else:
                            np.testing.assert_allclose(observed, float(row[field]), rtol=1e-10, atol=1e-12)
                trials += 1
    print(f"Verified {trials} complete matched-panel trials against both saved trajectories.", flush=True)


def verify_confirm(data, panels):
    original = rows_at(CHECKS / "endpoints.csv", lambda r: (int(r["panel"]), int(r["seed"]), r["method"]))
    transfer = rows_at(CHECKS / "locked-endpoints.csv", lambda r: (int(r["panel"]), int(r["seed"])))
    for idx in range(panels):
        x, y = data[f"panel_{idx}_x"], data[f"panel_{idx}_y"]
        for seed in range(861, 869):
            for method in replay.METHODS:
                a = replay.trial(x, y, seed, method)
                saved = original[(idx, seed, method)]
                np.testing.assert_allclose([a[0]["best"], a[-1]["best"]],
                                           [float(saved["start"]), float(saved["best"])])
                b = locked.trial(x, y, seed, method)
                np.testing.assert_allclose(b, float(transfer[(idx, seed)][method]))
        print(f"Verified panel {idx + 1} of {panels} for both frozen optimizer choices.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, choices=range(13), default=12,
                        help="After checking the two-rule pilot, verify this many additional measured panels.")
    args = parser.parse_args()
    with np.load(HERE / "archived_panels.npz", allow_pickle=False) as archive:
        verify_pilot(archive["original_x"], archive["original_y"])
        verify_confirm(archive, args.panels)
