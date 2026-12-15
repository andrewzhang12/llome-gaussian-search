"""Recompute the reported catalog effects and intervals from saved trial values."""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "scaled" / "catalog-check"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify(label, a, b, reported, interval, rng_seed):
    # Reduce the repeated starts inside a panel before independent resampling.
    difference = a - b
    unit_means = difference.reshape(difference.shape[0], -1).mean(axis=1)
    bootstrap = np.random.default_rng(rng_seed).choice(unit_means, (20000, len(unit_means))).mean(axis=1)
    bounds = np.quantile(bootstrap, [.025, .975])
    np.testing.assert_allclose([difference.mean(), *bounds], [reported["mean"], *reported[interval]])
    print(f"{label:39}  {difference.mean():+.6f}  [{bounds[0]:+.6f}, {bounds[1]:+.6f}]")


def main():
    for prefix, label in [("synthetic_control_", "Artificial, original panel"), ("", "Measured, original panel")]:
        records = read_csv(HERE / f"{prefix}trajectory.csv")
        reference = json.loads((HERE / f"{prefix}summary.json").read_text())
        groups = {}
        for method in ("baseline", "fixed", "learned"):
            ends = {int(r["seed"]): float(r["best"]) for r in records
                    if r["method"] == method and r["round"] == "6"}
            groups[method] = np.array([ends[s] for s in reference["seeds"]])
            np.testing.assert_allclose(groups[method].mean(), reference["mean_best_by_round"][method][-1])
        for a,b in (("fixed", "baseline"), ("learned", "fixed")):
            verify(f"{label}, {a}−{b}", groups[a], groups[b],
                   reference["paired_final"][f"{a}_minus_{b}"], "paired_bootstrap_95", 923)
    rows = read_csv(CHECKS / "locked-endpoints.csv")
    paired = sorted(rows, key=lambda r: (int(r["panel"]), int(r["seed"])))
    groups = {m: np.array([float(row[m]) for row in paired]).reshape(12, 8)
              for m in ("baseline","fixed","learned")}
    reference = json.loads((CHECKS / "locked-summary.json").read_text())
    for m,y in groups.items():
        np.testing.assert_allclose(y.mean(), reference["means"][m])
    for a,b in (("fixed", "baseline"), ("learned", "fixed")):
        verify(f"Measured, 12 panels, {a}−{b}", groups[a], groups[b],
               reference[f"{a} minus {b}"], "panel_boot_95", 617)


if __name__ == "__main__":
    main()
