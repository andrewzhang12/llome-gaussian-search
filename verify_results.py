"""Recompute the main point estimates from the saved scores, using only Python.

Run from any directory. This read-only check uses the recorded benchmark labels.
REPRODUCE.md covers re-scoring the strings, resampling intervals and retraining.
"""
import ast
import csv
import json
import math
from pathlib import Path
from statistics import mean
import struct
import sys
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
SCALED = ROOT / "scaled"
SIZE = SCALED / "size-study"
METHODS = ("baseline", "fixed", "learned")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(label, value, expected, tolerance=1e-10):
    if not math.isclose(value, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label}: recomputed {value}, expected {expected}")


def read_scores(path):
    """Read the archive's fixed 2,000-element float32 NPY format without NumPy."""
    with ZipFile(path) as batch:
        data = batch.read("y.npy")
    require(data[:8] == b"\x93NUMPY\x01\x00", f"{path}: expected NPY version 1.0")
    start = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:start].decode("ascii").strip())
    require(header["descr"] == "<f4" and header["shape"] == (2000,),
            f"{path}: expected 2,000 little-endian float32 scores")
    return struct.unpack("<2000f", data[start:])


def read_run(folder, method, seed):
    run = SCALED / folder / f"{seed}-{method}"
    log = read_json(run / "complete.json")
    require(len(log) == 11 and log[0] == {"round": 0, "calls": 10000, "best": 0.09375, "unique": 1059},
            f"{run}: expected the shared genetic start followed by ten rounds")
    best = log[0]["best"]
    total = feasible = distinct = 0
    ratios = []
    for step, row in enumerate(log[1:], 1):
        path = run / f"round-{step}.npz"
        require(row["round"] == step and row["calls"] == 10000 + 2000 * step,
                f"{path}: inconsistent round or evaluation budget")
        require(row["proposed"] == 8000 and row["fit"]["steps"] == 96,
                f"{path}: inconsistent proposal or training budget")
        # Infeasible labels are -infinity. They still use one evaluation each.
        scores = read_scores(path)
        valid = [value for value in scores if value != -math.inf]
        require(valid and all(0 <= value <= 1 for value in valid), f"{path}: invalid scores")
        best = max(best, max(valid))
        check(f"{path} batch maximum", max(valid), row["new_best"])
        check(f"{path} best to date", best, row["best"])
        check(f"{path} feasibility", len(valid) / len(scores), row["batch_feasible"])
        # The original batch log rounded the mean to single precision.
        check(f"{path} mean", sum(valid) / len(scores), row["batch_mean_zero_invalid"], 4e-8)
        total += sum(valid)
        feasible += len(valid)
        distinct += row["new_unique"]

        fit = row["policy"]  # Final selection fit, after the ten refinement stages.
        if method == "baseline":
            require(fit == {}, f"{path}: unexpected search controls in likelihood baseline")
            continue
        check(f"{path} proxy evaluations", fit["calls"], 128)
        check(f"{path} covariance trace", fit["covariance_trace"], 8)
        # C is diagonal, so its condition number equals max variance / min variance.
        ratio = fit["condition_number"]
        if method == "fixed":
            check(f"{path} isotropic variance ratio", ratio, 1)
        else:
            require(math.isfinite(ratio) and ratio > 1, f"{path}: no variance adaptation")
        ratios.append(ratio)
    return {"best": best, "score": total / 20000, "feasible": feasible / 20000,
            "distinct": distinct, "ratio": mean(ratios) if ratios else None}


def check_pairs(title, tested, control, reference, metric="best"):
    """Check how the difference pairs within each seed, before averaging."""
    differences = [a[metric] - b[metric] for a, b in zip(tested, control)]
    require(len(reference["by_seed"]) == len(differences), f"{title}: missing paired results")
    for actual, saved in zip(differences, reference["by_seed"]):
        check(title, actual, saved, 4e-8)
    expected = reference["difference"] if "difference" in reference else reference["mean"]
    check(title, mean(differences), expected, 4e-8)
    return mean(differences)


def check_synthetic():
    original = read_json(SCALED / "heldout/summary.json")
    follow_up = read_json(SIZE / "plain-comparison.json")
    paired = read_json(SCALED / "feasibility/paired-package.json")
    # Display labels, archive paths, and published final-best / score-per-call / feasible means.
    groups = [
        ("Likelihood", "heldout", "baseline", (0.5703, 0.1920, 0.7158)),
        ("Fixed", "heldout", "fixed", (0.5710, 0.2091, 0.7527)),
        ("Learned", "heldout", "learned", (0.5391, 0.2136, 0.7634)),
        ("Likelihood", "size-study/small", "baseline", (0.6016, 0.1828, 0.7159)),
        ("Original fixed", "reference-on-501", "fixed", (0.6432, 0.2214, 0.7555)),
        ("Feasibility-aware fixed", "feasibility/heldout", "fixed", (0.6875, 0.3338, 0.9087)),
        ("Feasibility-aware learned", "feasibility/heldout", "learned", (0.5781, 0.3184, 0.9176)),
    ]
    runs = {}
    print("Ehrlich f2                Seeds      Best   Score/call  Feasible   Variance ratio")
    for label, folder, method, published in groups:
        primary = folder == "heldout"
        start = 401 if primary else 501
        items = [read_run(folder, method, seed) for seed in range(start, start + 6)]
        runs[folder, method] = items
        values = [mean(row[key] for row in items) for key in ("best", "score", "feasible")]
        if primary:
            ref = original["methods"][method]
            fields = ("best", "mean_new_zero_invalid", "feasible")
        else:
            key = {"size-study/small": "likelihood", "reference-on-501": "original-fixed",
                   "feasibility/heldout": f"feasibility-{method}"}[folder]
            ref = follow_up["method_means"][key]
            fields = ("endpoint", "new_mean", "feasible")
            if method != "baseline":
                require(ref == paired["method_means"][key], f"{label}: follow-up summaries differ")
        for field, number, rounded in zip(fields, values, published):
            check(f"{folder} {label} {field}", number, ref[field], 4e-8)
            check(f"{folder} {label} reported {field}", number, rounded, 0.00005)
        ratio_text = "-"
        if method != "baseline":
            ratio = mean(row["ratio"] for row in items)
            expected = 1 if method == "fixed" else (5.49 if primary else 6.87)
            check(f"{folder} {label} mean variance ratio", ratio, expected, 0.005)
            ratio_text = f"{ratio:.2f}"
        print(f"{label:<26}{start}-{start+5}  {values[0]:.4f}     {values[1]:.4f}"
              f"    {values[2]:6.2%}   {ratio_text:>8}")

    old = runs["reference-on-501", "fixed"]
    new = runs["feasibility/heldout", "fixed"]
    original_gap = check_pairs("Original learned minus fixed", runs["heldout", "learned"],
                               runs["heldout", "fixed"], original["comparisons"]["learned-fixed"]["best"])
    revised_gap = check_pairs("Revised learned minus fixed", runs["feasibility/heldout", "learned"],
                              new, paired["contrasts"]["feasibility-learned_minus_feasibility-fixed"]["endpoint"])
    print(f"Best score, learned minus fixed: {original_gap:+.4f} original, {revised_gap:+.4f} feasibility-aware.")
    comparison = paired["contrasts"]["feasibility-fixed_minus_original-fixed"]
    check_pairs("Effect of revised ranking on best score", new, old, comparison["endpoint"])
    check_pairs("Effect on score/call", new, old, comparison["new_mean"], "score")
    check_pairs("Effect on feasibility", new, old, comparison["feasible"], "feasible")
    for metric in ("score", "feasible"):
        require(all(b[metric] > a[metric] for a, b in zip(old, new)),
                f"Fixed search: gain in {metric} was not positive on all six seeds")
    gain = 100 * (mean(row["score"] for row in new) / mean(row["score"] for row in old) - 1)
    change = 100 * mean(b["feasible"] - a["feasible"] for a, b in zip(old, new))
    check("Score per call gain (%)", gain, 50.8, 0.05)
    check("Feasibility gain (percentage points)", change, 15.32, 0.005)
    print(f"Fixed search with feasibility awareness: {gain:+.1f}% score/call,"
          f" {change:+.2f} percentage points feasible. Both rose on 6/6 seeds.")
    print("Each Gaussian row averages 60 final selection fits. All traces equal 8.")
    return runs


def check_editor_sizes(runs):
    study = read_json(SIZE / "summary.json")
    means = {(row["size"], row["policy"]): row for row in study["means"]}
    require(study["models"] == {"small": 227904, "medium": 898176}, "Unexpected editor sizes")
    print("\nEditor size, mean best across seeds 501-503 (227,904 -> 898,176 parameters)")
    for method in METHODS:
        folder = "size-study/small" if method == "baseline" else "feasibility/heldout"
        small = runs[folder, method][:3]
        wider = [read_run("size-study/medium", method, seed) for seed in range(501, 504)]
        for size, rows in (("small", small), ("medium", wider)):
            ref = means[size, method]
            for field, metric in (("terminal_best", "best"), ("avg_score", "score"), ("feasibility", "feasible")):
                check(f"{size} {method} {field}", mean(row[metric] for row in rows), ref[field])
            check(f"{size} {method} distinct", mean(row["distinct"] for row in rows) + 1059,
                  ref["total_distinct"])
        changes = [b["best"] - a["best"] for a, b in zip(small, wider)]
        require(min(changes) < 0 < max(changes) and 0 in changes,
                f"{method}: expected one improvement, one tie and one decline")
        print(f"  {method:<10} {mean(row['best'] for row in small):.4f} -> "
              f"{mean(row['best'] for row in wider):.4f}")
    print("Verified 51 distinct runs at 30,000 calls each, including 1,020,000 saved post-start scores.")


def check_catalog():
    print("\nCatalog replay at 120 lookups     Fixed - baseline    Learned - fixed")
    for prefix, title in (("synthetic_control_", "Artificial, same panel"), ("", "Measured, same panel")):
        reference = read_json(ROOT / f"replay/{prefix}summary.json")
        rows = read_csv(ROOT / f"replay/{prefix}trajectory.csv")
        values = {(r["method"], int(r["seed"]), int(r["round"])): float(r["best"]) for r in rows}
        require(len(values) == len(rows) == 3 * 20 * 7, f"{title}: incomplete or duplicate trials")
        require(all(int(r["calls"]) == 48 + 12 * int(r["round"]) for r in rows),
                f"{title}: unexpected lookup budget")
        for method in METHODS:
            for step in range(7):
                scores = [values[method, seed, step] for seed in range(20)]
                check(f"{title} {method} round {step}", mean(scores),
                      reference["mean_best_by_round"][method][step])
        for seed in range(20):
            require(len({values[m, seed, 0] for m in METHODS}) == 1, f"{title}: unmatched start {seed}")
            check(f"{title} seed {seed} tie", values["fixed", seed, 6], values["learned", seed, 6])
        gain = mean(values["fixed", seed, 6] - values["baseline", seed, 6] for seed in range(20))
        check(f"{title} gain", gain, reference["paired_final"]["fixed_minus_baseline"]["mean"])
        check(f"{title} reported gain", gain, 0.0298 if prefix else 0.0052, 0.00005)
        check(f"{title} learned minus fixed", reference["paired_final"]["learned_minus_fixed"]["mean"], 0)
        print(f"  {title:<31} {gain:+.5f}             {0:+.5f}")

    catalog = SCALED / "catalog-check"
    reference = read_json(catalog / "locked-summary.json")
    rows = read_csv(catalog / "locked-endpoints.csv")
    keys = {(int(r["panel"]), int(r["seed"])) for r in rows}
    expected = {(panel, seed) for panel in range(12) for seed in range(861, 869)}
    require(keys == expected and len(rows) == 96, "Expected eight starts in each of 12 fresh panels")
    scores = {method: mean(float(r[method]) for r in rows) for method in METHODS}
    for method in METHODS:
        check(f"12 panels {method}", scores[method], reference["means"][method])
    gain = scores["fixed"] - scores["baseline"]
    extra = scores["learned"] - scores["fixed"]
    check("12 panels fixed gain", gain, reference["fixed minus baseline"]["mean"])
    check("12 panels learned gain", extra, reference["learned minus fixed"]["mean"])
    check("12 panels reported fixed gain", gain, 0.00690, 0.000005)
    check("12 panels reported learned gain", extra, 0.00039, 0.000005)
    print(f"  Measured, 12 fresh panels       {gain:+.5f}             {extra:+.5f}")


if __name__ == "__main__":
    try:
        runs = check_synthetic()
        check_editor_sizes(runs)
        check_catalog()
    except (ValueError, OSError, KeyError, TypeError, BadZipFile, struct.error, SyntaxError) as error:
        sys.exit(f"Verification failed: {error}")
    print("\nPASS - Main point estimates match the archived scores and summaries.")
