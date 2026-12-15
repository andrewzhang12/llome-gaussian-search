"""Draw the manuscript figures from an extracted LLOME results archive.

Requires NumPy, Matplotlib, and LaTeX with Latin Modern. Color choices follow
the Okabe–Ito palette described by Wong (Nature Methods, 2011,
doi:10.1038/nmeth.1618). Line patterns and marker shapes add non-color cues.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


# Each curve keeps the same appearance when it appears in another figure.
INK = "#191919"
BLUE = "#0072B2"
VERMILION = "#D55E00"
STYLES = {
    "likelihood": dict(color=INK, marker="o", linestyle=(0, (1.5, 2.1)), markerfacecolor="white"),
    "original-fixed": dict(color=BLUE, marker="s", linestyle=(0, (5, 2.6)), markerfacecolor="white"),
    "aware-fixed": dict(color=BLUE, marker="D", linestyle="-", markerfacecolor=BLUE),
    "learned": dict(color=VERMILION, marker="^", linestyle=(0, (6, 2, 1.3, 2)), markerfacecolor="white"),
}
WIDTH = 6.45
SEEDS = (501, 502, 503)
SEED_MARKERS = ("o", "s", "^")


def load_json(file):
    return json.loads(file.read_text())


def scores(folder, method, seed):
    records = load_json(folder / f"{seed}-{method}" / "complete.json")
    if [r["calls"] for r in records] != list(range(10000, 30001, 2000)):
        raise ValueError(f"Unexpected query budget in {folder}, seed {seed}, {method}")
    return np.array([r["best"] for r in records])


def apply_style():
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 10.3,
        "font.weight": "normal", "axes.labelweight": "normal", "axes.labelsize": 10.3,
        "axes.titlesize": 10.3, "axes.titleweight": "normal", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#606060", "axes.labelcolor": INK,
        "axes.linewidth": .55, "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
        "text.color": INK, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.major.width": .55, "ytick.major.width": .55, "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3, "legend.fontsize": 9.2, "legend.frameon": False,
        "grid.color": "#d9d9d9", "grid.linewidth": .45, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def save(fig, dest, name):
    fig.savefig(dest / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def trajectories(root, dest, aware):
    scaled = root / "scaled"
    if aware:
        seeds = range(501, 507)
        curves = [
            ("likelihood", scaled / "size-study/small", "baseline", "Likelihood only"),
            ("original-fixed", scaled / "reference-on-501", "fixed", "Original fixed Gaussian"),
            ("aware-fixed", scaled / "feasibility/heldout", "fixed", "Feasibility-aware fixed"),
            ("learned", scaled / "feasibility/heldout", "learned", "Feasibility-aware learned"),
        ]
    else:
        seeds = range(401, 407)
        curves = [
            ("likelihood", scaled / "heldout", "baseline", "Likelihood only"),
            ("original-fixed", scaled / "heldout", "fixed", "Fixed Gaussian"),
            ("learned", scaled / "heldout", "learned", "Learned Gaussian"),
        ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
    calls = np.arange(10, 31, 2)
    for i, (style, folder, method, label) in enumerate(curves):
        mean = np.mean([scores(folder, method, seed) for seed in seeds], axis=0)
        # Stagger markers along coinciding trajectories; all 11 checkpoints are drawn.
        ax.plot(calls, mean, label=label, markevery=(i, len(curves)), markersize=4.2,
                markeredgewidth=.95, linewidth=1.4, **STYLES[style])
    ax.set(xlabel="True evaluations (thousands)", ylabel="Mean best score found",
           xlim=(9.8, 30.2), xticks=[10, 14, 18, 22, 26, 30],
           ylim=(0, .8), yticks=[0, .2, .4, .6, .8])
    ax.grid(axis="y")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2 if aware else 3,
              borderaxespad=0, handlelength=2.9, columnspacing=1.1, handletextpad=.55,
              labelspacing=.28)
    # Matching axes boxes keep the physical scale equal across the two cohorts.
    fig.subplots_adjust(left=.09, right=.977, top=.765, bottom=.24)
    save(fig, dest, "trajectory-feasibility" if aware else "trajectory-original")


def size_contrasts(root, dest):
    scaled = root / "scaled"
    medium = scaled / "size-study/medium"
    settings = [
        ("baseline", "Likelihood only", INK, scaled / "size-study/small"),
        ("fixed", "Feasibility-aware fixed", BLUE, scaled / "feasibility/heldout"),
        ("learned", "Feasibility-aware learned", VERMILION, scaled / "feasibility/heldout"),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.05))
    ax.axvline(0, color="#646464", lw=.8)
    for y, (method, _, color, small) in enumerate(settings):
        for seed, marker in zip(SEEDS, SEED_MARKERS):
            change = scores(medium, method, seed)[-1] - scores(small, method, seed)[-1]
            ax.plot(change, y, marker=marker, markersize=5.3, linestyle="none",
                    color=color, markerfacecolor=color if marker == "o" else "white",
                    markeredgewidth=1.15)
    ax.set(xlabel="Paired difference in final best score (wider minus small)",
           yticks=[0, 1, 2], yticklabels=[r[1] for r in settings], ylim=(2.45, -.45),
           xlim=(-.48, .48), xticks=[-.4, -.2, 0, .2, .4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "$0$" if v == 0 else f"${v:+.1f}$"))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    handles = [Line2D([], [], color=INK, marker=m, markersize=4.8, linestyle="none",
                      markerfacecolor=INK if m == "o" else "white", label=f"Seed {s}")
               for s, m in zip(SEEDS, SEED_MARKERS)]
    ax.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.03),
              handlelength=.9, columnspacing=1.4, borderaxespad=0)
    fig.subplots_adjust(left=.246, right=.977, bottom=.27, top=.82)
    save(fig, dest, "editor-size")


def catalog_contrasts(root, dest):
    contexts = [
        ("Artificial, original panel", root / "replay/synthetic_control_summary.json"),
        ("Measured, original panel", root / "replay/summary.json"),
        ("Measured, 12 new panels", root / "scaled/catalog-check/locked-summary.json"),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.10))
    ax.axvline(0, color="#646464", lw=.8)
    for y, (_, path) in enumerate(contexts):
        result = load_json(path)
        if "paired_final" in result:
            estimates = result["paired_final"]
            keys = ["fixed_minus_baseline", "learned_minus_fixed"]
            interval = "paired_bootstrap_95"
        else:
            estimates = result
            keys = ["fixed minus baseline", "learned minus fixed"]
            interval = "panel_boot_95"
        styles = [(BLUE, "o", "Fixed minus baseline"), (VERMILION, "^", "Learned minus fixed")]
        for offset, key, (color, marker, legend) in zip([-.15, .15], keys, styles):
            row = estimates[key]
            mean = row["mean"]
            low, high = row[interval]
            ax.errorbar(mean, y + offset, xerr=[[mean - low], [high - mean]], fmt=marker,
                        color=color, markersize=4.9, lw=1.2, capsize=2.6, capthick=1,
                        markerfacecolor=color if marker == "o" else "white",
                        markeredgewidth=1, label=legend if y == 0 else None)
    ax.set(xlabel="Paired difference in best score at 120 lookups",
           xlim=(-.018, .057), xticks=[-.01, 0, .01, .02, .03, .04, .05],
           yticks=[0, 1, 2], yticklabels=[c[0] for c in contexts], ylim=(2.55, -.55))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "$0$" if v == 0 else f"${v:+.2f}$"))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.03), borderaxespad=0,
              columnspacing=1.1, handlelength=1.9, handletextpad=.45)
    fig.subplots_adjust(left=.25, right=.978, bottom=.27, top=.82)
    save(fig, dest, "archived-score-comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path, help="Directory containing scaled/ and replay/")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "plots")
    parser.add_argument("--only", choices=["search", "size", "measured"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    apply_style()
    if args.only in (None, "search"):
        trajectories(args.results_root, args.out, aware=False)
        trajectories(args.results_root, args.out, aware=True)
    if args.only in (None, "size"):
        size_contrasts(args.results_root, args.out)
    if args.only in (None, "measured"):
        catalog_contrasts(args.results_root, args.out)


if __name__ == "__main__":
    main()
