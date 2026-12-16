# Adaptive Gaussian search for candidate selection in LLOME

**Solo class project for IEOR 6617** · Machine Learning and High-Dimensional Data Analysis · Fall 2026

This repository contains the report, code, and results for Project 2, a course assignment on black-box optimization in LLOME.

[Read the report](manuscript/Report.pdf) · [Open the executed notebook](LLOME-Walkthrough.ipynb) · [Reproduce the experiments](REPRODUCE.md)

We tested whether learning **how far to explore each of eight ranking weights** helps a language model find better edits under a budget of 30,000 evaluations. The learned Gaussian changed how it explored, but neither six-seed comparison showed a reliable improvement in the best score found. **Feasibility-aware ranking raised the mean score per evaluation by 50.8%** with the Gaussian covariance held fixed.

You can find each required step in the following sections of the [report](manuscript/Report.pdf).

| Project objective | Where to look | Implementation and evidence |
|---|---|---|
| Revisit the LLOME refinement loop on Ehrlich f₂ | §2.1 and §3.1, pp. 2 and 4. Figure 1 and Table 1 identify the workflow and replication scope. | [Editor](scaled/editor.py) · [Refinement loop](scaled/run.py) · [Benchmark](synthetic.py) |
| Implement Gaussian smoothing and Monte Carlo ascent | §2.2, p. 3. Equation 2 implements the paired estimator for Eqs. 9–10 in the assignment. | [Search algorithm](scaled/search_policy.py) · [Frozen settings](scaled/search_choice.py) |
| Learn the search distribution and test it against fixed search | §2.3 and §4.1, pp. 3 and 5. Equation 3 defines the update. Table 2 checks the resulting variances and best scores. | [Executed example](LLOME-Walkthrough.ipynb) · [Per-seed outcomes](scaled/heldout/endpoints.csv) |
| Evaluate the method on a molecular dataset from Chen et al. (bonus) | §5.2 and Appendix A.3, pp. 7 and 9. Figure 5 compares artificial and measured TFBind8 scores. | [Data provenance](replay/DATA.md) · [Independent panels](scaled/catalog-check/locked-summary.json) |

## Check the results

The [notebook](LLOME-Walkthrough.ipynb) contains six saved tables and two plots. It starts with three candidate edits, shows how one update changes their selection probabilities, and then reads the archived experiments.

From the repository root, run the following command with Python 3. It needs only the standard library.

```sh
python3 verify_results.py
```

The [numerical check](verify_results.py) reads 1,020,000 saved post-initialization scores from 51 runs, checks the budgets and Gaussian diagnostics, and compares recalculated estimates with the reported results. It also checks the matched catalog experiment and the 12-panel replication. A successful run ends with `PASS - Main point estimates match the archived scores and summaries.` For direct rescoring, uncertainty intervals, or full retraining, use the [reproduction guide](REPRODUCE.md).

## How the search works

![Training and selection workflow showing the three alternative ranking methods, ten refinement stages and 2,000 true evaluations per round](manuscript/plots/workflow.png)

Each run uses one policy. The editor proposes 800 completed strings per stage. The ranking rule chooses a child from each family to refine, then assigns weights for drawing 2,000 candidates from the combined pool. The Gaussian policies fit their ranking weights using predicted scores. Only the selected batch receives true scores. Those scores supply training examples for the next round.

## Results at a fixed budget

**1. Learning the variances changed exploration.** The ratio of the largest to the smallest variance averaged 5.49 under the original predictor and 6.87 under the revised predictor, compared with 1.00 for fixed search. The total variance stayed constant. Each ratio summarizes the final selection fit in ten rounds across six seeds. The best-score comparisons use six paired runs per predictor.

| Predictor | Fixed best | Learned best | Learned minus fixed, 95% paired interval |
|---|---:|---:|---:|
| Original, seeds 401–406 | 0.5710 | 0.5391 | −0.0319 [−0.2188, +0.1289] |
| Feasibility-aware, seeds 501–506 | 0.6875 | 0.5781 | −0.1094 [−0.2266, +0.0313] |

![Original comparison of likelihood, fixed Gaussian and learned Gaussian ranking on six paired seeds](manuscript/plots/trajectory-original.png)

**2. Feasibility-aware ranking improved the typical evaluation.** Holding covariance fixed, we changed the predictor, the ranking features and the center step together. The estimates below compare those two fixed policies on the same six follow-up seeds. [Paired results](scaled/feasibility/paired-package.json) · [Predictor](scaled/feasibility/proxy.py) · [Analysis code](scaled/feasibility/compare_package.py)

| Outcome | Original fixed | Feasibility-aware fixed | Change |
|---|---:|---:|---:|
| Feasible evaluations | 75.55% | 90.87% | +15.32 percentage points |
| Mean score per call | 0.2214 | 0.3338 | +50.8% |
| Mean best score found | 0.6432 | 0.6875 | +6.9% |

The first two outcomes improved on all six seeds. For the best score, the revised policy won three times, tied twice and lost once. The 95% interval for its absolute gain was −0.0938 to +0.1484. Infeasible strings count as zero in the per-call average.

![Best scores through 30,000 evaluations for four policies using the same six follow-up seeds](manuscript/plots/trajectory-feasibility.png)

**3. The benefit depended on the setting.** Increasing the editor from 227,904 to 898,176 parameters gave one win, one tie and one loss per policy across three paired seeds. On 12 independent panels of archived TFBind8 measurements, fixed search gained 0.00690 over the catalog baseline. Learning the variances added 0.00039, with a 95% interval spanning zero.

<details>
<summary>View the model-size and TFBind8 figures</summary>

[Model-size experiment](scaled/size-study/README.md) · [Paired differences](scaled/size-study/paired_differences.csv)

![Change in best score for the wider editor relative to the small editor, by seed and policy](manuscript/plots/editor-size.png)

[Measured-data replay](replay/DATA.md) · [Panel-level estimates](scaled/catalog-check/locked-endpoints.csv)

![Paired differences and 95 percent intervals for artificial and measured labels at 120 lookups](manuscript/plots/archived-score-comparison.png)

</details>

## Repository guide

| Task | Start here |
|---|---|
| Trace the published comparison | [Configuration](scaled/protocol.json) · [Original results](scaled/heldout/summary.json) · [Follow-up results](scaled/size-study/plain-comparison.json) |
| Inspect a single seed | [Original fixed](scaled/reference-on-501/501-fixed/) · [Feasibility-aware fixed](scaled/feasibility/heldout/501-fixed/) |
| Check initialization and supplementary experiments | [Genetic archive](scaled/audit/) · [MargE](scaled/marge-check/) · [Pythia pilot](scaled/pythia-check/) |
| Rebuild the report | [LaTeX](manuscript/sources/Report.tex) · [Workflow source](manuscript/sources/workflow.tex) · [Plot generator](make_figures.py) · [Instructions](REPRODUCE.md) |

Each run's `complete.json` contains the round history. Each `round-N.npz` holds the selected strings and true scores. The full-budget study lives under `scaled/`. The early pilot is documented separately in the [reproduction guide](REPRODUCE.md).

Andrew Zhang selected the research question and directed the comparisons. OpenAI Codex assisted with experimental design, implementation, execution, figure generation and manuscript drafting.
