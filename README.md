# Gaussian search in LLOME

[Manuscript (PDF)](manuscript/Report.pdf) · [Figures](manuscript/plots/) · [Reproduction guide](REPRODUCE.md)

This repository tests whether learning the spread of a Gaussian search distribution helps a language-model editor find better candidates under a fixed evaluation budget. The experiments use the released Ehrlich puzzle from Chen et al. (2025) and a separate lookup experiment on archived TFBind8 measurements. [Chen et al. (2025)](https://proceedings.mlr.press/v267/chen25bg.html)

## Follow one result

The fixed Gaussian policy with feasibility-aware ranking spent **90.87%** of its 20,000 post-initialization calls on feasible strings, compared with **75.55%** for the original fixed Gaussian. Both used the same six run seeds and true evaluation budget. In the [paired result file](scaled/feasibility/paired-package.json), open `method_means` and compare the `feasible` field for `feasibility-fixed` and `original-fixed`.

1. The [editor](scaled/editor.py) generates completed 32-symbol revisions. The [experiment driver](scaled/run.py) advances one child per family through ten refinement stages.
2. The [feasibility predictor](scaled/feasibility/proxy.py) estimates validity and fitness from previous labels. The [ranking policy](scaled/feasibility/driver.py) passes these estimates to the [Gaussian search](scaled/search_policy.py), which fits eight weights for selecting candidates.
3. The driver queries the [benchmark](synthetic.py) on 2,000 candidates in each outer round and records their true scores. Compare one seed's [original fixed run](scaled/reference-on-501/501-fixed/) with the [feasibility-aware fixed run](scaled/feasibility/heldout/501-fixed/). Each `round-N.npz` contains the selected strings and labels. `complete.json` holds the round summaries.
4. The [paired-analysis script](scaled/feasibility/compare_package.py) combines the six matched pairs. After installing the pinned dependencies, run `python scaled/feasibility/compare_package.py` from the repository root to rebuild the result.

## Repository map

| Question or task | Start here |
|---|---|
| Read the study or inspect its figures | [Manuscript](manuscript/Report.pdf), [editable LaTeX](manuscript/sources/Report.tex), [figure PDFs](manuscript/plots/) |
| Reproduce an individual result or train one CPU run | [Setup, commands and data provenance](REPRODUCE.md) |
| Compare the ordinary, fixed and learned search rules | [Search implementation](scaled/search_policy.py), [primary run protocol](scaled/protocol.json), [per-seed endpoints](scaled/heldout/endpoints.csv) |
| Compare the small and wider editors | [Size study and rerun instructions](scaled/size-study/README.md), [paired changes](scaled/size-study/paired_differences.csv) |
| Compare artificial and measured scores on archived records | [Catalog provenance](replay/DATA.md), [catalog estimates](replay/check_estimates.py), [new-panel confirmation](scaled/catalog-check/) |
| Audit the true evaluations and inspect model-fidelity tests | [Evaluation audits](scaled/audit/), [MargE check](scaled/marge-check/), [Pythia pilot](scaled/pythia-check/) |
| Regenerate the published figures | [Figure code](make_figures.py), [Python dependencies](requirements.txt) |
| Trace benchmark and pilot materials | [Vendored benchmark code](vendor/), [reference wheel](references/), [released configuration](fidelity/), [earlier pilot results](results/) |

Run `python3 verify_files.py` immediately after extraction to verify the complete snapshot against `SHA256SUMS`. The two principal editors run on CPU. The 2.8B checkpoint is an optional download for a separate GPU pilot.

Andrew Zhang selected the research question and directed the comparisons. OpenAI Codex assisted with experimental design, implementation, execution, figure generation and manuscript drafting.
