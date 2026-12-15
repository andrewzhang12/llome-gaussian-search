# Reproducing the LLOME Gaussian search experiments

This archive contains the implementation, frozen search settings and trial records for Project 2. The [manuscript](manuscript/Report.pdf) describes the design, results and limitations. The original and wider editors run on CPU. The separate full-checkpoint Pythia pilot uses Apple GPU acceleration.

## Verify the main estimates without retraining

From the repository root, run the following commands with Python 3. They use only the standard library and leave the saved records intact.

```sh
python3 verify_files.py
python3 verify_results.py
```

The first command checks the files against the distributed checksum manifest. Run it before rebuilding any files. The second independently reads the saved post-initialization score vectors and trial logs. It checks 51 runs, including the nine wider-editor runs, and compares the recalculated results with the archived summaries and reported values. It also checks the TFBind8 replay trajectories and independent panel endpoints. The expected final line is `PASS - Main point estimates match the archived scores and summaries.`

| Report result | Source of the check |
|---|---|
| Table 2, mean largest-to-smallest variance ratios of 5.49 and 6.87 | Each run's `complete.json`, field `policy.condition_number` at the final selection in each of ten rounds. For diagonal covariance the condition number is the variance ratio. The corresponding `policy.covariance_trace` is 8. |
| Table 3, 50.8% higher mean score per evaluation | The ratio of the two group means, revised fixed divided by original fixed, minus one. The comparison uses seeds 501–506 and treats infeasible calls as zero. |
| Figure 4, sensitivity to editor size | The three matched seed pairs per policy, with the small-editor runs reused from the six-seed follow-up. |
| Figure 5, archived measurements | Twenty paired starts on the shared panel under two score rules, then eight paired starts on each of 12 independent panels. |

The commands below cover independent oracle rescoring, recomputing uncertainty intervals, and training fresh models.

## Run the executed walkthrough

[Open the notebook with its saved outputs](LLOME-Walkthrough.ipynb). It walks through a single update with three illustrative candidates, then reads the archived experiments. To run all cells in a fresh environment, open a terminal in the repository root and use the commands below. Only Python, Jupyter, NumPy, SciPy and Matplotlib are needed for the walkthrough.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab nbconvert ipykernel numpy scipy matplotlib
jupyter lab LLOME-Walkthrough.ipynb
```

To execute without opening JupyterLab, use the same environment and run the command below. It writes a separate copy under `reruns/`. Run the notebook from the directory containing `scaled/` and `replay/`.

```sh
mkdir -p reruns
jupyter nbconvert --to notebook --execute LLOME-Walkthrough.ipynb --output-dir reruns --output LLOME-Walkthrough.ipynb
```

## Reproduce the results

Regenerating the figure PDFs uses Matplotlib and a LaTeX installation that provides Latin Modern and the `type1cm` package, such as MacTeX or TeX Live. Each figure embeds its text fonts.

From an extracted `llome-project` directory, verify the original files before running programs that write results. The implementation was tested with Python 3.13.9 on macOS arm64. Install the dependencies once. Subsequent analysis, training of the two scratch editors, and figure generation run offline.

```sh
python3 verify_files.py
python3.13 -m venv .venv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pip install -r requirements.txt
python replay/check_estimates.py
python scaled/summary.py
python scaled/feasibility/compare_package.py
python scaled/size-study/audit_plain.py
python scaled/size-study/summarize_size.py
python make_figures.py . --out reproduced-plots
```

The first analysis prints paired effects and bootstrap intervals for the catalog study. The next four rebuild the synthetic summaries from per-run records and, for the size and ordinary-baseline checks, independently score each recorded query. The final command generates the empirical figures in the manuscript as vector PDFs. The archive also includes the scored records behind the figures. Run-specific diagnostic images in the experiment directories document the original analyses.

## Follow one experimental run

A run begins with the shared archive of 10,000 genetic search evaluations. The editor learns from improving pairs and produces 8,000 complete 32-symbol guesses across ten refinement stages per outer round. One ranking rule directs the intermediate revisions and selects 2,000 completed guesses for paid evaluation. The next outer round uses those newly scored examples to train the same editor further. Ten rounds bring the total to 30,000 charged evaluations. A fixed seed pairs the starting conditions and random-number streams. When two ranking rules select different candidates, their later training sets can diverge.

The **baseline** ranks using the editor’s likelihood. A **fixed Gaussian** updates the center of the distribution over ranking-control settings and keeps its spread fixed. The **learned Gaussian** also adapts the distribution of perturbations. The first three-way experiment selected its fixed and learned settings in development. The later feasibility-aware experiment holds its scalar settings and predictor constant in the fixed-versus-learned comparison. In that experiment, the predictor estimates whether each proposed transition pattern is feasible and estimates the likely fitness conditional on feasibility. It contributes to the ranking at each refinement stage and at the final selection. The paid benchmark still scores every selected guess.

To train one full baseline run in a fresh directory, use the command below. The seed-401 archived baseline reached 0.5625 at 30,000 evaluations. Under the tested local environment a fresh execution reproduced all 20,000 newly evaluated strings and their scores. Floating-point behavior can vary between machines and library versions.

```sh
python scaled/run.py --seeds 401 --methods baseline --threads 3 --out reruns/standard-401
```

To reconstruct the main comparisons, choose new output directories. Existing trajectories that already have a completion record are skipped.

```sh
# Original predictor and likelihood, fixed-Gaussian and learned-Gaussian policies.
python scaled/run.py --seeds 401 402 403 404 405 406 --methods baseline fixed learned --out reruns/original --threads 3

# Original fixed-Gaussian comparator on the second cohort of seeds.
python scaled/run.py --seeds 501 502 503 504 505 506 --methods fixed --out reruns/original-fixed --threads 3

# Small editor and feasibility-aware comparisons. Baseline uses likelihood alone.
python scaled/size-study/run_size.py --size small --seeds 501 502 503 504 505 506 --methods baseline fixed learned --out reruns/aware-small --threads 3

# Medium editor on the first three paired seeds, with the same three policies.
python scaled/size-study/run_size.py --size medium --seeds 501 502 503 --methods baseline fixed learned --out reruns/aware-medium --threads 3
```

The seed sets have different purposes. Seeds 401–406 provide six paired runs per policy in the original comparison. Seeds 501–506 compare the feasibility-aware policies and references. The size study uses only 501–503 and reuses small-model trajectories. The six small likelihood baselines follow the same policy. The supplemental 504–506 baselines used two CPU threads. Use `--threads 2` on those three baselines for the recorded setup. Timing differences include host load. The eight controls in the initial study are defined by `scaled/run.py` and its frozen projection. The feasibility-aware set is defined in `scaled/feasibility/proxy.py`.

## Evidence map

| Experiment or check | Inputs and per-trial records | Reproduction command or source |
|---|---|---|
| Released objective and genetic archive | `synthetic.py`, `vendor/holo_bench/`, `scaled/audit/ga_verification.json`, `scaled/audit/ga_30000.csv` | `python scaled/audit/full_ga.py` |
| Development and frozen control settings | `scaled/development/`, `scaled/search_choice.py`, `scaled/protocol.json`, `scaled/feasibility/lock.json`, `scaled/feasibility/protocol.json`, `scaled/size-study/protocol.json` | `scaled/search_dev.py`, `scaled/feasibility/study.py` |
| Original and feasibility-aware selection | `scaled/heldout/`, `scaled/feasibility/heldout/`, `scaled/reference-on-501/`, `scaled/size-study/small/` | Each `round-N.npz` holds 2,000 completed strings and their scores. `complete.json` holds the round history. |
| Editor width and paired endpoints | `scaled/size-study/endpoints.csv`, `paired_differences.csv`, `curves.csv`, `medium/`, `small/` | `python scaled/size-study/summarize_size.py` and `python scaled/size-study/check_replay.py` |
| Artificial and measured scores on a matched catalog | `replay/trajectory.csv`, `replay/synthetic_control_trajectory.csv`, `replay/archived_panels.npz` | `python replay/verify_replay.py --panels 0` |
| Measured scores on independent catalog panels | `scaled/catalog-check/endpoints.csv`, `locked-endpoints.csv`, `replay/archived_panels.npz` | `python replay/verify_replay.py` |
| Editor and loss comparisons with Chen et al. (2025) | `fidelity/pipeline_sft_f2.yaml`, `scaled/marge-check/`, `scaled/pythia-check/` | `python scaled/marge-check/verify_control.py --method baseline`. Repeat with `fixed` or `learned`. |

For an independent audit of every post-initialization query in the original and feasibility-aware six-seed experiments, run the three commands below. Together they check 720,000 records. Some of these same trajectories also appear in the size and paired-baseline summaries. The raw oracle assigns negative infinity to infeasible strings. The separate batch-mean statistic gives these a value of zero.

```sh
python scaled/audit/verify_heldout.py
python scaled/audit/verify_heldout.py --root scaled/feasibility
python scaled/audit/verify_heldout.py --root scaled/feasibility --reference-only
```

The supplementary novelty check isolates one exhausted candidate pool case. The archived engine can include repeated proposals when fewer than 2,000 previously unseen candidates are available. The alternative gives every available novel candidate priority in that case. Both pay for 2,000 evaluations per round. On medium fixed-Gaussian seed 502, this rule increased the number of distinct new strings from 16,160 to 19,544. Both versions reached a final best score of 0.5625. The following command reruns the variant and compares it to the archived original.

```sh
python scaled/size-study/novelty_check.py --threads 3 --out reruns/novelty
```

The early reduced-budget experiments and their code are included in `results/`, `experiment.py`, `model.py` and `fidelity/`. The manuscript’s primary estimates come from the full-budget `scaled/` runs.

## Sources and optional full-checkpoint pilot

The Chen et al. (2025) code and configuration are pinned at `c15ef89dba98193110eda2b000c9cd30a73f3fd3`. The local synthetic experiments use the released Ehrlich objective and genetic initialization. The two CPU editors are project implementations. The 2.8B-parameter checkpoint was separately tested with low-rank adapters on one generated pool. [Chen et al. (2025)](https://proceedings.mlr.press/v267/chen25bg.html) · [Pinned authors’ code](https://github.com/prescient-design/llome/tree/c15ef89dba98193110eda2b000c9cd30a73f3fd3)

The benchmark and genetic optimizer are derived from holo-bench commit `a58d03ed7edfadb56f88483b3444b8d8fede6a95`. MIT notices accompany the vendored source in `vendor/holo_bench/LICENSE`, `scaled/audit/LICENSE`, and the upstream configuration in `fidelity/LICENSE`. The unmodified 12 KB published wheel is included as an independent reference. The following command checks all 30,000 genetic proposals and scores against the wheel. [holo-bench release source](https://github.com/prescient-design/holo-bench/tree/a58d03ed7edfadb56f88483b3444b8d8fede6a95) · [Official wheel](https://pypi.org/project/pytorch-holo/0.0.1/)

```sh
python scaled/audit/verify_ga.py references/pytorch_holo-0.0.1-py3-none-any.whl
```

The offline catalog input contains projected features and the measurements used here. See the data documentation for sources, checksums, grouping, and optional instructions for downloading the original Design-Bench arrays. [Catalog provenance and reproduction](replay/DATA.md)

For the optional Pythia-2.8B probe, use an Apple MPS-enabled PyTorch setup with sufficient unified memory for FP32 execution. The measured pilot and its per-draw outcomes are already in `scaled/pythia-check/result.json` and `pool-result.json`. Reconstructing it requires a separate download of the 5.68 GB checkpoint. The probe verifies the file digest and writes its fitted adapters before the pool test runs. [Pinned EleutherAI model](https://huggingface.co/EleutherAI/pythia-2.8b/tree/2a259cdd96a4beb1cdf467512e3904197345f6a9)

```sh
python -m pip install 'transformers==4.57.6' 'tokenizers==0.22.2' 'safetensors==0.8.0'
hf download EleutherAI/pythia-2.8b config.json special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors --revision 2a259cdd96a4beb1cdf467512e3904197345f6a9 --local-dir scaled/pythia-check/checkpoint
python scaled/pythia-check/probe.py
python scaled/pythia-check/pool.py
```

## Project provenance

Andrew Zhang selected the research question and directed the comparisons. OpenAI Codex assisted with experimental design, implementation, execution, figure generation and manuscript drafting.

## Rebuild the manuscript

The [article source](manuscript/sources/Report.tex) loads four empirical PDFs and the [workflow diagram](manuscript/sources/workflow.tex). All five PDFs are bundled. To compile the article with the included figures, run the following from the repository root.

```sh
cd manuscript
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build sources/Report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build sources/Report.tex
```

To rebuild the workflow, use a LaTeX installation with TikZ and the standalone class. From the repository root, the commands below also refresh the high-resolution PNG copies embedded in the README using Poppler. The four data figures can first be regenerated with `python make_figures.py . --out manuscript/plots`.

```sh
cd manuscript
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build sources/workflow.tex
cp build/workflow.pdf plots/workflow.pdf
for figure in plots/*.pdf
do
    pdftoppm -singlefile -r 300 -png "$figure" "${figure%.pdf}"
done
```
