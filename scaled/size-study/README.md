# Does a wider editor improve search?

A paired model-size experiment on the published abstract Ehrlich f₂ instance. The primary measurement is the highest true score reached by the end of the 30,000-call budget. The design in `protocol.json` was selected before measuring the medium editor. Seeds 501–503 are the first three seeds of the prior six-seed small-editor comparison.

## What changes

| Quantity | Small | Medium |
|---|---:|---:|
| Trainable parameters | 227,904 | 898,176 |
| Transformer blocks | 2 | 2 |
| Hidden width | 96 | 192 |
| Attention heads | 4 | 8 |
| Dimensions per head | 24 | 24 |
| Feed-forward width | 256 | 512 |
| Optimizer updates per round | 96 | 96 |
| Examples per update | 32 | 32 |

Both models start from random weights. They use rotary positions, causal attention, gated feed-forward layers, RMS normalization, and a fixed bias toward copying the parent token. The larger network increases the number of weights 3.94-fold. Equal optimizer updates and equal batch size mean equal numbers of labeled pair presentations. Since each arm trains on its own previous evaluations after the first round, its training examples may differ. The project tests how the complete loop responds to a change in editor size.

Each trajectory starts with the same 10,000 logged genetic-algorithm trials and makes 2,000 true objective calls in each of ten rounds. In every round the editor starts 80 refinement chains, samples ten children per parent and continues for ten stages. All arms therefore generate 8,000 complete strings per round before choosing the batch of 2,000. The baseline uses the editor likelihood for ranking. The other two arms use the same feasibility-aware ranking procedure. One keeps the Gaussian isotropic. The other learns its diagonal variances. Both update their Gaussian center. The ranker participates in selecting the next parents as well as the final evaluation batch.

The learning rate and number of updates are shared across model sizes. Results therefore apply to this common training schedule. The same random seed identifies corresponding size and policy runs. The initial genetic data are identical for all. Widening the editor changes the dimensions of its initial random weights. A seed labels a matched trial and does not imply identical generated strings across architectures.

## Findings

Mean results across the three paired seeds follow. The final score column records the best true score discovered in each run, then averages those three values. Mean batch score and feasible fraction count all charged post-start queries.

| Policy | Size | Final score | Mean batch score | Feasible | Distinct new strings | Seconds per run |
|---|---|---:|---:|---:|---:|---:|
| Likelihood only | small | 0.6250 | 0.1960 | 71.2% | 20,000 | 99 |
| Likelihood only | medium | 0.6250 | 0.2455 | 75.8% | 20,000 | 188 |
| Fixed Gaussian | small | 0.6250 | 0.3038 | 90.7% | 20,000 | 102 |
| Fixed Gaussian | medium | 0.7083 | 0.3422 | 91.9% | 18,720 | 205 |
| Learned Gaussian | small | 0.5312 | 0.3047 | 92.0% | 20,000 | 99 |
| Learned Gaussian | medium | 0.4688 | 0.3109 | 93.8% | 18,066 | 199 |

The wider fixed Gaussian found the known optimum of 1.0 once. In the other two paired runs, it tied once and scored lower once. The wider learned Gaussian had a lower mean endpoint than its small counterpart. Model width had mixed effects under equal training updates and true scoring budgets.

Two wider Gaussian runs spent many of their 20,000 post-start slots on repeated strings. Fixed seed 502 used 3,840 repeats and learned seed 501 used 5,802. For those two runs, counting each newly discovered string once lowers mean score from 0.324 to 0.267 and from 0.249 to 0.207, respectively. Repeatedly evaluating a good string counts toward budget and raises the charged mean without producing another discovery.

On a separate three-thread CPU timing check, 12 training updates took 0.23 s with the small editor and 0.41 s with the wider editor. Generating 768 complete 32-symbol strings took 0.30 s and 0.57 s, respectively. These are medians of three timed repeats following warm-up. `time_size.py` and `cpu-timing.json` contain the timing procedure and individual observations.

All 360,000 charged post-start scores in the size study matched a fresh evaluation of the saved strings. The first-round replay check reproduced all 2,000 selected strings exactly for both tested model sizes.

## Reproduce

Run these commands from the project code root in an environment with Python 3.13.9, NumPy 2.3.3, SciPy 1.16.2, scikit-learn 1.7.2 and PyTorch 2.15.0. Measured runs used the Apple M3 Max CPU, three PyTorch threads per process, and one BLAS thread. Separate CPU processes handled different seeds. A study run costs 80,000 complete 32-symbol proposals and 960 minibatch updates after the genetic start.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scaled/size-study/run_size.py --size small --methods baseline --seeds 501 502 503
python scaled/size-study/run_size.py --size medium --methods fixed learned baseline --seeds 501 502 503
python scaled/size-study/check_replay.py
python scaled/size-study/summarize_size.py
```

The runner reuses completed directories. The following command trains one seed in a fresh directory. `python scaled/size-study/run_size.py --size medium --methods fixed --seeds 501 --out ./rerun-medium`. The small fixed and learned controls are the existing runs in `scaled/feasibility/heldout/`. To regenerate them with the same three-thread setup, pass `--size small --methods fixed learned --seeds 501 502 503` to the size runner with a fresh output path. Additional small ordinary-baseline seeds 504–506 support the separate six-seed policy comparison.

`medium.py` widens the network and inherits the small editor's training, cached autoregressive decoding and likelihood implementation. `check_replay.py` retrains and regenerates the first 2,000 paid strings for one seed of each model and checks exact identity with the saved strings and scores. `summarize_size.py` verifies the locked original source digests, re-evaluates all 360,000 post-initialization queries and checks the training pair counts and fallbacks from saved labels. Rebuild the data and figure with `python scaled/size-study/summarize_size.py` followed by `python scaled/size-study/plot_size.py`.

| File | Contents |
|---|---|
| `summary.json` | Parameter counts, verification totals and mean results by policy and size |
| `endpoints.csv` | Each seed, size and policy with its terminal best score, feasible fraction, normalized area, batch mean, timing and distinct encounters |
| `paired_differences.csv` | Medium score minus small score within seed and policy |
| `curves.csv` | Incumbent best score, unseen candidates available and repeats at each checkpoint |
| `unique_queries.csv` | Distinct new queries, repeat counts, fallback training rounds and means counting each new string only once |
| `size-pairs.pdf`, `size-pairs.png` | Paired changes in the terminal score for the three seeds |
| `small/`, `medium/` | Per-run metadata and compressed paid-query arrays of complete strings and true scores |
| `replay.json` | Exact first-round replay checks |

For the area statistic, we integrate the best observed score by trapezoids between round endpoints from 10,000 to 30,000 calls and divide by 20,000. Feasibility and batch mean count all 20,000 charged post-start trials, including any repeated designs. The batch mean uses zero for infeasible proposals, which have raw task score negative infinity. Elapsed time sums each round's training, generation, ranking and scoring time. Different runs overlapped on the Mac, so these timings describe observed throughput. When fewer than 2,000 distinct unseen strings are available for final ranking, the candidate pool admits repeated strings. Repeats can then win slots even while some distinct candidates go unselected. The audit keeps each string’s first new appearance to compute a second set of means. If a batch supplies no improving training pairs, the training code falls back to identity pairs among feasible inputs. The audit records any round where all training pairs are identity copies. All 18 size-comparison trajectories use the same puzzle and genetic start. Three stochastic repeats per cell support descriptive comparisons only.
