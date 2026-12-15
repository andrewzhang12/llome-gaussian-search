# Measured data and the matched synthetic control

TFBind8 supplies normalized historical binding measurements for the SIX6_REF_R1 condition. Design-Bench derived its benchmark from the protein-binding microarray observations of Barrera et al. The LLOME authors used the task in their comparison of genetic algorithms. This experiment retrieves already measured records from a fixed panel. [Barrera et al.](https://doi.org/10.1126/science.aad2257) · [Design-Bench](https://proceedings.mlr.press/v162/trabucco22a.html) · [LLOME paper](https://arxiv.org/abs/2410.22296)

The distributed input `archived_panels.npz` contains only the projected descriptors and score of each experimental row. Each panel holds 2,048 rows with 12 numeric descriptors per row. The original panel is paired with either recorded scores or a separate artificial score computed by `synthetic_scores`. Twelve additional, disjoint panels using recorded scores support the transfer check. All draws and projections use fixed seeds and ignore scores when building the panels. At selection time each policy sees the scores of previously revealed rows only.

Run the following in the project directory to repeat the archived experiments. Use `--panels 0` to check only the original two-rule comparison.

```sh
python replay/verify_replay.py
```

To rebuild the panels from the original public arrays, run the following in an extracted working copy. The pinned revision is `79006c5105c6d0da75b2d9b599f31a5e74136778`. Both retrieval and preprocessing verify SHA-256 against the digests in `replay/replay.py`. The original files are about 2.4 MB together. [Pinned array source](https://huggingface.co/datasets/beckhamc/design_bench_data/tree/79006c5105c6d0da75b2d9b599f31a5e74136778/tf_bind_8-SIX6_REF_R1) · [Original data deposit](https://thebrain.bwh.harvard.edu/uniprobe/downloads.php)

```sh
python replay/fetch_sources.py
python replay/prepare_inputs.py
python replay/replay.py
python scaled/catalog-check/confirm.py
python scaled/catalog-check/test_locked_policy.py
```

The first two replay CSV files record all seven observations per seed and policy, starting at the initial 48 reveals. The additional-panel CSV files in `scaled/catalog-check/` hold one endpoint per trial or one endpoint per policy per trial. The confidence intervals there resample panels and preserve all eight paired starts on each sampled panel. Source data retain their upstream terms.
