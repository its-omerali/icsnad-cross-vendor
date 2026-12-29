# icsnad-cross-vendor

Code and result files for the paper

> O. Ali, A. Bani Ahmad and M. K. Ishak, "Cross-Vendor and Cross-Plant
> Transferability of Flow-Level Attack Detectors in Industrial Control
> Systems", submitted to the 5th International Conference on Communication
> Networks and Machine Learning (CNML 2027).

The study trains eight flow-level attack detectors on the traffic of two
controller vendors of the ICS-NAD corpus and tests them on the third vendor
(leave-one-vendor-out). Holding out Siemens or Schneider changes the vendor and
protocol within one sewage treatment plant; holding out ABB also changes the
plant. The repository contains everything needed to rebuild the tables and
figures of the paper from the ICS-NAD CSV files, and the result files of the
runs reported in the paper, so that every number can be checked without
retraining.

## Contents

```
src/icsnad/
    data.py             catalogue of the ICS-NAD CSV files, label normalisation,
                        attack categories, leave-one-vendor-out split
    ae.py               dense autoencoder detector (scikit-learn)
    ft_transformer.py   FT-Transformer with statistic-family embeddings (PyTorch)
scripts/icsnad/
    run_benchmark.py        seven baselines, five seeds, one rotation per call;
                            also builds the cached splits in data/icsnad_cache/
    run_fttransformer.py    FT-Transformer, three seeds, one rotation per call
    run_optsweep_full.py    solver and learning-rate sweep (MLP, AE) and
                            grid-versus-random search (random forest)
    run_leakage.py          single shuffled-label run with a smaller forest
    permutation_null.py     shuffled-label audit with 20 permutations and two
                            random-score null distributions
    permutation_block.py    scores of the shifted benign block in permuted forests
    duplicate_analysis.py   repeated and label-conflicting vectors, AP on
                            distinct vectors
    shift_analysis.py       distance between test and training flows
    run_interpretability.py tree-SHAP, kernel-SHAP and LIME
    ft_attention_full.py    [CLS] attention of the FT-Transformer
    measure_cost.py         training time, latency and model size on one machine
    verify_claims.py        recomputes the numbers quoted in the paper
    tables_revision.py      LaTeX tables (Tables 1 to 5)
    make_figures_revision.py              figures (PDF and 600 dpi PNG)
results/icsnad/            result files of the runs reported in the paper
tests/                     unit tests for the loader and the vector analysis
reproduce.sh               runs the whole pipeline in order
```

## Requirements

Python 3.13 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

PyTorch is only needed for the FT-Transformer scripts, and SHAP and LIME only
for `run_interpretability.py`. Every script limits the numerical libraries to
one CPU thread where timing or determinism matters.

## Data

ICS-NAD is published by Zhou et al. (Scientific Data, 2026,
doi:10.1038/s41597-026-06738-x) on Science Data Bank
(doi:10.57760/sciencedb.25938). Only the labelled flow CSV files are needed,
not the packet captures. Place them in one folder per vendor:

```
data/ics_nad/Dataset/ABB/*.csv
data/ics_nad/Dataset/Schneider/*.csv
data/ics_nad/Dataset/Siemens/*.csv
```

`src/icsnad/data.py` lists the files that are skipped (five files without a
label column and nine "(1)" copies) and leaves out captures of 100 MiB or more.
In the release used in the paper these are seven flood captures of 1.5 to
1.6 GiB each. The remaining 41 files contain 191,121 flows.

The data are not redistributed here. Run `run_benchmark.py` once per rotation
to build the cached splits in `data/icsnad_cache/`; all other scripts read
these caches.

## Reproducing the results

From the repository root:

```
bash reproduce.sh
```

or step by step:

```
export PYTHONPATH=.
for v in ABB Schneider Siemens; do
    python -m scripts.icsnad.run_benchmark --rotation $v        # Table 2, baselines
    python -m scripts.icsnad.run_fttransformer --rotation $v    # Table 2, FT-Transformer
    python -m scripts.icsnad.run_optsweep_full --rotation $v    # Figures 6 and 7
done
python -m scripts.icsnad.run_leakage              # single permutation, Section V-D
for v in ABB Schneider Siemens; do
    python -m scripts.icsnad.permutation_null --rotation $v     # Figure 3
done
python -m scripts.icsnad.duplicate_analysis      # Tables 3 and 4, Figure 4
python -m scripts.icsnad.shift_analysis          # Section V-C
python -m scripts.icsnad.permutation_block       # Section V-D
python -m scripts.icsnad.run_interpretability    # Figures 9 and 10
python -m scripts.icsnad.ft_attention_full       # Figure 8
python -m scripts.icsnad.measure_cost            # Table 5
python -m scripts.icsnad.verify_claims           # results/icsnad/claims.json
python -m scripts.icsnad.tables_revision --out results/tables
python -m scripts.icsnad.make_figures_revision   # all figures, in results/figures/
```

`verify_claims.py`, `tables_revision.py` and `make_figures_revision.py` need
only the result files in `results/icsnad/` and the cached splits in
`data/icsnad_cache/`. They retrain nothing, so the tables and figures can be
rebuilt in a few minutes once `run_benchmark.py` has written the caches.

Approximate run times on two cores of an Intel Xeon processor at 2.10 GHz:
baselines 15 to 30 minutes per rotation, FT-Transformer 10 to 15 minutes per
seed and rotation, optimiser and tuner study about 90 minutes for the three
rotations, permutation audit 10 to 15 minutes per rotation.

## Determinism

Every script fixes its seeds, and the scripts that train neural networks or
measure time limit the numerical libraries to one CPU thread. On a given
machine the runs are repeatable. Other CPUs or library versions can change
floating-point results and, through them, the trained models: a rerun of the
seed-0 baselines on the ABB-held-out rotation with the versions in
`requirements.txt` gave the stored test AP of logistic regression to six
decimals and differed by less than 1e-4 for random forest and XGBoost and by
0.0015 for LightGBM. The FT-Transformer is more sensitive: retraining on a
second machine changed the test AP of one of its nine runs by 0.028 (Siemens
held out, seed 2). The validation and test scores of the nine runs reported in
the paper are therefore included in `results/icsnad/ft_scores/`. All numbers in the paper are computed from the
stored score files.

## Result files

`results/icsnad/` holds the outputs of the runs reported in the paper:
per-rotation results of the baselines (`rotation_<vendor>.json`) and of the
FT-Transformer (`ft_rotation_<vendor>.json`), seed-0 test scores of every
detector (`scores_<vendor>_<detector>_seed0.npz`), the validation and test
scores of the three FT-Transformer seeds (`ft_scores/`), the optimiser and
tuner study (`optsweep_full/`), the explanation and cost results, and the
analyses of repeated vectors, distribution shift and null distributions (`revision/`). `claims.json` collects
the numbers quoted in the paper.

## Licence

MIT, see `LICENSE`. ICS-NAD itself is distributed by its authors under their
own terms.
