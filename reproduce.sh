#!/usr/bin/env bash
# Rebuild every result, table and figure of the paper from the ICS-NAD CSV files.
# Please ensure that you run this script with admin privileges, as some of the scripts require access to system resources.
set -euo pipefail
export PYTHONPATH=.
for v in ABB Schneider Siemens; do
    python -m scripts.icsnad.run_benchmark --rotation "$v"
    python -m scripts.icsnad.run_fttransformer --rotation "$v"
    python -m scripts.icsnad.run_optsweep_full --rotation "$v"
    python -m scripts.icsnad.permutation_null --rotation "$v" --permutations 20
done
python -m scripts.icsnad.run_leakage
python -m scripts.icsnad.duplicate_analysis
python -m scripts.icsnad.shift_analysis
python -m scripts.icsnad.permutation_block
python -m scripts.icsnad.run_interpretability
python -m scripts.icsnad.ft_attention_full
python -m scripts.icsnad.measure_cost
python -m scripts.icsnad.verify_claims
python -m scripts.icsnad.tables_revision --out results/tables
python -m scripts.icsnad.make_figures_revision
