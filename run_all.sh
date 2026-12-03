#!/bin/bash
# Full pipeline of the paper, from the REDCap export (not public) to the tables and figures.
# Outputs: output/<configuration>/ (tables) and figures/ (figures). Python environment: see the versions in the supplement (item 18f).
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
RAW=data/HEAVENStudy-SUPSIOct26_DATA_2026-10-13_1230_raw.csv
CONFIGS="adult_vl_noblade adult_vl_choices adult_mac"   # main analysis; Table S5; Table S6

$PY -m src.prepare_features $RAW data/HEAVEN_2026

export OMP_NUM_THREADS=1
for c in $CONFIGS; do $PY -m src.run_cv --config $c --jobs 20 --impute_jobs 7; done

export OMP_NUM_THREADS=8
for c in $CONFIGS; do $PY -m src.report --config $c; done
$PY -m src.extra_tables --config adult_vl_noblade
$PY -m src.additional_analyses
$PY -m src.export_figures figures
