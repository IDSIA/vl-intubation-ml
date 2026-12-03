"""Per-fold multiple-imputation-by-chained-equations with miceforest (as in SPEARHEAD):
the kernel is fitted on the training fold only and applied to the test fold.
One imputation per (domain, outer fold) on the full feature matrix, cached on disk
and shared by all variable sets and both algorithms.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

MICE_ITERATIONS = 30


def fold_paths(config_dir: Path, mask_name: str, fold: int):
    d = config_dir / "imputed"
    return d / f"{mask_name}.fold{fold:02d}.train.pkl", d / f"{mask_name}.fold{fold:02d}.test.pkl"


def impute_fold(X_tr: pd.DataFrame, X_ts: pd.DataFrame, seed: int, iterations: int = MICE_ITERATIONS):
    import miceforest as mf

    warnings.filterwarnings("ignore")
    # miceforest needs at least two distinct observed values in every column with NA
    const = [c for c in X_tr.columns if X_tr[c].isna().any() and X_tr[c].dropna().nunique() < 2]
    fill = {c: float(X_tr[c].dropna().iloc[0]) if X_tr[c].notna().any() else 0.0 for c in const}
    X_tr, X_ts = X_tr.fillna(fill), X_ts.fillna(fill)
    if not X_tr.isna().any().any():
        return X_tr, X_ts
    kernel = mf.ImputationKernel(X_tr.reset_index(drop=True).copy(), num_datasets=1, random_state=seed)
    kernel.mice(iterations=iterations)
    tr_i = kernel.complete_data(dataset=0)
    ts_i = kernel.impute_new_data(X_ts.reset_index(drop=True).copy()).complete_data(dataset=0)
    tr_i.index, ts_i.index = X_tr.index, X_ts.index
    # a column with no missing value in the training fold is not modelled by the kernel: if the test fold has a
    # missing value there, fall back to the training median of that column
    if ts_i.isna().any().any():
        ts_i = ts_i.fillna(tr_i.median())
    if tr_i.isna().any().any():
        tr_i = tr_i.fillna(tr_i.median())
    assert not tr_i.isna().any().any() and not ts_i.isna().any().any()
    return tr_i, ts_i


def splits(X: pd.DataFrame, y: pd.Series, mask: pd.Series, folds: int, seed: int):
    """Outer stratified folds of the records of one domain; indices refer to the positions within the domain."""
    xm, ym = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
    kf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return xm, ym, list(kf.split(xm, ym))


def impute_and_cache(config_dir: Path, X: pd.DataFrame, y: pd.Series, mask: pd.Series, mask_name: str, folds: int, seed: int, iterations: int):
    """Worker: imputes every outer fold of one domain (skipping the ones already cached)."""
    xm, ym, sp = splits(X, y, mask, folds, seed)
    os.makedirs(config_dir / "imputed", exist_ok=True)
    for i, (tr, ts) in enumerate(sp):
        p_tr, p_ts = fold_paths(config_dir, mask_name, i)
        if cache_valid(config_dir, mask_name, i, xm.columns, len(xm)):
            continue
        tr_i, ts_i = impute_fold(xm.iloc[tr], xm.iloc[ts], seed + i, iterations)
        tr_i.to_pickle(p_tr)
        ts_i.to_pickle(p_ts)
    return mask_name


def cache_valid(config_dir: Path, mask_name: str, fold: int, columns, n_records: int | None = None) -> bool:
    """A cached fold is reused only if it was imputed on exactly the current predictor columns and records."""
    p_tr, p_ts = fold_paths(config_dir, mask_name, fold)
    if not (p_tr.exists() and p_ts.exists()):
        return False
    tr, ts = pd.read_pickle(p_tr), pd.read_pickle(p_ts)
    return list(tr.columns) == list(columns) and (n_records is None or len(tr) + len(ts) == n_records)


def load_fold(config_dir: Path, mask_name: str, fold: int):
    p_tr, p_ts = fold_paths(config_dir, mask_name, fold)
    return pd.read_pickle(p_tr), pd.read_pickle(p_ts)
