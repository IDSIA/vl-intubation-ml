"""One cross-validation job = (algorithm, domain, variable set): for every outer
fold, load the MICE-imputed train/test matrices, keep the columns of the variable
set, tune and fit the model, predict the test fold. For random forests the test
fold is also explained with SHAP (TreeExplainer), giving out-of-fold SHAP values.
"""
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import columns_for, kbest_for
from src.impute import load_fold, splits
from src.tuning import TunedModel


def _shap_class1(estimator, x, background=None):
    """Out-of-fold SHAP values of class 'difficult': TreeExplainer for the tree ensembles (RF: probability, GB: log-odds),
    LinearExplainer (log-odds) for the logistic regression, with the transformed training fold as background."""
    import shap
    from sklearn.linear_model import LogisticRegression

    if isinstance(estimator, LogisticRegression):
        return np.asarray(shap.LinearExplainer(estimator, np.asarray(background, dtype=float)).shap_values(np.asarray(x, dtype=float)))
    sv = shap.TreeExplainer(estimator).shap_values(np.asarray(x, dtype=float))
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def run_job(config_dir: Path, model: str, mask_name: str, serie: str, X, y, mask, groups, folds: int, seed: int, max_evals: int, do_shap: bool):
    warnings.filterwarnings("ignore")
    logging.getLogger("hyperopt").setLevel(logging.WARNING)
    out_pred = config_dir / "predictions" / f"predictions.{mask_name}.{model}.{serie}.tsv"
    out_par = config_dir / "predictions" / f"best_params.{mask_name}.{model}.{serie}.tsv"
    out_shap = config_dir / "shap" / f"shap.{mask_name}.{model}.{serie}.pkl"
    if out_pred.exists() and (not do_shap or out_shap.exists()):
        return pd.read_csv(out_pred, sep="\t")

    cols = columns_for(serie, groups)
    k = kbest_for(serie)
    other = groups["parameters"]
    xm, ym, sp = splits(X, y, mask, folds, seed)

    preds, params = [], []
    shap_vals = np.zeros((len(xm), len(cols))) if do_shap else None
    x_imp = pd.DataFrame(np.nan, index=range(len(xm)), columns=cols) if do_shap else None
    selected = pd.Series(0, index=cols, dtype=int)

    for i, (tr, ts) in enumerate(sp):
        tr_i, ts_i = load_fold(config_dir, mask_name, i)
        assert list(tr_i.columns) == list(xm.columns) and len(tr_i) + len(ts_i) == len(xm), "imputation cache built on other columns / records"
        x_tr, x_ts = tr_i[cols], ts_i[cols]
        y_tr, y_ts = ym.iloc[tr], ym.iloc[ts]
        tm = TunedModel(model, other, k, seed + i, max_evals).fit(x_tr, y_tr)
        p = tm.predict_proba(x_ts)[:, 1]
        preds.append(pd.DataFrame({"fold": i, "idx": ts, "y_trues": y_ts.values, "y_probs_1": p}))
        params.append({"fold": i, "best_params": json.dumps(tm.best_params_), "inner_ap": tm.best_score_, "n_features": len(tm.selected_features())})
        selected[tm.selected_features()] += 1
        if do_shap:
            xt = tm.transform(x_ts)
            sv = _shap_class1(tm.estimator, xt, background=tm.transform(x_tr))
            col_idx = [cols.index(c) for c in xt.columns]
            shap_vals[np.ix_(ts, col_idx)] = sv
            x_imp.iloc[ts] = x_ts.values

    df = pd.concat(preds, axis=0)
    df["model"], df["mask_name"], df["serie_name"], df["k"] = model, mask_name, serie, k
    df.to_csv(out_pred, sep="\t", index=False)
    dp = pd.DataFrame(params)
    dp["model"], dp["mask_name"], dp["serie_name"] = model, mask_name, serie
    dp.to_csv(out_par, sep="\t", index=False)
    if do_shap:
        pd.to_pickle({"columns": cols, "shap": shap_vals, "x": x_imp, "y": ym.values, "folds_selected": selected}, out_shap)
    return df


def trivial_predictions(config_dir: Path, mask_name: str, X, y, mask, groups, folds: int, seed: int) -> pd.DataFrame:
    """Benchmarks without training: ranking by POGO (1 - POGO, imputed per fold) and by the number of HEAVEN criteria."""
    xm, ym, sp = splits(X, y, mask, folds, seed)
    rows = []
    for i, (tr, ts) in enumerate(sp):
        _, ts_i = load_fold(config_dir, mask_name, i)
        pogo = 1.0 - ts_i[groups["pogo"][0]].values
        count = ts_i[groups["heaven"]].sum(axis=1).values / max(len(groups["heaven"]), 1)
        for name, score in [("POGO score (ranking)", pogo), ("HEAVEN count (ranking)", count)]:
            rows.append(pd.DataFrame({"fold": i, "idx": ts, "y_trues": ym.iloc[ts].values, "y_probs_1": score, "model": "trivial", "mask_name": mask_name, "serie_name": name, "k": 0}))
    return pd.concat(rows, axis=0)
