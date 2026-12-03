"""Performance metrics on pooled out-of-fold predictions, percentile bootstrap
over records (as in SPEARHEAD), paired bootstrap for differences, and the
group-Shapley decomposition of a metric over the three variable groups.
"""
from itertools import permutations
from math import factorial

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

N_BOOT = 2000
METRICS = ["AUPRC", "AUROC", "Brier score"]


def metric(name: str, y: np.ndarray, p: np.ndarray) -> float:
    if name == "AUPRC":
        return float(average_precision_score(y, p))
    if name == "AUROC":
        return float(roc_auc_score(y, p))
    if name == "Brier score":
        return float(brier_score_loss(y, p))
    raise ValueError(name)


def baseline(name: str, y: np.ndarray) -> float:
    """Value of the empty coalition: a model without information (constant prediction = prevalence)."""
    p = float(np.mean(y))
    return {"AUPRC": p, "AUROC": 0.5, "Brier score": p * (1 - p)}[name]


def boot_indices(n: int, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def ci(name: str, y: np.ndarray, p: np.ndarray, idx: np.ndarray):
    vals = np.array([metric(name, y[b], p[b]) for b in idx if 0 < y[b].sum() < len(b)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_diff(name: str, y: np.ndarray, p1: np.ndarray, p2: np.ndarray, idx: np.ndarray):
    """Difference metric(p1) - metric(p2) with percentile CI, bootstrap over the same records for both models."""
    d = metric(name, y, p1) - metric(name, y, p2)
    vals = np.array([metric(name, y[b], p1[b]) - metric(name, y[b], p2[b]) for b in idx if 0 < y[b].sum() < len(b)])
    return d, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


COALITIONS = {  # variable set -> coalition of groups
    frozenset(): "__baseline__",
    frozenset({"heaven"}): "HEAVEN",
    frozenset({"pogo"}): "POGO",
    frozenset({"parameters"}): "Parameters",
    frozenset({"heaven", "pogo"}): "HEAVEN + POGO",
    frozenset({"heaven", "parameters"}): "HEAVEN + Parameters",
    frozenset({"pogo", "parameters"}): "Parameters + POGO",
    frozenset({"heaven", "pogo", "parameters"}): "HEAVEN + Parameters + POGO",
}
PLAYERS = ["heaven", "pogo", "parameters"]


def shapley(v: dict) -> dict:
    """Shapley value of each group for a characteristic function v: frozenset(coalition) -> metric value."""
    n = len(PLAYERS)
    phi = {p: 0.0 for p in PLAYERS}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]
        for r in range(len(others) + 1):
            from itertools import combinations
            for S in combinations(others, r):
                S = frozenset(S)
                w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
                phi[p] += w * (v[S | {p}] - v[S])
    return phi


def group_shapley(name: str, y: np.ndarray, preds: dict, idx: np.ndarray | None = None):
    """preds: variable set name -> pooled predictions (same record order). Returns point estimate and, if idx given, bootstrap CIs."""

    def value_fn(sel):
        v = {}
        for coal, serie in COALITIONS.items():
            if serie == "__baseline__":
                v[coal] = baseline(name, y[sel])
            else:
                v[coal] = metric(name, y[sel], preds[serie][sel])
        return v

    all_idx = np.arange(len(y))
    point = shapley(value_fn(all_idx))
    total = metric(name, y, preds["HEAVEN + Parameters + POGO"]) - baseline(name, y)
    out = {p: {"value": point[p], "share": point[p] / total if total else np.nan} for p in PLAYERS}
    if idx is not None:
        boots = {p: [] for p in PLAYERS}
        for b in idx:
            if not (0 < y[b].sum() < len(b)):
                continue
            ph = shapley(value_fn(b))
            for p in PLAYERS:
                boots[p].append(ph[p])
        for p in PLAYERS:
            out[p]["ci_low"], out[p]["ci_high"] = float(np.percentile(boots[p], 2.5)), float(np.percentile(boots[p], 97.5))
    return out
