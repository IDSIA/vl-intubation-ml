"""Performance metrics on pooled out-of-fold predictions, percentile bootstrap over intubations, paired bootstrap for
differences between models."""
import numpy as np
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
