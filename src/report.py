"""Performance of the cross-validated models of one configuration, with bootstrap confidence intervals, and paired comparisons
(reads output/<config>/predictions.tsv, written by src.run_cv).

Usage: python -m src.report --config NAME [--n_boot 2000]
Outputs in output/<config>/:
  result.tsv          metric, point estimate and 95% percentile bootstrap CI per (domain, algorithm, variable set)
  perf.csv            formatted "value (low–high)" table
  contrasts.tsv       paired bootstrap differences for the comparisons in src.data.CONTRASTS
"""
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from src.data import CONTRASTS, DOMAINS, DOMAIN_LABEL, SERIES_ORDER, TRIVIAL
from src.metrics import METRICS, N_BOOT, boot_indices, ci, metric, paired_diff

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--n_boot", type=int, default=N_BOOT)
parser.add_argument("--seed", type=int, default=0)
cli = parser.parse_args()

OUT = Path("output") / cli.config
MODEL_LABEL = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting", "trivial": "Ranking benchmark"}
ALGO_ORDER = {"lr": 0, "rf": 1, "gb": 2, "trivial": 3}
MODELS = [m for m in ["lr", "rf", "gb"] if m in set(pd.read_csv(Path("output") / cli.config / "predictions.tsv", sep="\t", usecols=["model"])["model"])]
SERIES_ALL = SERIES_ORDER + list(TRIVIAL)

pred = pd.read_csv(OUT / "predictions.tsv", sep="\t")
pred = pred.sort_values(["model", "mask_name", "serie_name", "idx"]).reset_index(drop=True)
masks_present = [m for m in DOMAINS if m in set(pred["mask_name"])]


def pooled(model, mask, serie):
    d = pred[(pred["model"] == model) & (pred["mask_name"] == mask) & (pred["serie_name"] == serie)].sort_values("idx")
    return d["y_trues"].values.astype(int), d["y_probs_1"].values


# ---------------------------------------------------------------- metrics with bootstrap CI
rows = []
for mask in masks_present:
    n = int((pred["mask_name"] == mask).sum() / pred[pred["mask_name"] == mask].groupby(["model", "serie_name"]).ngroups)
    idx = boot_indices(n, cli.n_boot, cli.seed)
    for model in MODELS + ["trivial"]:
        for serie in SERIES_ALL:
            if pred[(pred["model"] == model) & (pred["mask_name"] == mask) & (pred["serie_name"] == serie)].empty:
                continue
            y, p = pooled(model, mask, serie)
            assert len(y) == n
            for m in METRICS:
                if model == "trivial" and m == "Brier score":
                    continue
                lo, hi = ci(m, y, p, idx)
                rows.append((mask, model, serie, m, metric(m, y, p), lo, hi))
res = pd.DataFrame(rows, columns=["Domain", "Algorithm", "Variables set", "Metric", "value", "ci_low", "ci_high"])
res.to_csv(OUT / "result.tsv", sep="\t", index=False)

wide = res.pivot_table(index=["Domain", "Algorithm", "Variables set"], columns="Metric", values=["value", "ci_low", "ci_high"], aggfunc="first")
perf_rows = []
for (mask, model, serie), r in wide.iterrows():
    row = {"Algorithm": MODEL_LABEL[model], "Domain": DOMAIN_LABEL[mask], "Variables set": serie}
    for m in METRICS:
        if np.isnan(r[("value", m)]):
            row[m] = "–"
        else:
            fmt = "{:.3f}" if m != "Brier score" else "{:.4f}"
            row[m] = f"{fmt.format(r[('value', m)])} ({fmt.format(r[('ci_low', m)])}–{fmt.format(r[('ci_high', m)])})"
    row["_a"], row["_d"], row["_s"] = ALGO_ORDER[model], DOMAINS.index(mask), SERIES_ALL.index(serie)
    perf_rows.append(row)
perf = pd.DataFrame(perf_rows).sort_values(["_a", "_d", "_s"]).drop(columns=["_a", "_d", "_s"])
perf.to_csv(OUT / "perf.csv", sep=";", index=False)
print(perf.to_string(index=False))

# ---------------------------------------------------------------- paired contrasts
rows = []
for mask in masks_present:
    for model in MODELS:
        for a, b in CONTRASTS:
            try:
                y, pa = pooled(model, mask, a)
                _, pb = pooled(model, mask, b)
            except Exception:
                continue
            if len(pa) == 0 or len(pb) == 0:
                continue
            idx = boot_indices(len(y), cli.n_boot, cli.seed)
            for m in ["AUPRC", "AUROC"]:
                d, lo, hi = paired_diff(m, y, pa, pb, idx)
                rows.append((mask, model, a, b, m, d, lo, hi))
pd.DataFrame(rows, columns=["Domain", "Algorithm", "A", "B", "Metric", "diff", "ci_low", "ci_high"]).to_csv(OUT / "contrasts.tsv", sep="\t", index=False)

print("report written to", OUT)
