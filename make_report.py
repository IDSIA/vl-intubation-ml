"""Tables, bootstrap confidence intervals, group-Shapley decomposition, figures and
SHAP plots for one configuration (reads output/<config>/predictions.tsv).

Usage: python make_report.py --config NAME [--n_boot 2000]
Outputs in output/<config>/:
  result.tsv          metric, point estimate and 95% percentile bootstrap CI per (domain, algorithm, variable set)
  perf.csv            formatted "value (low–high)" table
  contrasts.tsv       paired bootstrap differences for the key comparisons
  shapley.tsv         group-Shapley decomposition of AUPRC and AUROC (HEAVEN / POGO / Parameters) with CIs
  fig.{model}.png     columns = emergency / non-emergency (main variable sets)
  fig.{domain}.png    columns = LR / RF (main variable sets)
  fig_all.{domain}.png columns = LR / RF, all variable sets and trivial benchmarks
  shap/*.png, shap/ranking.*.tsv, shap/top_features.tsv
"""
import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CONTRASTS, DOMAINS, DOMAIN_LABEL, SERIES_MAIN, SERIES_ORDER, TRIVIAL
from src.figures import PALETTE, grid_figure, single_figure
from src.metrics import METRICS, N_BOOT, PLAYERS, boot_indices, ci, group_shapley, metric, paired_diff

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

# ---------------------------------------------------------------- group Shapley
rows = []
need = ["HEAVEN", "POGO", "Parameters", "HEAVEN + POGO", "HEAVEN + Parameters", "Parameters + POGO", "HEAVEN + Parameters + POGO"]
for mask in masks_present:
    for model in MODELS:
        preds = {}
        ok = True
        for s in need:
            d = pred[(pred["model"] == model) & (pred["mask_name"] == mask) & (pred["serie_name"] == s)]
            if d.empty:
                ok = False
                break
            y, preds[s] = pooled(model, mask, s)
        if not ok:
            continue
        idx = boot_indices(len(y), min(cli.n_boot, 1000), cli.seed)
        for m in ["AUPRC", "AUROC"]:
            sh = group_shapley(m, y, preds, idx)
            for p in PLAYERS:
                rows.append((mask, model, m, p, sh[p]["value"], sh[p]["ci_low"], sh[p]["ci_high"], sh[p]["share"]))
if rows:
    pd.DataFrame(rows, columns=["Domain", "Algorithm", "Metric", "Group", "shapley", "ci_low", "ci_high", "share"]).to_csv(OUT / "shapley.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- figures
def df_of(model, mask):
    return pred[(pred["model"] == model) & (pred["mask_name"] == mask)]

strat = [m for m in masks_present if m != "all"]
for model in MODELS:
    grid_figure([(DOMAIN_LABEL[m], df_of(model, m)) for m in strat], SERIES_MAIN, OUT / f"fig.{model}.png")
for mask in masks_present:
    grid_figure([(MODEL_LABEL[md], df_of(md, mask)) for md in MODELS], SERIES_MAIN, OUT / f"fig.{mask}.png")
    grid_figure([(MODEL_LABEL[md], pd.concat([df_of(md, mask), df_of("trivial", mask)])) for md in MODELS], SERIES_ALL, OUT / f"fig_all.{mask}.png")
    for md in MODELS:
        single_figure(None, df_of(md, mask), SERIES_MAIN, OUT / f"fig.single.{md}.{mask}.png")

# ---------------------------------------------------------------- group-Shapley figure (random forest)
if rows:
    from src.figures import shapley_figure

    shapley_figure(pd.read_csv(OUT / "shapley.tsv", sep="\t"), OUT / "fig.shapley.png", algorithm="rf")

# ---------------------------------------------------------------- SHAP (random forest, out-of-fold)
from src.shap_plots import shap_report

top_rows = []
for mask in masks_present:
    for model in MODELS:
        for serie in ["HEAVEN + Parameters + POGO", "HEAVEN + Parameters", "HEAVEN + POGO"]:
            pkl = OUT / "shap" / f"shap.{mask}.{model}.{serie}.pkl"
            if not pkl.exists():
                continue
            units = "probability of 'difficult'" if model == "rf" else "log-odds of 'difficult'"  # LR and GB: log-odds
            rk = shap_report(pkl, OUT / "shap" / f"shap.{mask}.{model}.{serie}", None, units=units)
            for r, (_, row) in enumerate(rk.head(20).iterrows(), start=1):
                top_rows.append((model, serie, mask, r, row["feature"], row["label"], row["mean_abs_shap"], row["corr_value_shap"], row["folds_selected"]))
if top_rows:
    pd.DataFrame(top_rows, columns=["Algorithm", "Variables set", "Domain", "rank", "feature", "label", "mean_abs_shap", "corr_value_shap", "folds_selected"]).to_csv(OUT / "shap" / "top_features.tsv", sep="\t", index=False)

print("report written to", OUT)
