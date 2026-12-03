"""Additional analyses proposed by the clinicians in manuscript V1.8 (December 2026), main configuration only.

  unrated.tsv            intubations that met all other eligibility criteria but have no difficulty rating, compared with the
                         analysed cohort (characteristics available for both groups; standardised differences)
  calibration_all.tsv    calibration intercept (calibration-in-the-large) and slope of the three algorithms, all intubations
  cluster_boot.tsv       95% CIs of AUPRC / AUROC / Brier score of the logistic regressions (all intubations) by bootstrap over
                         intubations (as in the paper) and by cluster bootstrap over airway operators
  cluster_contrasts.tsv  the paired differences of Table S3, with both bootstraps
  cluster_info.json      number of operators and intubations per operator

Usage: python -m src.review_dec2026 [--n_boot 2000] [--only unrated,calibration,cluster]
The operator names are used only as cluster labels; they are never written to the outputs.
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from src.data import CONFIGS, CONTRASTS, RAW_PATH, SERIES_ORDER, TRIVIAL, load
from src.extra_tables import calibration
from src.metrics import METRICS, boot_indices, metric

CFG = "adult_vl_noblade"
OUT = Path("output") / CFG / "extra"


# ---------------------------------------------------------------- 1. intubations without a difficulty rating
def _eligible(raw):
    return raw[(raw["alter"] >= 18) & ~raw["rea_eingriff"].isin([1, 2]) & raw["atemwegsmanagement"].isin([2, 3])
               & raw["atemweg_pogo_score"].isin([1, 2, 3, 4, 5])]


def _smd_cont(a, b):
    a, b = a.dropna(), b.dropna()
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0


def _smd_bin(p1, p2):
    s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return (p1 - p2) / s if s > 0 else 0.0


def unrated():
    raw = pd.read_csv(RAW_PATH, sep="|", encoding="utf-8-sig", low_memory=False)
    el = _eligible(raw)
    g = {"Analysed": el[el["effektive_schwierigkeit"].notna()], "No difficulty rating": el[el["effektive_schwierigkeit"].isna()]}
    rows = []

    def med(s):
        s = s.dropna()
        return f"{s.median():.0f} [{s.quantile(.25):.0f}–{s.quantile(.75):.0f}]"

    def cont(name, col):
        a, b = g["Analysed"][col], g["No difficulty rating"][col]
        rows.append(dict(Characteristic=name, Analysed=med(a), Unrated=med(b), SMD=_smd_cont(a, b)))

    def binary(name, fa, fb):
        """fa, fb: boolean Series with NaN where the information is not recorded (excluded from the denominator)."""
        out = {}
        for k, f in (("Analysed", fa), ("Unrated", fb)):
            f = f.dropna()
            out[k] = (int(f.sum()), len(f))
        p1, p2 = out["Analysed"][0] / out["Analysed"][1], out["Unrated"][0] / out["Unrated"][1]
        rows.append(dict(Characteristic=name, Analysed=f"{out['Analysed'][0]} ({100 * p1:.1f}%)",
                         Unrated=f"{out['Unrated'][0]} ({100 * p2:.1f}%)", SMD=_smd_bin(p1, p2)))

    def head(name):
        rows.append(dict(Characteristic=name, Analysed="", Unrated="", SMD=np.nan))

    def cat(col, code, rec=None):
        return {k: (v[col] == code).where(v[col].isin(rec) if rec is not None else v[col].notna()) for k, v in g.items()}

    cont("Age (years), median [IQR]", "alter")
    c = cat("geschlecht", 2); binary("Female sex", c["Analysed"], c["No difficulty rating"])
    cont("Weight (kg), median [IQR]", "praemed_gewicht")
    cont("Height (cm), median [IQR]", "praemed_groesse")
    head("ASA class")
    for i in range(1, 6):
        c = cat("praemed_asa_klasse", i, [1, 2, 3, 4, 5]); binary(f"   ASA {i}", c["Analysed"], c["No difficulty rating"])
    head("Mallampati class")
    for i, lab in zip(range(1, 6), ["I", "II", "III", "IV", "Not assessable"]):
        c = cat("praemed_mallampati", i, [1, 2, 3, 4, 5]); binary(f"   {lab}", c["Analysed"], c["No difficulty rating"])
    head("POGO score")
    for codes, lab in [([5], "> 75%"), ([4], "51–75%"), ([3], "26–50%"), ([1, 2], "0–25%")]:
        c = {k: v["atemweg_pogo_score"].isin(codes).astype(float) for k, v in g.items()}
        binary(f"   {lab}", c["Analysed"], c["No difficulty rating"])
    head("Context")
    c = {k: v["dringlichkeit"].isin([2, 3, 4])  # raw codes 2-4 = urgency levels 1-3 (as in src/data.py)
         .where(v["dringlichkeit"].notna()) for k, v in g.items()}
    binary("   Emergency intubation (urgency levels 1–3)", c["Analysed"], c["No difficulty rating"])
    c = cat("atemwegsmanagement", 3); binary("   D-Blade", c["Analysed"], c["No difficulty rating"])
    for code, lab in [(3, "Intubated by a resident"), (2, "Intubated by an attending physician"), (1, "Intubated by a senior consultant"),
                      (4, "Intubated by a nurse anaesthetist")]:
        c = cat("funtion_der_ausf_hrenden_p", code); binary(f"   {lab}", c["Analysed"], c["No difficulty rating"])
    df = pd.DataFrame(rows)
    df.columns = ["Characteristic", f"Analysed (n = {len(g['Analysed'])})", f"No difficulty rating (n = {len(g['No difficulty rating'])})",
                  "Standardised difference"]
    return df


# ---------------------------------------------------------------- 2. calibration of the three algorithms
def calibration_all(pred, n_boot, seed):
    out = []
    for model in ("lr", "rf", "gb"):
        c = calibration(pred, n_boot, seed, model=model)
        c = c[c["domain"] == "all"].copy()
        c.insert(0, "algorithm", model)
        out.append(c)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 3. cluster bootstrap over airway operators
def cluster_indices(clusters: np.ndarray, n_boot: int, seed: int):
    """Bootstrap samples drawn by operator: each sample takes operators with replacement and all their intubations."""
    rng = np.random.default_rng(seed)
    labels, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(labels))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(labels), size=len(labels))
        out.append(np.concatenate([members[k] for k in pick]))
    return out


def _ci(name, y, p, idx):
    v = np.array([metric(name, y[b], p[b]) for b in idx if 0 < y[b].sum() < len(b)])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def _diff_ci(name, y, p1, p2, idx):
    v = np.array([metric(name, y[b], p1[b]) - metric(name, y[b], p2[b]) for b in idx if 0 < y[b].sum() < len(b)])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def cluster(pred, aux, n_boot, seed):
    raw = pd.read_csv(RAW_PATH, sep="|", encoding="utf-8-sig", low_memory=False, usecols=["heaven_id", "atemwegsmanagement_atemwegsmanager"])
    op = aux[["heaven_id"]].merge(raw, on="heaven_id", how="left")["atemwegsmanagement_atemwegsmanager"]
    n_missing = int(op.isna().sum())
    op = op.astype(object).where(op.notna(), [f"__missing_{i}" for i in range(len(op))]).values  # unknown operator: own cluster
    per_op = pd.Series(op).value_counts()

    def series(model, serie):
        d = pred[(pred.model == model) & (pred.mask_name == "all") & (pred.serie_name == serie)].sort_values("idx")
        return d["idx"].values, d["y_trues"].values.astype(int), d["y_probs_1"].values

    idx0, y, _ = series("lr", "HEAVEN")
    assert (idx0 == np.arange(len(aux))).all(), "predictions are not aligned with the records"
    rec = boot_indices(len(y), n_boot, seed)
    clu = cluster_indices(op, n_boot, seed)
    preds = {s: series("lr", s)[2] for s in SERIES_ORDER}
    for s in TRIVIAL:
        preds[s] = series("trivial", s)[2]
    rows = []
    for s, p in preds.items():
        for m in METRICS:
            if m == "Brier score" and s in TRIVIAL:
                continue
            lo_r, hi_r = _ci(m, y, p, rec)
            lo_c, hi_c = _ci(m, y, p, clu)
            rows.append(dict(serie=s, metric=m, value=metric(m, y, p), rec_low=lo_r, rec_high=hi_r, op_low=lo_c, op_high=hi_c,
                             width_ratio=(hi_c - lo_c) / (hi_r - lo_r)))
    crow = []
    for a, b in CONTRASTS:
        for m in ("AUPRC", "AUROC"):
            d = metric(m, y, preds[a]) - metric(m, y, preds[b])
            lo_r, hi_r = _diff_ci(m, y, preds[a], preds[b], rec)
            lo_c, hi_c = _diff_ci(m, y, preds[a], preds[b], clu)
            crow.append(dict(A=a, B=b, metric=m, diff=d, rec_low=lo_r, rec_high=hi_r, op_low=lo_c, op_high=hi_c,
                             excl0_rec=bool(lo_r > 0 or hi_r < 0), excl0_op=bool(lo_c > 0 or hi_c < 0)))
    info = dict(n_intubations=int(len(y)), n_operators=int((~pd.Series(per_op.index).str.startswith("__missing_")).sum()),
                n_operator_missing=n_missing, per_operator_median=float(per_op.median()), per_operator_q1=float(per_op.quantile(.25)),
                per_operator_q3=float(per_op.quantile(.75)), per_operator_max=int(per_op.max()),
                operators_with_difficult=int(pd.Series(op[y == 1]).nunique()))
    return pd.DataFrame(rows), pd.DataFrame(crow), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="unrated,calibration,cluster")
    cli = ap.parse_args()
    only = cli.only.split(",")
    pred = pd.read_csv(Path("output") / CFG / "predictions.tsv", sep="\t")
    if "unrated" in only:
        unrated().to_csv(OUT / "unrated.tsv", sep="\t", index=False)
        print("unrated done")
    if "calibration" in only:
        calibration_all(pred, cli.n_boot, cli.seed).to_csv(OUT / "calibration_all.tsv", sep="\t", index=False)
        print("calibration done")
    if "cluster" in only:
        X, y, aux, groups, masks = load(*CONFIGS[CFG])
        t, c, info = cluster(pred, aux, cli.n_boot, cli.seed)
        t.to_csv(OUT / "cluster_boot.tsv", sep="\t", index=False)
        c.to_csv(OUT / "cluster_contrasts.tsv", sep="\t", index=False)
        json.dump(info, open(OUT / "cluster_info.json", "w"), indent=1)
        print("cluster done", info)
