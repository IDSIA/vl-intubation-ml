"""Additional TRIPOD-oriented analyses for one configuration (default: the main one). Writes output/<config>/extra/*.tsv:
  characteristics.tsv  patient characteristics by outcome
  thresholds.tsv       sensitivity / specificity / PPV / NPV of the logistic regression at clinical risk thresholds (bootstrap CI)
  calibration.tsv      calibration-in-the-large, calibration slope and O:E ratio of the out-of-fold predictions (bootstrap CI)
  interactions.tsv     additive versus pairwise-interaction logistic regression (HEAVEN + POGO): likelihood-ratio test and 20-fold CV
  missing.tsv          missing values per variable (group of variables), overall and per domain
  temporal.tsv         temporal validation: models fitted on the first 75% of the period, tested on the last 25%
Usage: python -m src.extra_tables [--config adult_vl_noblade] [--n_boot 2000] [--only characteristics,thresholds,...]
"""
import argparse
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import CONFIGS, DOMAINS, SERIES_ORDER, columns_for, kbest_for, load
from src.labels import label
from src.metrics import METRICS, boot_indices, ci, metric

FILTERS = CONFIGS
RAW = Path("data/HEAVENStudy-SUPSIOct26_DATA_2026-10-13_1230_raw.csv")
HEAVEN_NAMES = {1: "H – Hypoxaemia", 2: "E – Extremes of size", 3: "A – Anatomical abnormalities", 4: "V – Vomit / blood / fluid", 5: "E – Exsanguination",
                6: "N – Neck mobility issues"}


def pct(n, d):
    return f"{n} ({100 * n / d:.1f}%)" if d else "–"


def med_iqr(s):
    s = s.dropna()
    return f"{s.median():.0f} [{s.quantile(0.25):.0f}–{s.quantile(0.75):.0f}]" if len(s) else "–"


# ---------------------------------------------------------------- 1. characteristics
def characteristics(X, y, aux, groups):
    out = []
    sub = {"All": np.ones(len(y), bool), "Easy": (y.values == 0), "Difficult": (y.values == 1)}
    N = {k: int(m.sum()) for k, m in sub.items()}

    def row(name, fn, kind):
        r = {"Characteristic": name}
        for k, m in sub.items():
            r[k] = fn(m)
        r["_kind"] = kind
        out.append(r)

    def cont(name, s):
        row(name, lambda m: med_iqr(s[m]), "cont")

    def binary(name, s):
        s = np.asarray(s, dtype=float)
        row(name, lambda m: pct(int(np.nansum(s[m])), int((~np.isnan(s[m])).sum())), "bin")

    def level(name, col, group_cols):
        """One level of a one-hot group: records with all dummies = 0 (information not recorded) are excluded from the denominator."""
        recorded = X[group_cols].sum(axis=1) > 0
        binary(name, X[col].where(recorded).values)

    def not_recorded(name, group_cols):
        binary(name, (X[group_cols].sum(axis=1) == 0).astype(float).values)

    def header(name):
        out.append({"Characteristic": name, "All": "", "Easy": "", "Difficult": "", "_kind": "head"})

    cont("Age (years), median [IQR]", X["alter"])
    binary("Female sex", (aux["geschlecht"] == 2).astype(float).values)
    cont("Weight (kg), median [IQR]", X["praemed_gewicht"])
    cont("Height (cm), median [IQR]", X["praemed_groesse"])
    asa = [c for c in X.columns if c.startswith("praemed_asa_klasse_")]
    header("ASA class")
    for i in range(1, 6):
        if f"praemed_asa_klasse_{i}" in X:
            level(f"   ASA {i}", f"praemed_asa_klasse_{i}", asa)
    mal = [c for c in X.columns if c.startswith("praemed_mallampati_")]
    header("Mallampati class")
    for i, lab in zip(range(1, 6), ["I", "II", "III", "IV", "Not assessable"]):
        if f"praemed_mallampati_{i}" in X:
            level(f"   {lab}", f"praemed_mallampati_{i}", mal)
    not_recorded("   Not recorded", mal)
    header("Airway assessment")
    for c, lab in [("praemed_moef_kleiner_4cm", "Mouth opening < 4 cm"), ("praemed_tma_kleiner_6cm", "Thyromental distance < 6 cm"),
                   ("praemed_verminderte_reklination", "Reduced neck extension"), ("praemed_kurzer_hals", "Short neck"), ("praemed_barttraeger", "Beard"),
                   ("praemed_aspirationsgefahr", "Aspiration risk")]:
        if c in X:
            binary(f"   {lab}", X[c].values)
    dent = [c for c in X.columns if c.startswith("praemed_zahnstatus_ok_")]
    if dent:
        level("   Dental status: caution (damaged / loose teeth)", "praemed_zahnstatus_ok_0", dent)
        not_recorded("   Dental status: not recorded", dent)
    cont("SpO2 before intubation (%), median [IQR]", X["praemed_spo2"])
    binary("Difficult airway anticipated by the anaesthetist", (aux["einschaetzung_schwierig"] == 2).where(aux["einschaetzung_schwierig"].notna()).astype(float).values)
    header("HEAVEN criteria")
    for i, c in enumerate(groups["heaven"], start=1):
        binary(f"   {HEAVEN_NAMES[i]}", X[c].values)
    n_crit = X[groups["heaven"]].sum(axis=1)
    for k, lab in [(0, "   No criterion"), (1, "   One criterion"), (2, "   Two or more criteria")]:
        binary(lab, ((n_crit >= k) if k == 2 else (n_crit == k)).astype(float).values)
    header("POGO score")
    pogo = X[groups["pogo"][0]]
    for lev, lab in [(1.0, "   > 75%"), (0.75, "   51–75%"), (0.5, "   26–50%"), (0.25, "   0–25%")]:
        v = (pogo.clip(lower=0.25) == lev).astype(float).where(pogo.notna()).values
        binary(lab, v)
    if pogo.isna().any():  # empty when the analysis population requires a recorded POGO score
        binary("   Not recorded", pogo.isna().astype(float).values)
    header("Context")
    binary("   Emergency intubation (urgency levels 1–3)", aux["dringlichkeit"].isin([2, 3, 4]).astype(float).values)
    binary("   D-Blade", (aux["atemwegsmanagement"] == 3).astype(float).values)
    raw = pd.read_csv(RAW, sep="|", encoding="utf-8-sig", low_memory=False, usecols=["heaven_id", "funtion_der_ausf_hrenden_p"])
    who = aux[["heaven_id"]].merge(raw, on="heaven_id", how="left")["funtion_der_ausf_hrenden_p"].values
    for code, lab in [(3, "Intubated by a resident"), (2, "Intubated by an attending physician"), (1, "Intubated by a senior consultant"),
                      (4, "Intubated by a nurse anaesthetist")]:
        binary(f"   {lab}", np.where(np.isnan(who), np.nan, (who == code).astype(float)))
    df = pd.DataFrame(out)
    df.columns = ["Characteristic"] + [f"{k} (n = {N[k]})" for k in ["All", "Easy", "Difficult"]] + ["_kind"]
    return df


# ---------------------------------------------------------------- 2. thresholds
def thresholds(pred, n_boot, seed, model="lr", domain="all", series=("HEAVEN", "HEAVEN + POGO", "HEAVEN + Parameters + POGO"), ths=(0.05, 0.10, 0.20, 0.30)):
    rows = []
    for serie in series:
        d = pred[(pred.model == model) & (pred.mask_name == domain) & (pred.serie_name == serie)].sort_values("idx")
        if d.empty:
            continue
        y, p = d.y_trues.values.astype(int), d.y_probs_1.values
        idx = boot_indices(len(y), n_boot, seed)

        def stats(yy, pp, t):
            f = pp >= t
            tp, fp, fn, tn = (f & (yy == 1)).sum(), (f & (yy == 0)).sum(), (~f & (yy == 1)).sum(), (~f & (yy == 0)).sum()
            return np.array([f.mean(), tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1), tn / max(tn + fn, 1)])

        for t in ths:
            est = stats(y, p, t)
            bs = np.array([stats(y[i], p[i], t) for i in idx])
            lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
            rows.append(dict(serie=serie, threshold=t, n_flagged=int((p >= t).sum()),
                             **{k: f"{100 * e:.0f}% ({100 * l:.0f}–{100 * h:.0f})" for k, e, l, h in zip(["flagged", "sensitivity", "specificity", "ppv", "npv"], est, lo, hi)}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. calibration
def _calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return np.array([citl, slope, y.sum() / p.sum()])


def calibration(pred, n_boot, seed, model="lr"):
    rows = []
    for domain in DOMAINS:
        for serie in SERIES_ORDER:
            d = pred[(pred.model == model) & (pred.mask_name == domain) & (pred.serie_name == serie)].sort_values("idx")
            if d.empty:
                continue
            y, p = d.y_trues.values.astype(float), d.y_probs_1.values
            idx = boot_indices(len(y), min(n_boot, 1000), seed)
            est = _calib(y, p)
            bs = np.array([_calib(y[i], p[i]) for i in idx])
            lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
            rows.append(dict(domain=domain, serie=serie, citl=f"{est[0]:+.2f} ({lo[0]:+.2f}, {hi[0]:+.2f})",
                             slope=f"{est[1]:.2f} ({lo[1]:.2f}–{hi[1]:.2f})", oe=f"{est[2]:.2f} ({lo[2]:.2f}–{hi[2]:.2f})",
                             citl_v=est[0], slope_v=est[1], oe_v=est[2]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- fairness: performance by sex
def by_sex(pred, aux, n_boot, seed, model="lr", series=("HEAVEN", "POGO", "HEAVEN + POGO", "HEAVEN + Parameters + POGO")):
    """Out-of-fold performance of the models trained on all records, evaluated separately in men and women (bootstrap CI within group)."""
    sex = aux["geschlecht"].map({1: "Male", 2: "Female"}).values
    rows = []
    for serie in series:
        d = pred[(pred.model == model) & (pred.mask_name == "all") & (pred.serie_name == serie)].sort_values("idx")
        if d.empty:
            continue
        g_all = sex[d["idx"].values]
        for g in ["Female", "Male"]:
            m = g_all == g
            y, p = d.y_trues.values[m].astype(int), d.y_probs_1.values[m]
            idx = boot_indices(len(y), n_boot, seed)
            r = dict(serie=serie, sex=g, n=int(m.sum()), events=int(y.sum()), prevalence=float(y.mean()))
            for name, fn in [("AUROC", lambda yy, pp: roc_auc_score(yy, pp)), ("AUPRC", lambda yy, pp: average_precision_score(yy, pp)),
                             ("OE", lambda yy, pp: yy.sum() / pp.sum())]:
                est = fn(y, p)
                bs = np.array([fn(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)])
                r[name] = est
                r[name + "_lo"], r[name + "_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- clinician's anticipation and first-attempt failure
def _raw_cols(aux, cols):
    raw = pd.read_csv(RAW, sep="|", encoding="utf-8-sig", low_memory=False, usecols=["heaven_id"] + cols)
    return aux[["heaven_id"]].merge(raw, on="heaven_id", how="left")


def _oof_logistic(cfg_dir, X, y, groups, extra, sets, keep, folds=20, seed=42, C=1e4):
    """Out-of-fold predictions of (essentially unpenalised) logistic regressions on few predictors, using the cached per-fold imputations
    of the main analysis (same folds). extra: DataFrame of additional complete predictors aligned with X; keep: boolean mask of the records used."""
    from sklearn.preprocessing import StandardScaler
    from src.impute import load_fold, splits

    xm, ym, sp = splits(X, y, pd.Series(True, index=X.index), folds, seed)
    out = {name: np.full(len(xm), np.nan) for name in sets}
    for i, (tr, ts) in enumerate(sp):
        tr_i, ts_i = load_fold(cfg_dir, "all", i)
        tr_i = pd.concat([tr_i.reset_index(drop=True), extra.iloc[tr].reset_index(drop=True)], axis=1)
        ts_i = pd.concat([ts_i.reset_index(drop=True), extra.iloc[ts].reset_index(drop=True)], axis=1)
        k_tr, k_ts = keep[tr], keep[ts]
        for name, cols in sets.items():
            sc = StandardScaler().fit(tr_i.loc[k_tr, cols])
            clf = LogisticRegression(C=C, max_iter=10000).fit(sc.transform(tr_i.loc[k_tr, cols]), ym.values[tr][k_tr])
            p = clf.predict_proba(sc.transform(ts_i[cols]))[:, 1]
            out[name][ts[k_ts]] = p[k_ts]
    return out


def anticipation(X, y, aux, groups, cfg_dir, n_boot, seed):
    """Does HEAVEN (with or without POGO) do better than, or add to, the anaesthetist's anticipation of a difficult airway?"""
    a = _raw_cols(aux, ["einschaetzung_schwierig"])["einschaetzung_schwierig"]
    keep = a.isin([1, 2, 3]).values
    extra = pd.DataFrame({"anticipated": (a >= 2).astype(float).fillna(0).values})
    H, P = groups["heaven"], groups["pogo"]
    sets = {"Anticipation": ["anticipated"], "POGO": P, "Anticipation + POGO": ["anticipated"] + P, "HEAVEN": H,
            "HEAVEN + anticipation": H + ["anticipated"], "HEAVEN + POGO": H + P, "HEAVEN + POGO + anticipation": H + P + ["anticipated"]}
    pr = _oof_logistic(cfg_dir, X, y, groups, extra, sets, keep)
    # the anticipation alone is used as it is (a yes/no score, no model): fitting a model on a single binary predictor and pooling the
    # held-out predictions of the 20 folds would add a spurious ordering within the two groups and lower its AUROC
    pr["Anticipation"] = extra["anticipated"].values.astype(float)
    yy = y.values[keep].astype(int)
    pr = {k: v[keep] for k, v in pr.items()}
    idx = boot_indices(len(yy), n_boot, seed)
    from src.metrics import ci, metric, paired_diff

    rows = []
    flag_rate = float(extra["anticipated"].values[keep].mean())
    for name, p in pr.items():
        r = dict(model=name, n=int(len(yy)), events=int(yy.sum()))
        for m in ["AUROC", "AUPRC"]:
            lo, hi = ci(m, yy, p, idx)
            r[m] = f"{metric(m, yy, p):.3f} ({lo:.3f}–{hi:.3f})"
            r[m + "_v"] = metric(m, yy, p)
        # sensitivity and PPV when flagging the same proportion of patients as the anaesthetists
        thr = np.quantile(p, 1 - flag_rate) if name != "Anticipation" else 0.5
        f = p >= thr if name != "Anticipation" else extra["anticipated"].values[keep] == 1
        sens_b, ppv_b = [], []
        for b in idx:
            fb, yb = f[b], yy[b]
            sens_b.append((fb & (yb == 1)).sum() / max(yb.sum(), 1)); ppv_b.append((fb & (yb == 1)).sum() / max(fb.sum(), 1))
        sens, ppv = (f & (yy == 1)).sum() / yy.sum(), (f & (yy == 1)).sum() / f.sum()
        r["flagged"] = f"{100 * f.mean():.0f}%"
        r["sensitivity"] = f"{100 * sens:.0f}% ({100 * np.percentile(sens_b, 2.5):.0f}–{100 * np.percentile(sens_b, 97.5):.0f})"
        r["ppv"] = f"{100 * ppv:.0f}% ({100 * np.percentile(ppv_b, 2.5):.0f}–{100 * np.percentile(ppv_b, 97.5):.0f})"
        r["sensitivity_v"] = sens
        rows.append(r)
    diffs = []
    for a_, b_ in [("POGO", "Anticipation"), ("Anticipation + POGO", "Anticipation"), ("HEAVEN", "Anticipation"),
                   ("HEAVEN + anticipation", "Anticipation"), ("HEAVEN + anticipation", "HEAVEN"), ("HEAVEN + POGO", "Anticipation"),
                   ("HEAVEN + POGO + anticipation", "HEAVEN + POGO"), ("HEAVEN + POGO + anticipation", "Anticipation + POGO")]:
        for m in ["AUROC", "AUPRC"]:
            dv, lo, hi = paired_diff(m, yy, pr[a_], pr[b_], idx)
            diffs.append(dict(A=a_, B=b_, metric=m, diff=dv, lo=lo, hi=hi))
    info = dict(n=int(len(yy)), events=int(yy.sum()), missing=int((~keep).sum()), flag_rate=flag_rate,
                sens_anticipation=float(rows[0]["sensitivity_v"]), spec_anticipation=float(1 - extra["anticipated"].values[keep][yy == 0].mean()))
    return pd.DataFrame(rows), pd.DataFrame(diffs), info


def first_attempt(X, y, aux, groups, cfg_dir, n_boot, seed, jobs=7):
    """Secondary outcome: failure of the first attempt (two or more airway manipulations, or a change of operator). Logistic regression,
    same cached imputations and folds as the main analysis (folds stratified on the primary outcome; imputation does not use the outcome)."""
    from concurrent.futures import ProcessPoolExecutor
    from src.impute import load_fold, splits
    from src.metrics import ci, metric

    r = _raw_cols(aux, ["atemweg_anzahl_atemwegsmanipulationen", "atemweg_anzahl_handwechsel"])
    man, hw = r["atemweg_anzahl_atemwegsmanipulationen"], r["atemweg_anzahl_handwechsel"]
    known = man.isin([1, 2, 3, 4, 5, 6]).values
    fail = ((man >= 2) & (man <= 6)) | hw.isin([1, 2, 3])
    y2 = pd.Series(fail.astype(int).values)
    xm, ym, sp = splits(X, y, pd.Series(True, index=X.index), 20, 42)
    jobs_args = [(str(cfg_dir), s_, list(columns_for(s_, groups)), kbest_for(s_), groups["parameters"]) for s_ in SERIES_ORDER]
    global _FA_CTX
    _FA_CTX = (sp, y2.values, known)
    with ProcessPoolExecutor(jobs) as ex:
        preds = dict(zip(SERIES_ORDER, ex.map(_fa_job, jobs_args)))
    yy = y2.values[known]
    idx = boot_indices(len(yy), n_boot, seed)
    rows = []
    for s_, p in preds.items():
        p = p[known]
        row = dict(serie=s_)
        for m in ["AUPRC", "AUROC", "Brier score"]:
            lo, hi = ci(m, yy, p, idx)
            fmt = "{:.4f}" if m == "Brier score" else "{:.3f}"
            row[m] = f"{fmt.format(metric(m, yy, p))} ({fmt.format(lo)}–{fmt.format(hi)})"
        rows.append(row)
    pogo = 1.0 - X[groups["pogo"][0]].values
    for name, score in [("POGO score (ranking)", None), ("HEAVEN count (ranking)", None)]:
        pass
    info = dict(n=int(known.sum()), events=int(yy.sum()), prevalence=float(yy.mean()), excluded=int((~known).sum()),
                overlap_difficult=int(((y.values == 1) & (y2.values == 1) & known).sum()))
    return pd.DataFrame(rows), info


_FA_CTX = None


def _fa_job(args):
    import warnings as _w

    _w.filterwarnings("ignore")
    from src.impute import load_fold
    from src.tuning import TunedModel

    cfg_dir, serie, cols, k, params = args
    sp, y2, known = _FA_CTX
    out = np.full(len(y2), np.nan)
    for i, (tr, ts) in enumerate(sp):
        tr_i, ts_i = load_fold(Path(cfg_dir), "all", i)
        kt = known[tr]
        tm = TunedModel("lr", params, k, 42 + i, 20).fit(tr_i[cols][kt], pd.Series(y2[tr][kt]))
        out[ts] = tm.predict_proba(ts_i[cols])[:, 1]
    return out


# ---------------------------------------------------------------- 5. interactions
def interactions(X, y, groups, seed=42, folds=20):
    pogo = groups["pogo"][0]
    d = X[groups["heaven"] + [pogo]].copy()
    d["y"] = y.values
    d = d.dropna().reset_index(drop=True)
    H = [f"HEAVEN {HEAVEN_NAMES[i]}" for i in range(1, 7)]
    A = pd.DataFrame({h: d[c].astype(float).values for h, c in zip(H, groups["heaven"])})
    p = d[pogo].clip(lower=0.25).values
    for name, lev in [("POGO 51–75%", 0.75), ("POGO 26–50%", 0.5), ("POGO 0–25%", 0.25)]:
        A[name] = (p == lev).astype(float)
    B = A.copy()
    pogo_num = (1 - p) / 0.25  # 0 (> 75%) ... 3 (0–25%): steps of decreasing glottic opening
    dropped = []
    for i, h in enumerate(H):
        v = A[h].values * pogo_num
        if (v > 0).sum() >= 10:
            B[f"{h} × POGO"] = v
        else:
            dropped.append(f"{h} × POGO")
    for i in range(6):
        for j in range(i + 1, 6):
            v = A[H[i]].values * A[H[j]].values
            if v.sum() >= 10:
                B[f"{H[i]} × {H[j]}"] = v
            else:
                dropped.append(f"{H[i]} × {H[j]}")
    yy = d["y"].astype(float).values
    mA = sm.Logit(yy, sm.add_constant(A)).fit(disp=0, maxiter=200)
    mB = sm.Logit(yy, sm.add_constant(B)).fit(disp=0, maxiter=200, method="bfgs")
    from scipy.stats import chi2

    lr_stat = 2 * (mB.llf - mA.llf)
    df = B.shape[1] - A.shape[1]
    p_lrt = chi2.sf(lr_stat, df)
    # 20-fold CV of both models (same folds), light L2 to avoid separation in sparse interaction terms
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    cv = {}
    for name, M in [("additive", A), ("interactions", B)]:
        pr = np.zeros(len(yy))
        for tr, ts in skf.split(M, yy):
            clf = LogisticRegression(C=1000.0, max_iter=10000).fit(M.values[tr], yy[tr])
            pr[ts] = clf.predict_proba(M.values[ts])[:, 1]
        cv[name] = dict(AUPRC=average_precision_score(yy, pr), AUROC=roc_auc_score(yy, pr), Brier=brier_score_loss(yy, pr))
    sig = [(k, float(np.exp(mB.params[k])), float(mB.pvalues[k])) for k in B.columns if "×" in k and mB.pvalues[k] < 0.05]
    return dict(n=len(d), n_difficult=int(yy.sum()), n_terms_added=df, dropped=dropped, llf_additive=mA.llf, llf_interactions=mB.llf,
                lr_stat=lr_stat, p_lrt=p_lrt, aic_additive=mA.aic, aic_interactions=mB.aic, cv=cv, significant_terms=sig)


# ---------------------------------------------------------------- 7. missing values
def missing(X, masks):
    rows = []
    groups_of = {}
    for c in X.columns:
        if X[c].isna().sum() == 0:
            continue
        m = re.fullmatch(r"(labor_[a-z_0-9]+?)_(min|max|median)", c)
        key = m.group(1) if m else (re.fullmatch(r"vital_([a-z0-9]+)_(min|max|median)", c) and "vital") or c
        groups_of.setdefault(key, []).append(c)
    # categorical variables one-hot encoded with the missing / "not assessable" code dropped: a record with all dummies = 0 has the
    # information not recorded (the models see it as an implicit "unknown" category; nothing is imputed)
    ONEHOT = {"praemed_mallampati": "Mallampati class", "praemed_zahnstatus_ok": "Dental status", "praemed_zahnstatus_oben": "Upper denture",
              "praemed_zahnstatus_unten": "Lower denture", "haupteingriff_klinik": "Clinic of the main procedure",
              "atemweg_apnoeische_oxygenierung": "Apnoeic oxygenation", "atemwegsmanagement_tubusgroesse": "Tube size",
              "funtion_der_ausf_hrenden_p": "Function of the person intubating", "praemed_asa_klasse": "ASA class", "anaesthesieart": "Anaesthesia type"}
    missing_of = {}
    for key, cols in groups_of.items():
        if key == "vital":
            name = f"Vital signs before intubation ({len(cols)} variables: min / max / median of BP, heart rate, SpO2)"
        elif key.startswith("labor_"):
            base = label(cols[0]).replace("Min ", "").replace("Max ", "").replace("Median ", "")
            name = (base if base.startswith("eGFR") else base[0].upper() + base[1:]) + " (min / max / median)"
        else:
            name = label(key)
        missing_of[name] = X[cols].isna().any(axis=1)
    for stem, name in ONEHOT.items():
        cols = [c for c in X.columns if re.fullmatch(stem + r"_\d+", c)]
        if cols and (X[cols].sum(axis=1) == 0).any():
            missing_of[name + " (not recorded: all categories 0)"] = X[cols].sum(axis=1) == 0
    for name, m in missing_of.items():
        r = {"Variable": name}
        for dom in DOMAINS:
            n = int(masks[dom].sum())
            miss = int(m[masks[dom]].sum())
            r[dom] = pct(miss, n)
            r[f"_{dom}"] = miss / n
        rows.append(r)
    return pd.DataFrame(rows).sort_values("_all", ascending=False)


# ---------------------------------------------------------------- 6. temporal validation
def temporal(X, y, aux, groups, cfg_dir, n_boot, seed, frac_test=0.25, models=("lr",)):
    from src.impute import MICE_ITERATIONS, impute_fold
    from src.metrics import ci, metric
    from src.tuning import TunedModel

    raw = pd.read_csv(RAW, sep="|", encoding="utf-8-sig", low_memory=False, usecols=["heaven_id", "atemweg_intubation_zeitpunkt"])
    t = pd.to_datetime(aux[["heaven_id"]].merge(raw, on="heaven_id", how="left")["atemweg_intubation_zeitpunkt"], errors="coerce")
    cut = t.quantile(1 - frac_test)
    test = (t >= cut).values
    tr, ts = np.where(~test)[0], np.where(test)[0]
    cache = cfg_dir / "extra" / "temporal_imputed.pkl"
    if cache.exists():
        tr_i, ts_i = pd.read_pickle(cache)
    else:
        tr_i, ts_i = impute_fold(X.iloc[tr], X.iloc[ts], seed, MICE_ITERATIONS)
        pd.to_pickle((tr_i, ts_i), cache)
    y_tr, y_ts = y.iloc[tr], y.iloc[ts].values.astype(int)
    idx = boot_indices(len(ts), n_boot, seed)
    rows = []
    for model in models:
        for serie in SERIES_ORDER:
            cols = columns_for(serie, groups)
            tm = TunedModel(model, groups["parameters"], kbest_for(serie), seed, 20).fit(tr_i[cols], y_tr)
            p = tm.predict_proba(ts_i[cols])[:, 1]
            r = dict(model=model, serie=serie)
            for m in ["AUPRC", "AUROC", "Brier score"]:
                lo, hi = ci(m, y_ts, p, idx)
                r[m] = (metric(m, y_ts, p), lo, hi)
            rows.append(r)
    pogo = 1.0 - ts_i[groups["pogo"][0]].values
    count = ts_i[groups["heaven"]].sum(axis=1).values
    for name, score in [("POGO score (ranking)", pogo), ("HEAVEN count (ranking)", count)]:
        r = dict(model="trivial", serie=name)
        for m in ["AUPRC", "AUROC"]:
            lo, hi = ci(m, y_ts, score, idx)
            r[m] = (metric(m, y_ts, score), lo, hi)
        r["Brier score"] = None
        rows.append(r)
    out = []
    for r in rows:
        o = dict(model=r["model"], serie=r["serie"])
        for m in ["AUPRC", "AUROC", "Brier score"]:
            v = r[m]
            fmt = "{:.4f}" if m == "Brier score" else "{:.3f}"
            o[m] = "–" if v is None else f"{fmt.format(v[0])} ({fmt.format(v[1])}–{fmt.format(v[2])})"
        out.append(o)
    info = dict(cut=str(cut.date()), start=str(t.min().date()), end=str(t.max().date()), n_train=int(len(tr)), n_difficult_train=int(y_tr.sum()),
                n_test=int(len(ts)), n_difficult_test=int(y_ts.sum()), prevalence_test=float(y_ts.mean()))
    return pd.DataFrame(out), info



# ---------------------------------------------------------------- pooled model evaluated within each subset (Table S12)
def pooled_within(pred, masks, n_boot, seed, model="lr", domains=("emergency", "non_emergency")):
    """The model trained on all intubations, evaluated on the held-out predictions of each subset (same metrics and CIs as result.tsv)."""
    rows = []
    for dom in domains:
        m = masks[dom].values
        for serie in SERIES_ORDER:
            d = pred[(pred.model == model) & (pred.mask_name == "all") & (pred.serie_name == serie)].sort_values("idx")
            if d.empty:
                continue
            keep = m[d.idx.values]
            y, p = d.y_trues.values.astype(int)[keep], d.y_probs_1.values[keep]
            idx = boot_indices(len(y), n_boot, seed)
            for name in METRICS:
                lo, hi = ci(name, y, p, idx)
                rows.append(dict(Domain=dom, Algorithm=model, **{"Variables set": serie}, Metric=name, value=metric(name, y, p), ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="adult_vl_noblade")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="characteristics,thresholds,calibration,fairness,anticipation,interactions,missing,temporal,pooled_within")  # first_attempt: on request
    cli = ap.parse_args()
    cfg_dir = Path("output") / cli.config
    out = cfg_dir / "extra"
    out.mkdir(exist_ok=True)
    only = cli.only.split(",")
    X, y, aux, groups, masks = load(*FILTERS[cli.config])
    from src.data import LAST_DROPPED_MISSING
    dropped_missing = list(LAST_DROPPED_MISSING)
    pred = pd.read_csv(cfg_dir / "predictions.tsv", sep="\t") if (cfg_dir / "predictions.tsv").exists() else None  # not needed by all tables
    if "characteristics" in only:
        characteristics(X, y, aux, groups).to_csv(out / "characteristics.tsv", sep="\t", index=False)
        print("characteristics done")
    if "thresholds" in only:
        thresholds(pred, cli.n_boot, cli.seed).to_csv(out / "thresholds.tsv", sep="\t", index=False)
        print("thresholds done")
    if "calibration" in only:
        calibration(pred, cli.n_boot, cli.seed).to_csv(out / "calibration.tsv", sep="\t", index=False)
        print("calibration done")
    if "fairness" in only:
        by_sex(pred, aux, cli.n_boot, cli.seed).to_csv(out / "by_sex.tsv", sep="\t", index=False)
        print("fairness done")
    if "anticipation" in only:
        a_tab, a_diff, a_info = anticipation(X, y, aux, groups, cfg_dir, cli.n_boot, cli.seed)
        a_tab.to_csv(out / "anticipation.tsv", sep="\t", index=False)
        a_diff.to_csv(out / "anticipation_diff.tsv", sep="\t", index=False)
        json.dump(a_info, open(out / "anticipation.json", "w"), indent=1)
        print("anticipation done", a_info)
    if "first_attempt" in only:
        f_tab, f_info = first_attempt(X, y, aux, groups, cfg_dir, cli.n_boot, cli.seed)
        f_tab.to_csv(out / "first_attempt.tsv", sep="\t", index=False)
        json.dump(f_info, open(out / "first_attempt.json", "w"), indent=1)
        print("first attempt done", f_info)
    if "interactions" in only:
        json.dump(interactions(X, y, groups), open(out / "interactions.json", "w"), indent=1)
        print("interactions done")
    if "missing" in only:
        X_full, _, _, _, _ = load(*FILTERS[cli.config], max_missing=None)
        ms = missing(X_full, masks)
        excluded_names = set()
        for c in dropped_missing:
            m = re.fullmatch(r"(labor_[a-z_0-9]+?)_(min|max|median)", c)
            if m:
                base = label(c).replace("Min ", "").replace("Max ", "").replace("Median ", "")
                excluded_names.add((base if base.startswith("eGFR") else base[0].upper() + base[1:]) + " (min / max / median)")
            else:
                excluded_names.add(label(c))
        ms["excluded"] = ms["Variable"].isin(excluded_names)
        ms.to_csv(out / "missing.tsv", sep="\t", index=False)
        json.dump(dropped_missing, open(out / "dropped_missing.json", "w"), indent=1)
        print("missing done")
    if "pooled_within" in only:
        pooled_within(pred, masks, cli.n_boot, cli.seed).to_csv(out / "pooled_within.tsv", sep="\t", index=False)
        print("pooled_within done")
    if "temporal" in only:
        df, info = temporal(X, y, aux, groups, cfg_dir, cli.n_boot, cli.seed)
        df.to_csv(out / "temporal.tsv", sep="\t", index=False)
        json.dump(info, open(out / "temporal.json", "w"), indent=1)
        print("temporal done", info)
