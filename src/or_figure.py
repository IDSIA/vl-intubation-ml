"""Forest plot of the odds ratios of the HEAVEN + POGO logistic regression fitted on all records (complete cases).
Usage: python src/or_figure.py <config> <out.png>   (writes also <out>.tsv with the estimates)"""
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import CONFIGS, load
from src.labels import FACTOR_NAMES, FACTORS, label

HEAVEN_SHORT = {1: "H – Hypoxaemia", 2: "E – Extremes of size", 3: "A – Anatomical abnormalities", 4: "V – Vomit / blood / fluid", 5: "E – Exsanguination",
                6: "N – Neck mobility issues"}
POGO_LEVELS = [("POGO 51–75%", 0.75), ("POGO 26–50%", 0.5), ("POGO 0–25%", 0.25)]  # registry classes; reference: POGO > 75%


def fit(config_filters, drop, drop_prefixes=()):
    X, y, aux, groups, masks = load(config_filters, drop, drop_prefixes)
    pogo = groups["pogo"][0]
    d = X[groups["heaven"] + [pogo]].copy()
    d["y"] = y.values
    d = d.dropna()
    design = pd.DataFrame(index=d.index)
    rows = []
    for i, c in enumerate(groups["heaven"], start=1):
        design[f"HEAVEN {HEAVEN_SHORT[i]}"] = d[c].astype(float)
        rows.append((f"HEAVEN {HEAVEN_SHORT[i]}", "HEAVEN criterion present (vs absent)", int(d[c].sum()), float(d["y"][d[c] == 1].mean())))
    p = d[pogo].clip(lower=0.25)  # 0 and 0.25 merged (8 records with 0)
    for name, lev in POGO_LEVELS:
        design[name] = (p == lev).astype(float)
        rows.append((name, "POGO level (vs > 75%)", int((p == lev).sum()), float(d["y"][p == lev].mean())))
    model = sm.Logit(d["y"].astype(float), sm.add_constant(design)).fit(disp=0)
    ci = model.conf_int()
    est = pd.DataFrame(rows, columns=["term", "group", "n", "rate"]).set_index("term")
    est["OR"] = np.exp(model.params.drop("const"))
    est["ci_low"] = np.exp(ci.loc[est.index, 0])
    est["ci_high"] = np.exp(ci.loc[est.index, 1])
    est["p"] = model.pvalues.drop("const")
    pr = model.predict(sm.add_constant(design))
    info = dict(n=len(d), n_difficult=int(d["y"].sum()), auroc=roc_auc_score(d["y"], pr), auprc=average_precision_score(d["y"], pr),
                n_pogo_missing=int(X[pogo].isna().sum()), pogo_missing_difficult=float(X[pogo].isna()[y.values == 1].mean()),
                pogo_missing_easy=float(X[pogo].isna()[y.values == 0].mean()))
    return est.reset_index(), info


def forest(est, info, path=None, ax=None, title=True):
    from matplotlib.transforms import blended_transform_factory

    est = est.iloc[::-1].reset_index(drop=True)  # first term at the top
    n = len(est)
    if ax is None:
        f = plt.figure(figsize=(10.5, 0.5 * n + 1.7))
        ax = f.add_axes([0.32, 0.13, 0.40, 0.74])
    f = ax.figure
    y = np.arange(n)
    from src.figures import PREDICTOR_COLOR

    colors = [PREDICTOR_COLOR["HEAVEN"] if g.startswith("HEAVEN") else PREDICTOR_COLOR["POGO"] for g in est["group"]]
    for yi, (lo, hi, orr, col) in enumerate(zip(est["ci_low"], est["ci_high"], est["OR"], colors)):
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.8, solid_capstyle="round")
        ax.plot(orr, yi, "o", color=col, markersize=7, zorder=3)
    ax.axvline(1, color="#555555", lw=0.9, ls=":")
    ax.set_xscale("log")
    xmax = max(est["ci_high"].max() * 1.3, 10)
    ax.set_xlim(0.3, xmax)
    ticks = [t for t in [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500] if 0.3 <= t <= xmax]
    ax.set_xticks(ticks), ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=10)
    ax.set_xticks([], minor=True)
    shown = {f"HEAVEN {v}": FACTOR_NAMES[k] for k, v in HEAVEN_SHORT.items()}  # displayed names (manuscript terminology)
    ax.set_yticks(y), ax.set_yticklabels([shown.get(t, t) for t in est["term"]], fontsize=10.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Odds ratio of difficult intubation (log scale, 95% CI)", fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    # right-hand text columns (x in axes fraction, y in data units)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    x1, x2 = 1.04, 1.30
    ax.text(x1, n - 0.3 + 0.25, "n (% difficult)", transform=tr, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color="#333333")
    ax.text(x2, n - 0.3 + 0.25, "OR (95% CI)", transform=tr, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color="#333333")
    for yi, r in est.iterrows():
        ax.text(x1, yi, f"{r['n']} ({r['rate'] * 100:.0f}%)", transform=tr, ha="left", va="center", fontsize=9.5, color="#333333")
        ax.text(x2, yi, f"{r['OR']:.1f} ({r['ci_low']:.1f}–{r['ci_high']:.1f})", transform=tr, ha="left", va="center", fontsize=9.5, color="#333333")
    if title:
        f.text(0.02, 0.96, f"Logistic regression {FACTORS.lower()} + POGO, all records (n = {info['n']}, {info['n_difficult']} difficult)", fontsize=11,
               ha="left", va="top", color="#222222")
    if path:
        from src.figures import dpi

        f.savefig(path, dpi=dpi(), facecolor="white")
        f.savefig(str(path).rsplit(".", 1)[0] + ".pdf", facecolor="white")
        plt.close(f)


if __name__ == "__main__":
    cfg, out = sys.argv[1], sys.argv[2]
    FILTERS = CONFIGS
    est, info = fit(*FILTERS[cfg])
    title = "notitle" not in sys.argv[3:]
    est.to_csv(out.replace(".png", ".tsv"), sep="\t", index=False)
    import json

    json.dump(info, open(out.replace(".png", ".info.json"), "w"))
    print(est.round(3).to_string(index=False))
    print(info)
    forest(est, info, out, title=title)
