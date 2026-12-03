"""Beeswarm and bar plots from the out-of-fold SHAP values saved by src/cv.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.labels import label

from src.fields import VARIABLE_NAME_TO_LABEL

HEAVEN_SHORT = {
    "welche_heaven_kriterien___1": "HEAVEN: H – Hypoxemia",
    "welche_heaven_kriterien___2": "HEAVEN: E – Extremes of size",
    "welche_heaven_kriterien___3": "HEAVEN: A – Anatomic",
    "welche_heaven_kriterien___4": "HEAVEN: V – Vomit/blood/fluid",
    "welche_heaven_kriterien___5": "HEAVEN: E – Exsanguination",
    "welche_heaven_kriterien___6": "HEAVEN: N – Neck mobility",
}


def label_of(c: str) -> str:
    return label(c)


def shap_report(pkl_path, out_prefix, title, top=20, units="probability of 'difficult'"):
    d = pd.read_pickle(pkl_path)
    cols, sv, x = d["columns"], d["shap"], d["x"]
    mean_abs = np.abs(sv).mean(axis=0)
    corr = []
    for j, c in enumerate(cols):
        xx, ss = x[c].values.astype(float), sv[:, j]
        corr.append(np.corrcoef(xx, ss)[0, 1] if xx.std() > 0 and ss.std() > 0 else np.nan)
    ranking = pd.DataFrame({"feature": cols, "label": [label_of(c) for c in cols], "mean_abs_shap": mean_abs, "mean_shap": sv.mean(axis=0),
                            "corr_value_shap": corr, "folds_selected": d["folds_selected"].reindex(cols).values}).sort_values("mean_abs_shap", ascending=False)
    ranking.to_csv(f"{out_prefix}.ranking.tsv", sep="\t", index=False)

    top_feats = ranking["feature"].head(top).tolist()
    idx = [cols.index(c) for c in top_feats]
    labels = [label_of(c) for c in top_feats]

    plt.figure(figsize=(13, 9))
    shap.summary_plot(sv[:, idx], x[top_feats].values.astype(float), feature_names=labels, max_display=top, show=False, plot_size=None)
    if title:
        plt.gca().set_title(title, fontsize=13, loc="left")
    plt.gca().set_xlabel(f"SHAP value (impact on the predicted {units})")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}.beeswarm.png", dpi=120)
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.barh(labels[::-1], ranking["mean_abs_shap"].head(top).values[::-1], color="#1f77b4")
    plt.xlabel(f"mean |SHAP value| ({units})")
    if title:
        plt.title(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}.bar.png", dpi=120)
    plt.close()
    return ranking
