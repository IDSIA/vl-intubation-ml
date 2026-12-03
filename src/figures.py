"""Performance figures with one shared legend per figure. A figure is a grid of
columns (one per model or per domain) x four rows (PR, ROC, decision curve,
calibration). The curves are computed on pooled out-of-fold predictions; the
areas are written inside the panels instead of repeating them in the legend.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data import SERIES_ORDER, TRIVIAL
from src.labels import set_label


def dpi() -> int:
    """Raster resolution: 300 for the working documents, HEAVEN_FIG_DPI=600 for the journal (Anaesthesia: 600 dpi for graphs)."""
    return int(os.environ.get("HEAVEN_FIG_DPI", "300"))

PALETTE = {
    "HEAVEN": "#1f77b4",
    "HEAVEN + POGO": "#ff7f0e",
    "HEAVEN + Parameters": "#2ca02c",
    "HEAVEN + Parameters + POGO": "#d62728",
    "Parameters": "#9467bd",
    "Parameters + POGO": "#8c564b",
    "POGO": "#e377c2",
    "POGO score (ranking)": "#7f7f7f",
    "HEAVEN count (ranking)": "#bcbd22",
}
PREDICTOR_COLOR = {"HEAVEN": PALETTE["HEAVEN"], "POGO": PALETTE["POGO"], "Parameters": PALETTE["Parameters"]}  # one colour per group, all figures
REF_STYLE = dict(color="black", linewidth=0.8, linestyle=":")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11, "legend.fontsize": 10})


def _net_benefit(y, p, thresholds):
    out = []
    n = len(y)
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append((tp - fp * t / (1 - t)) / n)
    return np.array(out)


def _panel_pr(ax, df, series):
    pairs = []
    for s in series:
        d = df[df["serie_name"] == s]
        if d.empty:
            continue
        y, p = d["y_trues"].values, d["y_probs_1"].values
        pr, rc, _ = precision_recall_curve(y, p)
        ax.step(rc, pr, where="post", color=PALETTE[s], linewidth=1.6, label=s)
        pairs.append((s, f"{average_precision_score(y, p):.2f}"))
    prev = df["y_trues"].mean()
    ax.axhline(prev, **REF_STYLE)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision")
    _annotate(ax, pairs, "AUPRC", loc="upper right")


def _panel_roc(ax, df, series):
    pairs = []
    for s in series:
        d = df[df["serie_name"] == s]
        if d.empty:
            continue
        y, p = d["y_trues"].values, d["y_probs_1"].values
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=PALETTE[s], linewidth=1.6)
        pairs.append((s, f"{roc_auc_score(y, p):.2f}"))
    ax.plot([0, 1], [0, 1], **REF_STYLE)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate")
    _annotate(ax, pairs, "AUROC", loc="lower right")


def _panel_dc(ax, df, series, x_max=0.3):
    th = np.arange(0.005, x_max + 1e-9, 0.005)
    y_all = None
    for s in series:
        if s in TRIVIAL:
            continue
        d = df[df["serie_name"] == s]
        if d.empty:
            continue
        y, p = d["y_trues"].values, d["y_probs_1"].values
        y_all = y
        ax.plot(th, _net_benefit(y, p, th), color=PALETTE[s], linewidth=1.6)
    if y_all is not None:
        ax.plot(th, _net_benefit(y_all, np.ones_like(y_all, dtype=float), th), color="black", linewidth=0.8, linestyle="--")
        ax.axhline(0, **REF_STYLE)
        ax.set_ylim(-0.02, y_all.mean() * 1.15)
    ax.set_xlim(0, x_max)
    ax.set_xlabel("Threshold probability"), ax.set_ylabel("Net benefit")


def _panel_cal(ax, df, series):
    for s in series:
        if s in TRIVIAL:
            continue
        d = df[df["serie_name"] == s]
        if d.empty:
            continue
        y, p = d["y_trues"].values, d["y_probs_1"].values
        try:
            frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        except ValueError:
            continue
        ax.plot(mean, frac, marker="o", markersize=4, color=PALETTE[s], linewidth=1.4)
    ax.plot([0, 1], [0, 1], **REF_STYLE)
    lim = 0.6
    ax.set_xlim(0, lim), ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability (deciles)"), ax.set_ylabel("Observed proportion")


ANNOTATE = False  # areas inside the panels (the tables report them)


def _annotate(ax, pairs, label, loc):
    if not pairs or not ANNOTATE:
        return
    lines = [f"{label}"] + [f"{t}  {s}" for s, t in pairs]
    xy = (0.98, 0.97) if loc == "upper right" else (0.98, 0.03)
    va = "top" if loc == "upper right" else "bottom"
    ax.text(*xy, "\n".join(lines), transform=ax.transAxes, ha="right", va=va, fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"))


ROWS = [("Precision-recall", _panel_pr), ("ROC", _panel_roc), ("Decision curve", _panel_dc), ("Calibration", _panel_cal)]


def grid_figure(columns: list[tuple[str, pd.DataFrame]], series: list[str], path, col_width=5.2, row_height=4.4):
    """columns: list of (title, predictions of that column). One shared legend at the bottom."""
    series = [s for s in series if s in PALETTE]
    ncol = len(columns)
    f, axs = plt.subplots(4, ncol, figsize=(col_width * ncol, row_height * 4 + 0.8), squeeze=False)
    for j, (title, df) in enumerate(columns):
        for i, (row_name, fn) in enumerate(ROWS):
            ax = axs[i, j]
            fn(ax, df, series)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.annotate(row_name, xy=(0, 0.5), xytext=(-ax.yaxis.labelpad - 48, 0), xycoords=ax.yaxis.label,
                            textcoords="offset points", ha="center", va="center", rotation=90, fontsize=12, fontweight="bold")
    handles = [plt.Line2D([0], [0], color=PALETTE[s], linewidth=2.0, label=set_label(s)) for s in series]
    handles += [
        plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle=":", label="Reference (prevalence, chance, treat none, perfect calibration)"),
        plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle="--", label="Treat all (decision curve)"),
    ]
    ncol_leg = 2 if ncol == 1 else 3
    f.legend(handles=handles, loc="lower center", ncol=ncol_leg, frameon=False, bbox_to_anchor=(0.5, 0.0))
    n_rows_leg = -(-len(handles) // ncol_leg)
    f.tight_layout(rect=(0.02, 0.012 * n_rows_leg + 0.02, 1, 1))
    f.savefig(path, dpi=dpi())
    f.savefig(str(path).rsplit(".", 1)[0] + ".pdf")  # vector copy for the journal
    plt.close(f)


GROUP_LABEL = {"heaven": "HEAVEN", "pogo": "POGO", "parameters": "Parameters"}
GROUP_COLOR = {"heaven": "#1f77b4", "pogo": "#ff7f0e", "parameters": "#2ca02c"}
DOMAIN_SHORT = {"emergency": "Emergency", "non_emergency": "Non-emergency", "all": "All records"}


def shapley_figure(sh: pd.DataFrame, path, algorithm="rf", domains=("emergency", "non_emergency", "all")):
    """Group-Shapley bar chart (one algorithm): x = domains, bars = groups, panels = AUPRC / AUROC."""
    sh = sh[sh["Algorithm"] == algorithm]
    players = ["heaven", "pogo", "parameters"]
    f, axs = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, m in zip(axs, ["AUPRC", "AUROC"]):
        d = sh[sh["Metric"] == m]
        xt, labels = [], []
        for pos, mask in enumerate([x for x in domains if x in set(d["Domain"])]):
            dd = d[d["Domain"] == mask].set_index("Group")
            for g, off in zip(players, (-0.27, 0, 0.27)):
                r = dd.loc[g]
                ax.bar(pos + off, r["shapley"], width=0.25, color=GROUP_COLOR[g], label=GROUP_LABEL[g] if pos == 0 else None)
                ax.errorbar(pos + off, r["shapley"], yerr=[[r["shapley"] - r["ci_low"]], [r["ci_high"] - r["shapley"]]], color="black", capsize=2.5, linewidth=0.9)
            xt.append(pos), labels.append(DOMAIN_SHORT[mask])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(xt), ax.set_xticklabels(labels)
        ax.set_ylabel(f"Shapley contribution to {m}\n(above the uninformative baseline)")
        ax.set_title(m)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, loc="upper left")
    f.tight_layout()
    f.savefig(path, dpi=dpi())
    f.savefig(str(path).rsplit(".", 1)[0] + ".pdf")  # vector copy for the journal
    plt.close(f)


def single_figure(title: str, df: pd.DataFrame, series: list[str], path, panel=4.6):
    """The four panels (PR, ROC, decision curve, calibration) of ONE model/domain in a 2 x 2 grid, shared legend at the bottom."""
    series = [s for s in series if s in PALETTE]
    f, axs = plt.subplots(2, 2, figsize=(panel * 2 + 0.4, panel * 2 + 1.3))
    for ax, (row_name, fn) in zip(axs.ravel(), ROWS):
        fn(ax, df, series)
        ax.set_title(row_name, fontsize=12, fontweight="bold", loc="left")
    handles = [plt.Line2D([0], [0], color=PALETTE[s], linewidth=2.0, label=set_label(s)) for s in series]
    handles += [
        plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle=":", label="Reference (prevalence, chance, treat none, perfect calibration)"),
        plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle="--", label="Treat all (decision curve)"),
    ]
    if title:  # no title by default: the caption says what the figure shows
        f.suptitle(title, fontsize=13)
    f.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    n_rows_leg = -(-len(handles) // 2)
    f.tight_layout(rect=(0.0, 0.03 * n_rows_leg + 0.01, 1, 0.98 if title else 1.0))
    f.savefig(path, dpi=dpi())
    f.savefig(str(path).rsplit(".", 1)[0] + ".pdf")  # vector copy for the journal
    plt.close(f)
