"""Figure S3: out-of-fold SHAP summaries of the three algorithms (all variables, all intubations) stacked on one page.
Each panel shows the TOP variables of that model; one shared colour bar. Usage: python -m src.shap_panel <config> [out.png]"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.labels import label

TOP = 10
PANELS = [("lr", "A", "Logistic regression", "SHAP value (log-odds of a difficult intubation)"),
          ("rf", "B", "Random forest", "SHAP value (probability of a difficult intubation)"),
          ("gb", "C", "Gradient boosting", "SHAP value (log-odds of a difficult intubation)")]


def draw(cfg, out, serie="HEAVEN + Parameters + POGO", domain="all", top=TOP):
    shap_dir = Path("output") / cfg / "shap"
    f = plt.figure(figsize=(8.6, 11.2))
    h, top_y, gap = 0.235, 0.955, 0.075
    for i, (model, letter, name, xlabel) in enumerate(PANELS):
        d = pd.read_pickle(shap_dir / f"shap.{domain}.{model}.{serie}.pkl")
        cols, sv, x = d["columns"], d["shap"], d["x"]
        order = np.argsort(-np.abs(sv).mean(axis=0))[:top]
        ax = f.add_axes([0.40, top_y - (i + 1) * h - i * gap, 0.56, h])
        plt.sca(ax)
        np.random.seed(0)  # the beeswarm draws the points in random order: fixed seed for a reproducible figure
        shap.summary_plot(sv[:, order], x.iloc[:, order].values.astype(float), feature_names=[label(cols[j]) for j in order],
                          max_display=top, show=False, plot_size=None, color_bar=False)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9.5)
        ax.tick_params(axis="x", labelsize=8.5)
        f.text(0.02, top_y - i * (h + gap) + 0.012, f"{letter}   {name}", fontsize=11.5, fontweight="bold", va="bottom")
    # shared colour bar
    cax = f.add_axes([0.62, 0.018, 0.30, 0.012])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=shap.plots.colors.red_blue, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["low", "high"], fontsize=8.5)
    cb.outline.set_visible(False)
    f.text(0.60, 0.024, "variable value", fontsize=8.5, ha="right", va="center")
    from src.figures import dpi

    f.savefig(out, dpi=dpi(), facecolor="white")
    f.savefig(str(out).rsplit(".", 1)[0] + ".pdf", facecolor="white")
    plt.close(f)


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "adult_vl_noblade"
    out = sys.argv[2] if len(sys.argv) > 2 else f"output/{cfg}/fig.shap_three.png"
    draw(cfg, out)
    print("written", out)
