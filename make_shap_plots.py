"""Regenerate the SHAP plots and top_features.tsv of one configuration from the cached shap/*.pkl (no bootstrap)."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pandas as pd

from src.data import DOMAINS, DOMAIN_LABEL
from src.shap_plots import shap_report

OUT = Path("output") / sys.argv[1]
LABEL = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting"}
rows = []
for mask in DOMAINS:
    for model in ["lr", "rf", "gb"]:
        for serie in ["HEAVEN + Parameters + POGO", "HEAVEN + Parameters", "HEAVEN + POGO"]:
            pkl = OUT / "shap" / f"shap.{mask}.{model}.{serie}.pkl"
            if not pkl.exists():
                continue
            units = "probability of 'difficult'" if model == "rf" else "log-odds of 'difficult'"
            rk = shap_report(pkl, OUT / "shap" / f"shap.{mask}.{model}.{serie}", None, units=units)
            for r, (_, row) in enumerate(rk.head(20).iterrows(), start=1):
                rows.append((model, serie, mask, r, row["feature"], row["label"], row["mean_abs_shap"], row["corr_value_shap"], row["folds_selected"]))
pd.DataFrame(rows, columns=["Algorithm", "Variables set", "Domain", "rank", "feature", "label", "mean_abs_shap", "corr_value_shap", "folds_selected"]).to_csv(OUT / "shap" / "top_features.tsv", sep="\t", index=False)
print("shap plots written for", OUT)
