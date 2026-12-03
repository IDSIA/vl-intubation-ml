"""Paired bootstrap differences (A minus B) for the comparisons in src.data.CONTRASTS, without recomputing the rest of the report.
Same resampling as make_report.py (boot_indices with the same n_boot and seed). Rows of pairs already present are kept unless --force.
Usage: python make_contrasts.py --config NAME [--n_boot 2000] [--force]"""
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pandas as pd

from src.data import CONTRASTS, DOMAINS
from src.metrics import N_BOOT, boot_indices, paired_diff

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--n_boot", type=int, default=N_BOOT)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--force", action="store_true")
cli = parser.parse_args()

OUT = Path("output") / cli.config
pred = pd.read_csv(OUT / "predictions.tsv", sep="\t")
old = pd.read_csv(OUT / "contrasts.tsv", sep="\t") if (OUT / "contrasts.tsv").exists() and not cli.force else pd.DataFrame(
    columns=["Domain", "Algorithm", "A", "B", "Metric", "diff", "ci_low", "ci_high"])
done = set(zip(old["Domain"], old["Algorithm"], old["A"], old["B"]))
models = [m for m in ["lr", "rf", "gb"] if m in set(pred["model"])]


def pooled(model, mask, serie):
    d = pred[(pred["model"] == model) & (pred["mask_name"] == mask) & (pred["serie_name"] == serie)].sort_values("idx")
    return d["y_trues"].values.astype(int), d["y_probs_1"].values


rows = []
for mask in [m for m in DOMAINS if m in set(pred["mask_name"])]:
    for model in models:
        for a, b in CONTRASTS:
            if (mask, model, a, b) in done:
                continue
            y, pa = pooled(model, mask, a)
            yb, pb = pooled(model, mask, b)
            if len(pa) == 0 or len(pb) == 0:
                continue
            assert (y == yb).all()
            idx = boot_indices(len(y), cli.n_boot, cli.seed)
            for m in ["AUPRC", "AUROC"]:
                rows.append((mask, model, a, b, m, *paired_diff(m, y, pa, pb, idx)))
            print(mask, model, a, "vs", b, flush=True)
new = pd.DataFrame(rows, columns=old.columns)
pd.concat([old, new], ignore_index=True).to_csv(OUT / "contrasts.tsv", sep="\t", index=False)
print("added", len(new), "rows to", OUT / "contrasts.tsv")
