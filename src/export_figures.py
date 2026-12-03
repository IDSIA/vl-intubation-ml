"""Figures of the paper, regenerated from the cached results: vector PDF and 600 dpi TIFF (LZW), each under 10 MB.

  Figure 1   flow diagram of the study population
  Figure 2   curves of the logistic regression models, all intubations
  Figure 3   odds ratios of the six anatomical and physiological factors and of the POGO classes
  Figure S1  workflow of the analysis
  Figure S2  curves of the three algorithms
  Figure S3  SHAP summaries of the three algorithms

Usage: python -m src.export_figures <destination folder>
"""
import os
import sys
from pathlib import Path

os.environ["HEAVEN_FIG_DPI"] = "600"

import pandas as pd
from PIL import Image

from src.data import CONFIGS, SERIES_MAIN, flow_counts
from src.figures import grid_figure, single_figure
from src import flow_figure, or_figure, shap_panel, workflow_figure

Image.MAX_IMAGE_PIXELS = None
CFG = "adult_vl_noblade"
OUT_CFG = Path("output") / CFG
MODEL_LABEL = {"lr": "Logistic regression", "rf": "Random forest", "gb": "Gradient boosting"}
LIMIT = 10 * 1024 * 1024


def to_tiff(png: Path, tif: Path):
    im = Image.open(png)
    im = im.convert("RGB")  # no alpha channel (white background)
    im.save(tif, compression="tiff_lzw", dpi=(600, 600))
    png.unlink()


def main(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(OUT_CFG / "predictions.tsv", sep="\t")
    df_of = lambda md: pred[(pred["model"] == md) & (pred["mask_name"] == "all")]

    made = {}
    p = dst / "Figure 1.png"
    flow_figure.draw(str(p), flow_counts())
    made["Figure 1"] = p
    p = dst / "Figure 2.png"
    single_figure(None, df_of("lr"), SERIES_MAIN, p)
    made["Figure 2"] = p
    p = dst / "Figure 3.png"
    est, info = or_figure.fit(*CONFIGS[CFG])
    or_figure.forest(est, info, str(p), title=False)
    made["Figure 3"] = p
    p = dst / "Figure S1.png"
    fl = flow_counts()
    c = pd.read_csv(OUT_CFG / "counts.tsv", sep="\t").set_index("domain")
    counts = dict(all_records=fl["all_records"], labelled=fl["labelled"], adult=fl["adult"], no_arrest=fl["no_arrest"], vl_all=fl["vl"],
                  vl=int(c.loc["all", "n"]), difficult=int(c.loc["all", "n_difficult"]), prev=f"{100 * c.loc['all', 'prevalence']:.1f}%",
                  emergency=int(c.loc["emergency", "n"]), non_emergency=int(c.loc["non_emergency", "n"]),
                  n_parameters=int(c.loc["all", "n_parameters"]))
    workflow_figure.draw(str(p), counts)
    made["Figure S1"] = p
    p = dst / "Figure S2.png"
    grid_figure([(MODEL_LABEL[md], df_of(md)) for md in ("lr", "rf", "gb")], SERIES_MAIN, p)
    made["Figure S2"] = p
    p = dst / "Figure S3.png"
    shap_panel.draw(CFG, str(p))
    made["Figure S3"] = p
    for name, png in made.items():
        to_tiff(png, png.with_suffix(".tif"))

    for f in sorted(dst.iterdir()):
        size = f.stat().st_size
        extra = ""
        if f.suffix == ".tif":
            im = Image.open(f)
            extra = f"  {im.size[0]} x {im.size[1]} px, {im.info.get('dpi')}"
        print(f"{f.name:16s} {size / 1024 / 1024:6.2f} MB{'  OVER 10 MB' if size > LIMIT else ''}{extra}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
