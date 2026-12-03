"""Figures of the manuscript for Anaesthesia (December 2026): every figure regenerated from the cached results with the
manuscript terminology ("anatomical and physiological factors"), as a vector PDF and as a 600 dpi TIFF (LZW), each
under 10 MB. Names follow manuscript V1.8 and Supplement V1.0:

  Figure 1   flow diagram (the clinicians' drawing, converted from the EMF embedded in "Figures Manuskript.docx")
  Figure 1 bis  the same flow diagram redrawn in the style of the other figures (proposed alternative)
  Figure 2   curves of the logistic regression models, all intubations
  Figure 3   odds ratios of the six factors and the POGO classes
  Figure S1  workflow of the analysis
  Figure S2  curves of the three algorithms
  Figure S3  SHAP summaries of the three algorithms

Usage (from heaven_2026/): python tools/export_anaesthesia.py <destination folder> [<Figures Manuskript.docx>]
"""
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ["HEAVEN_FIG_DPI"] = "600"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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


def main(dst: Path, figures_docx: Path | None):
    dst.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(OUT_CFG / "predictions.tsv", sep="\t")
    df_of = lambda md: pred[(pred["model"] == md) & (pred["mask_name"] == "all")]

    made = {}
    p = dst / "Figure 1 bis.png"
    flow_figure.draw(str(p), flow_counts())
    made["Figure 1 bis"] = p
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
    cwd = os.getcwd()
    shap_panel.draw(CFG, str(p))
    made["Figure S3"] = p
    for name, png in made.items():
        to_tiff(png, png.with_suffix(".tif"))

    # Figure 1: the clinicians' flow diagram (EMF) -> PDF (vector) and 600 dpi TIFF
    if figures_docx and figures_docx.exists():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with zipfile.ZipFile(figures_docx) as z:
                emf = [n for n in z.namelist() if n.lower().endswith(".emf")]
                (tmp / "Figure 1.emf").write_bytes(z.read(emf[0]))
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(tmp / "Figure 1.emf")],
                           check=True, capture_output=True)
            import pymupdf
            doc = pymupdf.open(tmp / "Figure 1.pdf")
            page = doc[0]
            # crop the page to the drawing (union of its vector paths and text), 10 pt margin
            r = pymupdf.Rect()
            for d in page.get_drawings():
                if d["rect"].width < 0.9 * page.rect.width or d["rect"].height < 0.9 * page.rect.height:  # skip a page-size background
                    r |= d["rect"]
            for b in page.get_text("blocks"):
                r |= pymupdf.Rect(b[:4])
            r = (r + (-10, -10, 10, 10)) & page.rect
            out = pymupdf.open()
            out.new_page(width=r.width, height=r.height).show_pdf_page(pymupdf.Rect(0, 0, r.width, r.height), doc, 0, clip=r)
            out.save(dst / "Figure 1.pdf")
            out[0].get_pixmap(dpi=600).save(tmp / "fig1.png")
            to_tiff(tmp / "fig1.png", dst / "Figure 1.tif")

    for f in sorted(dst.iterdir()):
        size = f.stat().st_size
        extra = ""
        if f.suffix == ".tif":
            im = Image.open(f)
            extra = f"  {im.size[0]} x {im.size[1]} px, {im.info.get('dpi')}"
        print(f"{f.name:16s} {size / 1024 / 1024:6.2f} MB{'  OVER 10 MB' if size > LIMIT else ''}{extra}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
