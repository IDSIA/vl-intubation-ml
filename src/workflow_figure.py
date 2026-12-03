"""Schematic of the work-flow (Figure S1 of the material for paper).

Drawn at its printed size: the canvas is W inches wide and is placed at 17 cm (full text width) in the document, so the printed
font size is about 0.64 x the size used here (body ~7.4 pt, box titles ~8 pt, panel titles ~9 pt). One data unit = one inch.
Usage: python -m src.workflow_figure <out.png>
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK = "#3F3F3F"
STYLE = {  # fill, border, title colour
    "data": ("#E8EFF8", "#7A94BE", "#2F4A74"),
    "domain": ("#FBF1DE", "#D1A75A", "#7A5A17"),
    "vars": ("#EEE9F6", "#9C8AC6", "#4D3A7A"),
    "pipe": ("#E6F1E8", "#7FAA8B", "#2E5E3C"),
    "eval": ("#F8E8E6", "#C98B85", "#7A3530"),
}
FS_TITLE, FS_BODY, FS_PANEL, FS_NOTE = 12.5, 11.5, 14.5, 11.0
LS = 1.32  # line spacing
W = 10.5   # canvas width in inches
plt.rcParams.update({"font.family": "DejaVu Sans"})


def _h(n_lines, fs):
    return n_lines * fs * LS / 72


def box(ax, x, y, w, h, title, body=None, kind="data"):
    fc, ec, tc = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec=ec, lw=1.1))
    nt = title.count("\n") + 1
    nb = 0 if body is None else body.count("\n") + 1
    gap = 0.05 if body else 0
    block = _h(nt, FS_TITLE) + gap + _h(nb, FS_BODY)
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=FS_TITLE, fontweight="bold", color=tc, linespacing=LS)
    if body:
        ax.text(x + w / 2, top - _h(nt, FS_TITLE) - gap, body, ha="center", va="top", fontsize=FS_BODY, color=INK, linespacing=LS)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color=INK, mutation_scale=13, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=INK):
    ax.plot(xs, ys, color=color, lw=1.1, solid_capstyle="round", zorder=1)


def note(ax, x, y, text, color, ha="left", va="bottom"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=FS_NOTE, style="italic", color=color)


def draw(path, c):
    L, R = 0.15, W - 0.15
    CW = R - L
    # ---------------------------------------------------------------- vertical layout (top = 0, downwards negative)
    yA = -0.1                                   # panel A title
    h1 = 1.35
    y1 = yA - 0.75 - h1                         # population row
    y_bus = y1 - 0.5
    h2 = 1.0
    y2 = y_bus - 0.35 - h2                      # three sets of records
    h3 = 2.15
    y3 = y2 - 0.35 - h3                         # variable groups and sets
    yB = y3 - 0.4                               # panel B title
    h4 = 1.3
    y4 = yB - 1.05 - h4                         # pipeline row
    h5 = 1.1
    y5 = y4 - 0.65 - h5                         # prediction / evaluation
    bottom = y5 - 0.12
    H = -bottom + 0.05

    f = plt.figure(figsize=(W, H))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(bottom, 0.05), ax.axis("off")

    # ================================================================= A. population, records, variables
    ax.text(L, yA, "A.  Study population and variable sets", fontsize=FS_PANEL, fontweight="bold", va="top", color="#222222")
    g1 = 0.3
    w1 = (CW - 4 * g1) / 5
    xs = [L + i * (w1 + g1) for i in range(5)]
    box(ax, xs[0], y1, w1, h1, "Inselspital\nregistry", f"{c['all_records']} intubations", "data")
    box(ax, xs[1], y1, w1, h1, "Documented\ndifficulty", f"{c['labelled']} intubations", "data")
    box(ax, xs[2], y1, w1, h1, "Adults, no\ncardiac arrest", f"≥ 18 years: {c['adult']}\nno arrest: {c['no_arrest']}", "data")
    box(ax, xs[3], y1, w1, h1, "C-MAC video\nlaryngoscopy", f"{c['vl_all']} intubations", "data")
    box(ax, xs[4], y1, w1, h1, "POGO score\nrecorded", f"{c['vl']} intubations\n{c['difficult']} difficult\n({c['prev']})", "data")
    for i in range(4):
        arrow(ax, xs[i] + w1, y1 + h1 / 2, xs[i + 1], y1 + h1 / 2)
    note(ax, xs[4] + w1 / 2, y1 + h1 + 0.06, "analysis population", STYLE["data"][2], ha="center")

    g2 = 0.4
    w2 = (CW - 2 * g2) / 3
    xd = [L + i * (w2 + g2) for i in range(3)]
    centres = [x + w2 / 2 for x in xd]
    cx3 = xs[4] + w1 / 2
    line(ax, [cx3, cx3], [y1, y_bus])
    line(ax, [centres[0], max(cx3, centres[2])], [y_bus, y_bus])
    for cx in centres:
        arrow(ax, cx, y_bus, cx, y2 + h2)
    note(ax, centres[0] + 0.08, y_bus + 0.06, "models trained on all intubations and, separately, on two subsets", STYLE["domain"][2])
    box(ax, xd[0], y2, w2, h2, "All intubations", f"main analysis\nn = {c['vl']}", "domain")
    box(ax, xd[1], y2, w2, h2, "Emergency subset", f"urgency levels 1–3\nn = {c['emergency']}", "domain")
    box(ax, xd[2], y2, w2, h2, "Non-emergency subset", f"elective, scheduled, urgency 4\nn = {c['non_emergency']}", "domain")

    for cx in centres:
        arrow(ax, cx, y2, cx, y3 + h3)
    fc, ec, tc = STYLE["vars"]
    ax.add_patch(FancyBboxPatch((L, y3), CW, h3, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec=ec, lw=1.1))
    chips = [("HEAVEN", "Anatomical and\nphysiological factors", "6 factors"), ("POGO", "POGO", "glottic opening"),
             ("Parameters", "Parameters", f"{c['n_parameters']} routinely recorded\npre-intubation variables")]
    cws, ch, cg = [3.35, 2.3, 3.75], 0.72, 0.2
    x = L + (CW - sum(cws) - 2 * cg) / 2
    yc = y3 + h3 - 0.16 - ch
    from src.figures import PREDICTOR_COLOR  # same colours as the curves and the odds-ratio figure

    for i, (g, t, b) in enumerate(chips):
        gc = PREDICTOR_COLOR[g]
        ax.add_patch(FancyBboxPatch((x, yc), cws[i], ch, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=gc, lw=1.6))
        ax.text(x + 0.14, yc + ch / 2, t, ha="left", va="center", fontsize=FS_TITLE, fontweight="bold", color=gc, linespacing=1.1)
        ax.text(x + cws[i] - 0.12, yc + ch / 2, b, ha="right", va="center", fontsize=FS_BODY - 1, color=INK, linespacing=1.2)
        if i < 2:
            ax.text(x + cws[i] + cg / 2, yc + ch / 2, "+", ha="center", va="center", fontsize=FS_TITLE + 2, color=ec)
        x += cws[i] + cg
    mid = L + CW / 2
    ax.text(mid, yc - 0.2, "7 variable sets (every combination of the three groups):", ha="center", va="top", fontsize=FS_BODY,
            fontweight="bold", color=tc)
    ax.text(mid, yc - 0.48, "each group alone · each pair of groups · all three groups",
            ha="center", va="top", fontsize=FS_BODY - 0.5, color=INK)
    ax.text(mid, yc - 0.76, "Benchmarks without a model: ranking by POGO · ranking by number of anatomical and physiological factors", ha="center", va="top",
            fontsize=FS_BODY - 0.5, color=INK, style="italic")
    ax.text(mid, yc - 1.04, "Clinical judgement: anaesthetist's anticipation of a difficult airway, alone and added to the factors and POGO",
            ha="center", va="top", fontsize=FS_BODY - 0.5, color=INK, style="italic")

    # ================================================================= B. development and evaluation
    ax.text(L, yB, "B.  Model development and evaluation", fontsize=FS_PANEL, fontweight="bold", va="top", color="#222222")
    g4 = 0.25
    w4 = (CW - 4 * g4) / 5
    xp = [L + i * (w4 + g4) for i in range(5)]
    box(ax, xp[0], y4, w4, h4, "20-fold\ncross-validation", "train on 19,\ntest on 1", "pipe")
    box(ax, xp[1], y4, w4, h4, "Imputation", "chained equations\n(MICE algorithm)", "pipe")
    box(ax, xp[2], y4, w4, h4, "Standardisation", "all variables on\na common scale", "pipe")
    box(ax, xp[3], y4, w4, h4, "Tuning", "inner\ncross-validation", "pipe")
    box(ax, xp[4], y4, w4, h4, "Model", "logistic regression\n(random forest,\ngradient boosting)", "pipe")
    for i in range(4):
        arrow(ax, xp[i] + w4, y4 + h4 / 2, xp[i + 1], y4 + h4 / 2)
    yb = y4 + h4 + 0.14
    pc = STYLE["pipe"][2]
    line(ax, [xp[1], xp[1], xp[4] + w4, xp[4] + w4], [yb - 0.09, yb, yb, yb - 0.09], color=pc)
    note(ax, (xp[1] + xp[4] + w4) / 2, yb + 0.05, "on the training folds only", pc, ha="center")

    wpred = xp[2] + w4 - xp[1]
    box(ax, xp[1], y5, wpred, h5, "Prediction of the held-out fold", "one prediction per intubation, from\na model that did not see it", "eval")
    box(ax, xp[3], y5, xp[4] + w4 - xp[3], h5, "Evaluation", "discrimination, calibration,\nclinical usefulness; bootstrap 95% CI", "eval")
    xm, xpred = xp[4] + w4 / 2, xp[1] + wpred / 2
    ymid = y4 - 0.3
    line(ax, [xm, xm, xpred], [y4, ymid, ymid])
    arrow(ax, xpred, ymid, xpred, y5 + h5)
    xcv = xp[0] + w4 / 2
    line(ax, [xcv, xcv], [y4, y5 + h5 / 2])
    arrow(ax, xcv, y5 + h5 / 2, xp[1], y5 + h5 / 2)
    note(ax, xcv + 0.08, y5 + h5 / 2 + 0.06, "held-out fold", pc)
    arrow(ax, xp[1] + wpred, y5 + h5 / 2, xp[3], y5 + h5 / 2)

    from src.figures import dpi

    f.savefig(path, dpi=dpi(), facecolor="white")
    f.savefig(str(path).rsplit(".", 1)[0] + ".pdf", facecolor="white")
    plt.close(f)


if __name__ == "__main__":
    import sys

    import pandas as pd

    from src.data import flow_counts

    fl = flow_counts()
    c = pd.read_csv("output/adult_vl_noblade/counts.tsv", sep="\t").set_index("domain")
    counts = dict(all_records=fl["all_records"], labelled=fl["labelled"], adult=fl["adult"], no_arrest=fl["no_arrest"], vl_all=fl["vl"], vl=int(c.loc["all", "n"]),
                  difficult=int(c.loc["all", "n_difficult"]), prev=f"{100 * c.loc['all', 'prevalence']:.1f}%",
                  emergency=int(c.loc["emergency", "n"]), non_emergency=int(c.loc["non_emergency", "n"]), n_parameters=int(c.loc["all", "n_parameters"]))
    draw(sys.argv[1] if len(sys.argv) > 1 else "figures/workflow_v2.png", counts)
