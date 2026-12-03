"""Flow diagram of the study population (Figure 1 bis): the same content as the clinicians' Figure 1, drawn in the style of
the workflow (Figure S1) and of the other figures: same boxes, palette and fonts. Counts come from the data (flow_counts).

Regular grid: all boxes share one height (except the first, which has one more line), the two columns are almost equally
wide, the gaps are uniform and the excluded boxes are centred on them (as in the clinicians' drawing). Drawn at its printed size like the workflow: canvas W inches wide, meant to be placed at
about 14.5 cm. Usage: python -m src.flow_figure <out.png>
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import src.workflow_figure as wf
from src.workflow_figure import FS_BODY, FS_TITLE, _h, arrow, line, note

STYLE = dict(wf.STYLE, excl=("#F3F3F3", "#A9A9A9", "#555555"))
W = 9.6
PAD = 0.26  # vertical padding inside a box


def _box_h(title, body):
    return _h(title.count("\n") + 1, FS_TITLE) + 0.05 + _h(body.count("\n") + 1, FS_BODY) + PAD


def _box(ax, x, y_top, w, h, title, body, kind):
    saved = wf.STYLE
    wf.STYLE = STYLE
    wf.box(ax, x, y_top - h, w, h, title, body, kind)
    wf.STYLE = saved


def draw(path, fl):
    n = lambda v: f"n = {v}"
    main = [
        ("All rapid sequence intubations (RSI)\nrecorded in the registry", f"1 December 2021 – 8 December 2022\n{n(fl['all_records'])}"),
        ("RSI with documented\nintubation difficulty", n(fl["labelled"])),
        ("RSI in adult patients", n(fl["adult"])),
        ("RSI in adult patients\nwithout cardiac arrest", n(fl["no_arrest"])),
        ("RSI performed using\nC-MAC videolaryngoscopy", n(fl["vl"])),
        ("RSI included in the analysis", n(fl["pogo"])),
    ]
    excluded = [
        ("Missing difficulty rating", n(fl["unlabelled"])),
        ("Age < 18 years", n(fl["children"])),
        ("Cardiac arrest", n(fl["cardiac_arrest"])),
        ("Intubation with a device other than\nthe C-MAC videolaryngoscope", n(fl["not_vl"])),
        ("Missing POGO score", n(fl["no_pogo"])),
    ]
    tot, dif = fl["pogo"], fl["difficult"]
    easy = tot - dif
    outcomes = [("Easy intubation", f"n = {easy} ({100 * easy / tot:.1f}%)", "pipe"),
                ("Difficult intubation", f"n = {dif} ({100 * dif / tot:.1f}%)", "eval")]

    # ---------------------------------------------------------------- geometry
    L, G = 0.15, 0.6                       # margin, gap between the columns
    MW = 4.4                               # main column
    XE = L + MW + G
    EW = W - L - XE                        # excluded column (4.45)
    cx = L + MW / 2
    H = max(_box_h(t, b) for t, b in main[1:] + excluded)   # one height for every box but the first
    H0 = _box_h(*main[0])
    GAP = 0.6                              # between consecutive main boxes; the excluded boxes are centred on these gaps

    y = -0.42                              # column headers above
    tops = [y]
    for i in range(1, len(main)):
        tops.append(tops[-1] - (H0 if i == 1 else H) - GAP)
    bottoms = [tops[0] - H0] + [t - H for t in tops[1:]]
    mids = [(bottoms[i] + tops[i + 1]) / 2 for i in range(len(excluded))]
    y_split = bottoms[-1] - 0.3
    y_out = y_split - 0.3
    bottom = y_out - H - 0.1

    f = plt.figure(figsize=(W, -bottom + 0.05))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(bottom, 0.05), ax.axis("off")

    note(ax, cx, -0.38, "Study population", STYLE["data"][2], ha="center")
    note(ax, XE + EW / 2, -0.38, "Excluded", STYLE["excl"][2], ha="center")
    for i, (t, b) in enumerate(main):
        _box(ax, L, tops[i], MW, H0 if i == 0 else H, t, b, "data")
        if i + 1 < len(main):
            arrow(ax, cx, bottoms[i], cx, tops[i + 1])
    for i, (t, b) in enumerate(excluded):
        _box(ax, XE, mids[i] + H / 2, EW, H, t, b, "excl")
        arrow(ax, cx, mids[i], XE, mids[i])

    og = 0.3
    ow = (MW - og) / 2
    xo = [L, L + ow + og]
    line(ax, [cx, cx], [bottoms[-1], y_split])
    line(ax, [xo[0] + ow / 2, xo[1] + ow / 2], [y_split, y_split])
    for x, (t, b, k) in zip(xo, outcomes):
        arrow(ax, x + ow / 2, y_split, x + ow / 2, y_out)
        _box(ax, x, y_out, ow, H, t, b, k)

    from src.figures import dpi

    f.savefig(path, dpi=dpi(), facecolor="white")
    f.savefig(str(path).rsplit(".", 1)[0] + ".pdf", facecolor="white")
    plt.close(f)


if __name__ == "__main__":
    import sys

    from src.data import flow_counts

    draw(sys.argv[1] if len(sys.argv) > 1 else "figures/flow.png", flow_counts())
