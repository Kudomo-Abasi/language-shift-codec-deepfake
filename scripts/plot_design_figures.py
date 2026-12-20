"""Three explanatory diagrams for the thesis: design, corpus, pipeline.

These are not results figures — `compare_models.py` produces those from the
run JSON. These carry a *construct* that the prose otherwise spells out in a
paragraph, so each one is drawn to the same figures/ directory and to the same
palette, and nothing here reads a result file or states a number that the
thesis does not already state in a table.

    fig-four-cells.png   the 2x2 design with the three contrasts drawn on it
    fig-corpus.png       the paired construction, from originals to four cells
    fig-pipeline.png     evaluation through to the pre-registered gate

    python3 scripts/plot_design_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

INK = "#1b3a6b"
ACCENT = "#c0561c"
MUTED = "#8a8f98"
PALE = "#eef3f9"
# The thesis body is set in a serif; the figures are the one place it is not,
# and they have always been sans. Match the journal's figures rather than
# introduce a fourth face.
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})


def box(ax, x, y, w, h, text, fc="white", ec=INK, lw=1.1, fs=11.1,
        weight="normal", tc="#111111", radius=0.10, align="center"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    tx = x + (0.16 if align == "left" else w / 2)
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs,
            color=tc, weight=weight, zorder=3, linespacing=1.45)


def arrow(ax, p1, p2, color=MUTED, lw=1.1, style="-|>", ms=11,
          connectionstyle="arc3,rad=0", ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=ms, linewidth=lw,
        color=color, connectionstyle=connectionstyle, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=4))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. The four-cell design, with the contrasts drawn on it
# --------------------------------------------------------------------------- #
def four_cells():
    """The 2x2 design with the two main-effect arrows drawn on the grid.

    No equations on the figure: the thesis states all three contrasts in an
    align block two paragraphs later, and printing them twice in the same
    notation is the redundancy the style rules forbid. The grid's own geometry
    shows which two cells each arrow joins, and the caption says what the two
    arrows mean. Only the two arrow labels stay, because an unlabelled arrow
    is a guess.
    """
    fig, ax = plt.subplots(figsize=(6.6, 3.55))
    ax.set_xlim(1.7, 10)
    ax.set_ylim(1.05, 6.3)
    ax.set_axis_off()

    cw, ch = 2.75, 1.70
    xs = (3.30, 6.85)          # clean, codec columns
    ys = (1.55, 4.05)          # shifted row, matched row  (matched on top)
    gap = xs[1] - (xs[0] + cw)

    # column headings — the codec is named once, in the caption
    ax.text(xs[0] + cw / 2, 6.02, "clean channel", ha="center", va="center",
            fontsize=12.3, weight="bold", color=INK)
    ax.text(xs[1] + cw / 2, 6.02, "G.711 channel", ha="center", va="center",
            fontsize=12.3, weight="bold", color=INK)

    # row headings
    ax.text(3.00, ys[1] + ch / 2, "matched\nlanguage", ha="right",
            va="center", fontsize=12.3, weight="bold", color=INK, linespacing=1.4)
    ax.text(3.00, ys[0] + ch / 2, "shifted\nlanguage", ha="right",
            va="center", fontsize=12.3, weight="bold", color=INK, linespacing=1.4)

    for (ci, ri), letter in {(0, 1): "A", (1, 1): "B",
                             (0, 0): "C", (1, 0): "D"}.items():
        x, y = xs[ci], ys[ri]
        box(ax, x, y, cw, ch, "", fc=PALE)
        ax.text(x + cw / 2, y + ch / 2, letter, ha="center", va="center",
                fontsize=28.6, weight="bold", color=INK, zorder=3)

    # A -> B and C -> D are the same waveforms, transcoded. Drawn high in the
    # gutter, because Δ_ch in the matched row runs the same segment in the
    # opposite direction and would otherwise hide this arrow completely.
    for ri in (1, 0):
        y = ys[ri] + ch * 0.74
        arrow(ax, (xs[0] + cw, y), (xs[1], y), color=MUTED, lw=1.0, ms=9)

    # Δ_acc = C - A, standing in the row gutter
    xa = xs[0] + cw / 2
    arrow(ax, (xa, ys[1]), (xa, ys[0] + ch), color=ACCENT, lw=1.5, ms=12)
    ax.text(xa - 0.16, (ys[0] + ch + ys[1]) / 2, r"$\Delta_{\mathrm{lang}}$",
            ha="right", va="center", fontsize=13.7, color=ACCENT)

    # Δ_ch = B - A, standing in the column gutter, low enough to clear the
    # transcoding arrow above it
    ya = ys[1] + ch * 0.30
    arrow(ax, (xs[1], ya), (xs[0] + cw, ya), color=ACCENT, lw=1.5, ms=12)
    ax.text(xs[0] + cw + gap / 2, ya + 0.20, r"$\Delta_{\mathrm{ch}}$",
            ha="center", va="bottom", fontsize=13.7, color=ACCENT)

    save(fig, "fig-four-cells")


# --------------------------------------------------------------------------- #
# 2. The paired construction, originals to four cells
# --------------------------------------------------------------------------- #
def corpus():
    """What each stage of the construction removes, not what it counts.

    An earlier version put the counts in the right-hand column, which made the
    figure restate Table 4 (the split numbers) and left the reader to reconcile
    "2,400 + 2,400 utterances" with "four cells of 2,400". The counts are in
    the text and the table; what no table shows is that every stage removes one
    confound rather than adding data, so that is what the figure carries.
    """
    stages = [
        ("Paired corpus",
         "7,390 real originals from MLAAD-tiny,\n"
         "paired with fakes from the full MLAAD release",
         "removes the recording chain"),
        ("Twelve generators",
         "only those present in\nboth languages",
         "removes the generator family"),
        ("Split by speaker",
         "the book is the speaker proxy; test\nspeakers fixed before any model",
         "removes speaker overlap"),
        ("Scored twice",
         "on the waveform and again after\nG.711 A-law transcoding",
         "gives the four cells"),
    ]
    step, bh = 1.62, 1.34
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.06, len(stages) * step + 0.1)
    ax.set_axis_off()

    top = len(stages) * step
    for i, (title, detail, effect) in enumerate(stages):
        y = top - (i + 1) * step + 0.24
        last = i == len(stages) - 1
        box(ax, 0.2, y, 9.6, bh, "",
            fc="#eef7f1" if last else "white",
            ec="#2e7d4f" if last else INK)
        ax.text(0.45, y + bh - 0.30, title, ha="left", va="center",
                fontsize=14.5, weight="bold", color="#2e7d4f" if last else INK,
                zorder=3)
        ax.text(0.45, y + 0.42, detail, ha="left", va="center",
                fontsize=11.5, color="#333333", linespacing=1.35, zorder=3)
        ax.text(9.6, y + bh - 0.30, effect, ha="right", va="center",
                fontsize=12.0, color=ACCENT, weight="bold", zorder=3)
        if i < len(stages) - 1:
            arrow(ax, (5.0, y), (5.0, y - 0.28 + 0.04), color=MUTED, lw=1.2, ms=10)

    save(fig, "fig-corpus")


# --------------------------------------------------------------------------- #
# 3. Evaluation pipeline through to the gate
# --------------------------------------------------------------------------- #
def pipeline():
    # Two rows read left to right, then right to left (review 2, item 23: the
    # one-row strip printed its labels at 7 pt once it was shrunk to the text
    # width).
    fig, ax = plt.subplots(figsize=(6.9, 3.9))
    ax.set_axis_off()
    steps = [
        ("Corpus", "fixed before\ntraining"),
        ("Detector", "4 detectors,\n3 seeds"),
        ("Score", "every utterance,\nboth channels"),
        ("Four cells", "three\ncontrasts"),
        ("Bootstrap", "over\nspeakers"),
        ("Gate", "GO / NO-GO /\nINCONCLUSIVE"),
    ]
    w, h, gap, pad = 2.9, 1.75, 0.65, 0.12
    xs = [pad + k * (w + gap) for k in range(3)]
    ys = (2.55, 0.25)
    ax.set_xlim(0, xs[-1] + w + pad)
    ax.set_ylim(0, ys[0] + h + 0.15)
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]),
           (xs[2], ys[1]), (xs[1], ys[1]), (xs[0], ys[1])]
    for i, ((title, sub), (x, y)) in enumerate(zip(steps, pos)):
        last = i == len(steps) - 1
        box(ax, x, y, w, h, "",
            fc="#fdf1e6" if last else PALE,
            ec=ACCENT if last else INK,
            lw=1.4 if last else 1.0)
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center",
                fontsize=14, weight="bold",
                color=ACCENT if last else INK, zorder=3)
        ax.text(x + w / 2, y + 0.55, sub, ha="center", va="center",
                fontsize=11.5, color="#333333", linespacing=1.4, zorder=3)
    for i in range(len(steps) - 1):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 == y2 and x2 > x1:
            arrow(ax, (x1 + w, y1 + h / 2), (x2, y2 + h / 2), color=MUTED, lw=1.3, ms=10)
        elif y1 == y2:
            arrow(ax, (x1, y1 + h / 2), (x2 + w, y2 + h / 2), color=MUTED, lw=1.3, ms=10)
        else:
            arrow(ax, (x1 + w / 2, y1), (x2 + w / 2, y2 + h), color=MUTED, lw=1.3, ms=10)

    save(fig, "fig-pipeline")


if __name__ == "__main__":
    four_cells()
    corpus()
    pipeline()
    print("wrote:", *(sorted(p.name for p in OUT.glob("fig-four-cells.*")) +
                      sorted(p.name for p in OUT.glob("fig-corpus.*")) +
                      sorted(p.name for p in OUT.glob("fig-pipeline.*"))))
