"""Two figures the results chapter needs and compare_models.py does not draw.

    fig-headroom.png          channel effect against interaction, per seed
    fig-metric-agreement.png  EER against AUC for every detector-cell pair

Both read results/model_comparison.csv, so nothing is typed by hand.
Run from thesis-v4/:  python3 scripts/plot_headroom.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import figstyle  # noqa: E402

figstyle.use(13)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
CELLS = ["A", "B", "C", "D"]
MODEL_NAME = {"melcnn": "MelCNN", "lcnn": "LCNN",
              "rawnet2": "RawNet2", "aasist": "AASIST (unconverged, 1 seed)"}
MODEL_STYLE = {"melcnn": (figstyle.INK, "o"), "lcnn": (figstyle.ACCENT, "s"),
               "rawnet2": (figstyle.GREEN, "^"), "aasist": (figstyle.MUTED, "D")}


def rows():
    with (ROOT / "results" / "model_comparison.csv").open() as fh:
        return [r for r in csv.DictReader(fh)
                if r["corpus"] == "mlaad_paired" and r["arm"] == "primary"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def headroom(runs):
    """A detector that lost its operating range to the codec cannot also lose
    it to the accent shift. If that reading is right, the points fall."""
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for model in ("melcnn", "lcnn", "rawnet2", "aasist"):
        rs = [r for r in runs if r["model"] == model]
        if not rs:
            continue
        colour, marker = MODEL_STYLE[model]
        ax.scatter([float(r["d_ch"]) for r in rs],
                   [float(r["d_int"]) for r in rs],
                   s=80, color=colour, marker=marker, alpha=0.9,
                   facecolors="white" if model == "aasist" else colour,
                   label=MODEL_NAME[model])
    ax.axhline(0, color=figstyle.SPINE, lw=0.8)
    ax.set_xlabel(r"channel effect $\Delta_{\rm ch}$ (EER points)")
    ax.set_ylabel(r"interaction $\Delta_{\rm int}$ (EER points)")
    figstyle.clean(ax, grid="both")
    figstyle.legend_above(ax, ncol=4)
    save(fig, "fig-headroom")


def agreement(runs):
    """One point per detector-cell pair: EER on x, AUC on y. A single monotone
    curve means the chapter's ordering does not depend on the metric."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for model in ("melcnn", "lcnn", "rawnet2", "aasist"):
        rs = [r for r in runs if r["model"] == model]
        if not rs:
            continue
        colour, marker = MODEL_STYLE[model]
        xs, ys = [], []
        for r in rs:
            for c in CELLS:
                xs.append(float(r[f"{c}_eer"]))
                ys.append(float(r[f"{c}_auc"]))
        ax.scatter(xs, ys, s=60, color=colour, marker=marker, alpha=0.85,
                   facecolors="white" if model == "aasist" else colour,
                   label=MODEL_NAME[model])
    ax.axhline(0.5, color=figstyle.SPINE, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("EER (%)")
    ax.set_ylabel("AUC")
    figstyle.clean(ax, grid="both")
    figstyle.legend_above(ax, ncol=4)
    save(fig, "fig-metric-agreement")


def main():
    runs = rows()
    headroom(runs)
    agreement(runs)
    print(f"wrote 2 figure pairs from {len(runs)} primary runs")


if __name__ == "__main__":
    main()
