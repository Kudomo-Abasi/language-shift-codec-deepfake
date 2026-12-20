"""Figure for the pilot results chapter: four cells per seed, and the contrasts.

Left panel: EER in each of the four cells (A matched/clean, B matched/codec,
C shifted/clean, D shifted/codec) for the three primary seeds.  The two main
effects are the vertical gaps A->B and A->C; the interaction is whether the
A->C gap grows under the codec (C->D larger than A->B).

Right panel: the three contrasts in EER points, per seed, with the seed mean.
The interaction points scatter on both sides of zero, which is the finding the
gate labels NO-GO.

Reads only the per-seed JSON files written by py.pilot; no number is typed in
by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import figstyle  # noqa: E402

figstyle.use(13)

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)
CELLS = ("A", "B", "C", "D")
CELL_LABELS = ("A\nmatched,\nclean", "B\nmatched,\nG.711",
               "C\nshifted,\nclean", "D\nshifted,\nG.711")
COLORS = (figstyle.INK, figstyle.ACCENT, figstyle.GREEN)


def _load(seed: int) -> dict:
    path = ROOT / "results" / "pilot_melcnn" / f"fourcell_melcnn_g711_alaw_s{seed}.json"
    data = json.loads(path.read_text())
    if data.get("synthetic"):
        raise SystemExit(f"{path} is synthetic and must not be plotted")
    return data


def main() -> None:
    runs = {s: _load(s) for s in SEEDS}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.8),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    for seed, colour in zip(SEEDS, COLORS):
        eer = [runs[seed]["metrics"][c]["eer"] for c in CELLS]
        ax1.plot(range(4), eer, marker="o", ms=7, lw=2.0, color=colour,
                 label=f"seed {seed}")
    ax1.set_xticks(range(4), CELL_LABELS)
    ax1.set_ylim(top=38)
    ax1.set_ylabel("EER (%)")
    ax1.set_title("(a) Four cells, G.711 A-law")
    figstyle.clean(ax1, grid="y")
    ax1.legend(loc="upper left", ncol=3)

    contrasts = ("d_acc", "d_ch", "d_int")
    labels = (r"$\Delta_{\rm lang}$", r"$\Delta_{\rm ch}$", r"$\Delta_{\rm int}$")
    for i, (name, label) in enumerate(zip(contrasts, labels)):
        vals = [runs[s]["bootstrap"]["point"][name] for s in SEEDS]
        mean = sum(vals) / len(vals)
        ax2.scatter([i] * len(vals), vals, s=50, color="#1b3a6b", zorder=3)
        ax2.plot([i - 0.22, i + 0.22], [mean, mean], color="#c0561c", lw=1.6,
                 zorder=2)
    ax2.axhline(0, color=figstyle.SPINE, lw=0.8)
    ax2.set_xticks(range(3), labels)
    ax2.set_ylabel("EER points")
    ax2.set_title("(b) Contrasts per seed (bar = mean)")
    figstyle.clean(ax2, grid="y")

    fig.tight_layout()
    out = ROOT / "figures" / "fig-pilot-results.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
