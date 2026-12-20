"""Figure for the architecture comparison: the channel effect repeats, the
interaction does not.

Two groups of points share one vertical axis in EER points.  On the left, the
channel contrast (B - A); on the right, the interaction (D - B) - (C - A).  Each
model contributes its three seeds as separate points and its seed mean as a bar.
The channel points cluster far from zero for every model; the interaction points
land on both sides of zero, and the three means do not even share a sign.

Reads the per-seed JSON files written by py.pilot: the primary and the two
secondaries under results/pilot/<model>/g711_alaw/ (the full-scale paired corpus).
No number is typed in by hand.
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

figstyle.use(8)

ROOT = Path(__file__).resolve().parent.parent
MODELS = (
    ("melcnn", "MelCNN (primary)", ROOT / "results" / "pilot" / "melcnn" / "g711_alaw"),
    ("lcnn", "LCNN", ROOT / "results" / "pilot" / "lcnn" / "g711_alaw"),
    ("rawnet2", "RawNet2", ROOT / "results" / "pilot" / "rawnet2" / "g711_alaw"),
)
COLORS = (figstyle.INK, figstyle.ACCENT, figstyle.GREEN)
SEEDS = (0, 1, 2)
CONTRASTS = ("d_ch", "d_int")
LABELS = (r"$\Delta_{\rm ch}$" + "\n(channel effect)",
          r"$\Delta_{\rm int}$" + "\n(interaction)")


def _load(folder: Path, model: str, seed: int) -> dict:
    path = folder / f"fourcell_{model}_g711_alaw_s{seed}.json"
    data = json.loads(path.read_text())
    if data.get("synthetic"):
        raise SystemExit(f"{path} is synthetic and must not be plotted")
    return data


def main() -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))

    for i, (name, label) in enumerate(zip(CONTRASTS, LABELS)):
        for j, ((model, _pretty, folder), colour) in enumerate(zip(MODELS, COLORS)):
            vals = [_load(folder, model, s)["bootstrap"]["point"][name]
                    for s in SEEDS]
            x = i + (j - 1) * 0.22
            ax.scatter([x] * len(vals), vals, s=16, color=colour, zorder=3)
            mean = sum(vals) / len(vals)
            ax.plot([x - 0.07, x + 0.07], [mean, mean], color=colour, lw=2.2,
                    zorder=2)

    ax.axhline(0, color=figstyle.SPINE, lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_ylabel("EER points")
    figstyle.clean(ax, grid="y")
    for (model, pretty, _folder), colour in zip(MODELS, COLORS):
        ax.scatter([], [], s=16, color=colour, label=pretty)
    figstyle.legend_above(ax, ncol=3)

    fig.tight_layout()
    out = ROOT / "figures" / "fig-architectures.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    figstyle.save(fig, out, pdf=False)
    print(out)


if __name__ == "__main__":
    main()
