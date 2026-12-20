"""What the codec does to the demo's scores, drawn rather than screenshotted.

The demo page is captured twice, once per channel, but a reader comparing two
screenshots has to diff three-digit numbers by eye -- and the numbers that
matter are at the *bottom* of both lists, so neither capture ever shows one
utterance on both channels. This figure reads the two score files the demo
wrote and draws each utterance's clean and codec score as the two ends of one
line, so a move is a length rather than a subtraction.

True labels come from scanning the local corpus, the same way the demo picks
its rows -- not from the filenames and not typed by hand.

    python3 scripts/plot_demo_movement.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "demo" / "shots"
OUT = ROOT / "figures"

sys.path.insert(0, str(ROOT))
from py import manifests  # noqa: E402

NAVY = "#1b3a6b"
GREEN = "#2e7d4f"
MUTED = "#8a8f98"

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})


def main():
    clean = json.loads((SHOTS / "scores-clean.json").read_text())["scores"]
    codec = json.loads((SHOTS / "scores-codec.json").read_text())["scores"]
    labels = {r.utt_id: r.label for r in
              manifests.scan_mlaad_tiny(ROOT / "data" / "mlaad_tiny")}

    utts = [u for u in clean if u in codec and u in labels]
    if len(utts) != len(clean):
        raise SystemExit("a scored utterance has no label: refusing to guess")

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.set_xlim(-0.42, 1.42)
    ax.set_ylim(-0.04, 1.06)

    for u in utts:
        a, b = clean[u]["melcnn"], codec[u]["melcnn"]
        real = labels[u] == 0
        ax.plot([0, 1], [a, b], color=GREEN if real else NAVY,
                lw=1.1, alpha=0.85 if real else 0.45, zorder=2)
        ax.scatter([0, 1], [a, b], s=16, color=GREEN if real else NAVY,
                   alpha=0.9 if real else 0.5, zorder=3, linewidths=0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["clean", "G.711 A-law"], fontsize=12.2)
    ax.set_xlim(-0.42, 1.42)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=10.8)
    ax.set_ylabel("MelCNN spoof probability", fontsize=12.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18, zorder=0)

    # Two legend entries, drawn from the same colours as the lines. Above the
    # axes: inside the plot every corner is crossed by a line.
    ax.plot([], [], color=GREEN, lw=1.4, label="true label: bona fide")
    ax.plot([], [], color=NAVY, lw=1.4, alpha=0.55, label="true label: spoof")
    ax.legend(frameon=False, fontsize=10.8, loc="lower center",
              bbox_to_anchor=(0.5, 1.005), ncol=2, handlelength=1.6,
              columnspacing=1.6)

    ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(1.40, 0.52, "0.5 = spoof threshold", ha="right", va="bottom",
            fontsize=9.7, color=MUTED)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig-demo-movement.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)

    moved = sum(1 for u in utts if labels[u] == 0
                and clean[u]["melcnn"] < 0.5 <= codec[u]["melcnn"])
    print(f"drew {len(utts)} utterances; {moved} bona-fide rows cross 0.5 "
          f"under the codec")


if __name__ == "__main__":
    main()
