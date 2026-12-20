"""Model comparison: every detector on the same four-cell design.

Reads the per-seed four-cell JSON files written by py.pilot / py.run and
produces, without any hand-typed number:

    results/model_comparison.csv     one row per (corpus, model, arm, seed)
    results/model_comparison.md      the tables the thesis quotes
    figures/fig-cells-by-model.pdf   EER in each cell, mean +- sd over seeds
    figures/fig-effects-ci.pdf       the three contrasts with their intervals
    figures/fig-training-curves.pdf  validation EER per epoch, per detector
    figures/fig-auc-cells.pdf        AUC per cell
    figures/fig-seed-spread.pdf      per-seed interaction, to show the spread

Ranking rule, fixed before the table was read: higher total accuracy is not
comparable across the four cells because they contain different amounts of
each class, so the ranking metric is **mean EER over the four cells** (lower
is better), and the tie-break is that mean's standard deviation across seeds
(lower is more stable).  The worst-cell EER is reported alongside because a
detector that is excellent on A and broken on D is not usable regardless of
its mean.

The model ranking is post hoc: the pre-registration names MelCNN as the
primary detector, it does not name a winner.  Every table here says so.
"""
from __future__ import annotations

import csv
import json
import statistics
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ARCHIVED = re.compile(r"(partial|_void|_invalid)")

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import figstyle  # noqa: E402

figstyle.use(13)   # review 2 (2026-12-20): readable at full text width

ROOT = Path(__file__).resolve().parent.parent
CELLS = ("A", "B", "C", "D")
CELL_LABELS = ("A\nmatched,\nclean", "B\nmatched,\nG.711",
               "C\nshifted,\nclean", "D\nshifted,\nG.711")
MODEL_STYLE = {
    "melcnn": (figstyle.INK, "o"),
    "lcnn": (figstyle.ACCENT, "s"),
    "rawnet2": (figstyle.GREEN, "^"),
    "aasist": (figstyle.PLUM, "D"),
}
MODEL_NAME = {"melcnn": "MelCNN", "lcnn": "LCNN",
              "rawnet2": "RawNet2", "aasist": "AASIST (unconverged, 1 seed)"}
# AASIST failed its instrument check and ran one seed: it is drawn hollow so it
# never reads as a peer of the three detectors that trained (review 2, item 14).
HOLLOW = {"aasist"}


def load_runs():
    """Every non-synthetic four-cell result, keyed by its own metadata."""
    runs = []
    for path in sorted((ROOT / "results").glob("**/fourcell_*.json")):
        if ARCHIVED.search(str(path.relative_to(ROOT))):
            continue                        # void runs, kept only for the record
        data = json.loads(path.read_text())
        if data.get("synthetic"):
            continue
        data["_path"] = str(path.relative_to(ROOT))
        runs.append(data)
    return runs


def group(rows):
    out = defaultdict(list)
    for r in rows:
        out[(r["corpus"], r["model"], r.get("arm") or "primary",
             r["codec"])].append(r)
    return out


def cell_stats(runs, cell, field="eer"):
    vals = [r["metrics"][cell][field] for r in runs]
    return mean(vals), (pstdev(vals) if len(vals) > 1 else 0.0)


def write_csv(rows):
    path = ROOT / "results" / "model_comparison.csv"
    fields = ["corpus", "model", "arm", "seed", "codec"] + \
             [f"{c}_{m}" for c in CELLS for m in ("eer", "auc", "min_tdcf")] + \
             ["d_acc", "d_ch", "d_int", "d_int_ci_lo", "d_int_ci_hi", "verdict"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["corpus"], r["model"],
                                             r.get("arm") or "", r["seed"])):
            row = {"corpus": r["corpus"], "model": r["model"],
                   "arm": r.get("arm") or "primary", "seed": r["seed"],
                   "codec": r["codec"],
                   "d_acc": r["bootstrap"]["point"]["d_acc"],
                   "d_ch": r["bootstrap"]["point"]["d_ch"],
                   "d_int": r["bootstrap"]["point"]["d_int"],
                   "d_int_ci_lo": r["bootstrap"]["ci"]["d_int"][0],
                   "d_int_ci_hi": r["bootstrap"]["ci"]["d_int"][1],
                   "verdict": r["gate"]["verdict"]}
            for c in CELLS:
                for m in ("eer", "auc", "min_tdcf"):
                    row[f"{c}_{m}"] = r["metrics"][c][m]
            w.writerow(row)
    return path


def main() -> None:
    rows = load_runs()
    if not rows:
        raise SystemExit("no four-cell results found")
    print(f"{len(rows)} four-cell result files "
          f"({sum(1 for r in rows if r.get('synthetic'))} synthetic, skipped)")

    write_csv(rows)
    by = group(rows)

    # ---------------------------------------------------------------- tables
    lines = ["# Model comparison", "",
             "Generated by `scripts/compare_models.py` from the per-seed JSON",
             "files. No number here is typed in by hand.", "",
             "**Ranking rule (fixed before reading the table).** The four cells",
             "hold equal class counts but different difficulty, so overall",
             "accuracy is not comparable across them; the ranking metric is the",
             "**mean EER over the four cells**, tie-broken by its standard",
             "deviation across seeds. Worst-cell EER is reported because a",
             "detector that is excellent on A and broken on D is unusable at any",
             "mean. The ranking is **post hoc** — the pre-registration names",
             "MelCNN as the primary detector, not a winner.", ""]

    ranking = []
    for (corpus, model, arm, codec), runs in sorted(by.items()):
        if arm != "primary":
            continue
        per_seed = []
        for r in runs:
            v = [r["metrics"][c]["eer"] for c in CELLS]
            per_seed.append(mean(v))
        ranking.append((corpus, codec, model, mean(per_seed),
                        pstdev(per_seed) if len(per_seed) > 1 else 0.0,
                        max(mean([r["metrics"][c]["eer"] for r in runs])
                            for c in CELLS), len(runs)))

    for corpus, codec in sorted({(r[0], r[1]) for r in ranking}):
        block = sorted([x for x in ranking if x[0] == corpus and x[1] == codec],
                       key=lambda x: (x[3], x[4]))
        lines += [f"## Ranking — `{corpus}`, `{codec}`", "",
                  "| rank | detector | mean EER over A–D | sd across seeds | worst cell | seeds |",
                  "|---:|---|---:|---:|---:|---:|"]
        for i, (_, _, model, m, sd, worst, n) in enumerate(block, 1):
            lines.append(f"| {i} | {MODEL_NAME.get(model, model)} | {m:.2f} | "
                         f"{sd:.2f} | {worst:.2f} | {n} |")
        lines.append("")

    # Per-cell table, the one the thesis quotes.
    lines += ["## Four cells per detector (EER %, mean ± sd over seeds)", "",
              "| corpus / codec | detector | A matched/clean | B matched/codec | C shifted/clean | D shifted/codec |",
              "|---|---|---:|---:|---:|---:|"]
    for (corpus, model, arm, codec), runs in sorted(by.items()):
        if arm != "primary":
            continue
        cells = [f"{cell_stats(runs, c)[0]:.2f} ± {cell_stats(runs, c)[1]:.2f}"
                 for c in CELLS]
        lines.append(f"| `{corpus}` / `{codec}` | {MODEL_NAME.get(model, model)} | "
                     + " | ".join(cells) + " |")
    lines.append("")

    # Effect table with the interaction interval.
    lines += ["## Contrasts and verdicts", "",
              "Δacc = C−A, Δch = B−A, Δint = (D−B)−(C−A). Positive Δacc means",
              "the shifted accent is harder; positive Δint means the accent",
              "penalty grows under the codec.", "",
              "| corpus / codec | detector | Δacc | Δch | Δint (mean ± sd) | 95 % CI (union over seeds) | verdicts |",
              "|---|---|---:|---:|---:|---|---|"]
    for (corpus, model, arm, codec), runs in sorted(by.items()):
        if arm != "primary":
            continue
        d = lambda k: [r["bootstrap"]["point"][k] for r in runs]  # noqa: E731
        d_int = d("d_int")
        lo = min(r["bootstrap"]["ci"]["d_int"][0] for r in runs)
        hi = max(r["bootstrap"]["ci"]["d_int"][1] for r in runs)
        verdicts = ", ".join(sorted({r["gate"]["verdict"] for r in runs}))
        lines.append(
            f"| `{corpus}` / `{codec}` | {MODEL_NAME.get(model, model)} | "
            f"{mean(d('d_acc')):.2f} | {mean(d('d_ch')):.2f} | "
            f"{mean(d_int):.2f} ± {pstdev(d_int) if len(d_int) > 1 else 0.0:.2f} | "
            f"[{lo:.2f}, {hi:.2f}] | {verdicts} |")
    lines.append("")

    # The two metrics that disagree with EER, in the same cells.
    lines += ["## AUC and min t-DCF per cell (mean over seeds)", "",
              "EER and AUC answer different questions: AUC measures whether the",
              "scores *rank* the two classes, EER measures the separable gap at",
              "the equal-error point. A detector can rank well and still sit on a",
              "bad threshold, and vice versa. min t-DCF adds a deployment cost",
              "ratio, so it is the closest of the three to an operating cost.", "",
              "| corpus / codec | detector | A | B | C | D |",
              "|---|---|---:|---:|---:|---:|"]
    for (corpus, model, arm, codec), runs in sorted(by.items()):
        if arm != "primary":
            continue
        cells = []
        for c in CELLS:
            auc = cell_stats(runs, c, "auc")[0]
            tdcf = cell_stats(runs, c, "min_tdcf")[0]
            cells.append(f"AUC {auc:.3f}<br>t-DCF {tdcf:.3f}")
        lines.append(f"| `{corpus}` / `{codec}` | {MODEL_NAME.get(model, model)} | "
                     + " | ".join(cells) + " |")
    lines.append("")

    (ROOT / "results" / "model_comparison.md").write_text("\n".join(lines) + "\n")

    # --------------------------------------------------------------- figures
    primary = {m: runs for (c, m, a, codec), runs in by.items()
               if c == "mlaad_paired" and a == "primary" and codec == "g711_alaw"}
    order = [m for m in ("melcnn", "lcnn", "rawnet2", "aasist") if m in primary]

    # 1. cells per detector — a dot per detector with its seed spread, not a
    #    bar: the spread is one standard deviation and the reader is comparing
    #    four small numbers, so the mark should be small and the interval visible.
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for i, model in enumerate(order):
        colour, marker = MODEL_STYLE[model]
        means = [cell_stats(primary[model], c)[0] for c in CELLS]
        sds = [cell_stats(primary[model], c)[1] for c in CELLS]
        xs = [j + (i - (len(order) - 1) / 2) * 0.17 for j in range(4)]
        ax.errorbar(xs, means, yerr=sds, fmt=marker, ms=8, color=colour,
                    mfc="white" if model in HOLLOW else colour,
                    elinewidth=1.4, capsize=3, label=MODEL_NAME[model])
    ax.set_xticks(range(4), CELL_LABELS)
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylabel("EER (%)")
    figstyle.clean(ax, grid="y")
    figstyle.legend_above(ax, ncol=4)
    fig.tight_layout()
    figstyle.save(fig, ROOT / "figures" / "fig-cells-by-model", dpi=200)

    # 2. contrasts with the interaction interval
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    keys = ("d_acc", "d_ch", "d_int")
    labels = (r"$\Delta_{\rm lang}$", r"$\Delta_{\rm ch}$", r"$\Delta_{\rm int}$")
    for i, model in enumerate(order):
        colour, marker = MODEL_STYLE[model]
        for j, k in enumerate(keys):
            # one mark per seed, with that seed's speaker-bootstrap interval
            for q, r in enumerate(primary[model]):
                v = r["bootstrap"]["point"][k]
                lo, hi = r["bootstrap"]["ci"][k]
                x = j + (i - (len(order) - 1) / 2) * 0.2 + (q - 1) * 0.045
                ax.errorbar([x], [v], yerr=[[v - lo], [hi - v]], fmt=marker,
                            ms=6.5, color=colour, elinewidth=1.0, capsize=0,
                            mfc="white" if model in HOLLOW else colour,
                            alpha=0.9,
                            label=MODEL_NAME[model] if (j == 0 and q == 0) else None)
    ax.axhline(0, color=figstyle.SPINE, lw=0.8)
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("EER points")
    figstyle.clean(ax, grid="y")
    figstyle.legend_above(ax, ncol=4)
    fig.tight_layout()
    figstyle.save(fig, ROOT / "figures" / "fig-effects-ci", dpi=200)

    # 3. training curves
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.4), sharey=True)
    axes = list(np.ravel(axes))
    for ax, model in zip(axes, order):
        colour, _ = MODEL_STYLE[model]
        for r in primary[model]:
            hist = _training_history(model, r["seed"])
            if hist:
                ax.plot([h["epoch"] for h in hist], [h["val_eer"] for h in hist],
                        lw=1.6, color=colour, alpha=0.85)
        ax.set_title(MODEL_NAME[model])
        ax.set_xlabel("epoch")
        figstyle.clean(ax, grid="y")
    axes[0].set_ylabel("validation EER (%)")
    fig.tight_layout()
    figstyle.save(fig, ROOT / "figures" / "fig-training-curves", dpi=200)

    # 4. AUC per cell — the ranking that EER does not show
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for i, model in enumerate(order):
        colour, marker = MODEL_STYLE[model]
        means = [cell_stats(primary[model], c, "auc")[0] for c in CELLS]
        sds = [cell_stats(primary[model], c, "auc")[1] for c in CELLS]
        xs = [j + (i - (len(order) - 1) / 2) * 0.17 for j in range(4)]
        ax.errorbar(xs, means, yerr=sds, fmt=marker, ms=8, color=colour,
                    mfc="white" if model in HOLLOW else colour,
                    elinewidth=1.4, capsize=3, label=MODEL_NAME[model])
    ax.axhline(0.5, color=figstyle.SPINE, lw=0.7, ls=(0, (3, 2)))
    ax.set_ylim(0.45, 1.02)
    ax.set_xticks(range(4), CELL_LABELS)
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylabel("AUC")
    figstyle.clean(ax, grid="y")
    figstyle.legend_above(ax, ncol=4)
    fig.tight_layout()
    figstyle.save(fig, ROOT / "figures" / "fig-auc-cells", dpi=200)

    # 5. per-seed interaction — the spread that makes a mean untrustworthy
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for model in order:
        colour, marker = MODEL_STYLE[model]
        pts = [r["bootstrap"]["point"]["d_int"] for r in primary[model]]
        ax.plot(range(len(pts)), pts, lw=1.4, marker=marker, ms=8,
                mfc="white" if model in HOLLOW else colour,
                color=colour, label=MODEL_NAME[model])
    ax.axhline(0, color=figstyle.SPINE, lw=0.8)
    ax.set_xticks(range(3), [f"seed {i}" for i in range(3)])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylabel(r"$\Delta_{\rm int}$ (EER points)")
    figstyle.clean(ax, grid="y")
    figstyle.legend_above(ax, ncol=4)
    fig.tight_layout()
    figstyle.save(fig, ROOT / "figures" / "fig-seed-spread", dpi=200)

    # 6. every evaluation metric for every detector (review 2, item 21): EER,
    #    AUC and min t-DCF in the four cells. min t-DCF is drawn after the
    #    correction the review found: the shipped sweep skipped the trivial
    #    operating point, so a value above 1 is capped at 1 (see the thesis's
    #    metrics section for the arithmetic).
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 10.5), sharex=True)
    panels = (("eer", "EER (%)", None), ("auc", "AUC", (0.45, 1.02)),
              ("min_tdcf", "min t-DCF (corrected)", (0, 1.08)))
    for ax, (field, ylabel, ylim) in zip(axes, panels):
        for i, model in enumerate(order):
            colour, marker = MODEL_STYLE[model]
            vals = []
            for c in CELLS:
                xs_ = [r["metrics"][c][field] for r in primary[model]]
                if field == "min_tdcf":
                    xs_ = [min(v, 1.0) for v in xs_]
                vals.append((statistics.mean(xs_),
                             statistics.stdev(xs_) if len(xs_) > 1 else 0.0))
            xs = [j + (i - (len(order) - 1) / 2) * 0.17 for j in range(4)]
            ax.errorbar(xs, [v[0] for v in vals], yerr=[v[1] for v in vals],
                        fmt=marker, ms=7, color=colour, elinewidth=1.2, capsize=2,
                        mfc="white" if model in HOLLOW else colour,
                        label=MODEL_NAME[model])
        ax.set_xticks(range(4), CELL_LABELS)
        ax.set_xlim(-0.45, 3.45)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        figstyle.clean(ax, grid="y")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figstyle.save(fig, ROOT / "figures" / "fig-metrics-by-model", dpi=200)

    print("wrote results/model_comparison.{csv,md} and 6 figure pairs")


def _training_history(model: str, seed: int):
    """Validation history for a run, or None when the file is absent."""
    for base in ("pilot", "instrument_gpu"):
        for p in (ROOT / "results" / base).glob(
                f"**/train_{model}_s{seed}/metrics.json"):
            return json.loads(p.read_text()).get("history")
    return None


if __name__ == "__main__":
    main()
