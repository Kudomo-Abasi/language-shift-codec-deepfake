#!/usr/bin/env python3
"""Turn a score dump into the reviewer's secondary analyses (F-4, F-5, F-7, F-18).

One dump holds every cell's per-utterance clean and channel score, so every
analysis below is computed from exactly the same detections -- no model is
re-run here.

  * d-prime and rank d-prime (F-4).  Rank d-prime is sqrt(2)*Phi^-1(AUC), so
    it agrees with AUC by construction; the raw-score d-prime is reported
    beside it to show the interaction is not an artefact of one metric's
    non-linearity.  The thesis text must state the coupling rather than
    present the two as independent confirmation.
  * Hierarchical bootstrap (F-5): books (speaker clusters) are resampled, then
    utterances within each drawn book, so the two levels of dependence are
    both in the interval.  Compare with the plain speaker-cluster bootstrap.
  * Fixed-threshold FAR/FRR/HTER (F-7, F-18): the Cell-A equal-error
    threshold is frozen and applied unchanged to B, C and D, plus a
    per-generator and per-language breakdown at that threshold.
  * Score histograms per cell, for the figure the reviewers asked for.

    python3 scripts/recompute/analyze_scores.py results/recompute/scores/x.json \
        --out results/recompute/analysis/x.json --markdown results/recompute/analysis/x.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py.metrics import all_metrics  # noqa: E402

CELL_KEYS = {"A": ("matched", "clean"), "B": ("matched", "codec"),
             "C": ("shifted", "clean"), "D": ("shifted", "codec")}


def fast_eer(scores, labels):
    """Vectorised equal-error rate in percent; same sweep as py.metrics.eer."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores)[::-1]
    s, y = scores[order], labels[order]
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    cum_fp = np.cumsum(y == 0)
    cum_tp = np.cumsum(y == 1)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    far = cum_fp[last] / n_neg
    frr = 1.0 - cum_tp[last] / n_pos
    i = int(np.argmin(np.abs(far - frr)))
    return float(100.0 * (far[i] + frr[i]) / 2.0)


def eer_threshold(scores, labels):
    """The score threshold where FAR and FRR are closest, in the `eer` sweep."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores)[::-1]
    s, y = scores[order], labels[order]
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    cum_fp = np.cumsum(y == 0)
    cum_tp = np.cumsum(y == 1)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    far = cum_fp[last] / n_neg
    frr = 1.0 - cum_tp[last] / n_pos
    i = int(np.argmin(np.abs(far - frr)))
    return float(s[i]), float(far[i]), float(frr[i])


def dprime(scores, labels):
    """Raw-score d-prime: mean separation in pooled within-class SD units."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    sp, bo = scores[labels == 1], scores[labels == 0]
    if len(sp) < 2 or len(bo) < 2:
        return float("nan")
    var = (np.var(sp, ddof=1) + np.var(bo, ddof=1)) / 2.0
    return float((np.mean(sp) - np.mean(bo)) / np.sqrt(max(var, 1e-12)))


def rank_dprime(auc):
    """d-prime implied by AUC under the binormal model: sqrt(2)*Phi^-1(AUC)."""
    auc = float(np.clip(auc, 1e-6, 1 - 1e-6))
    return float(np.sqrt(2.0) * NormalDist().inv_cdf(auc))


def items_for(dump, cell):
    group, key = CELL_KEYS[cell]
    return [{"speaker": it["speaker"], "label": int(it["label"]),
             "score": float(it[key]), "generator": it.get("generator"),
             "lang": it.get("lang")} for it in dump[group]]


def cell_metrics(items):
    scores = [it["score"] for it in items]
    labels = [it["label"] for it in items]
    out = all_metrics(scores, labels)
    out["dprime"] = dprime(scores, labels)
    out["rank_dprime"] = rank_dprime(out["auc"])
    return out


def far_frr_at(items, threshold):
    labels = np.asarray([it["label"] for it in items])
    scores = np.asarray([it["score"] for it in items])
    flag = scores >= threshold          # flagged as spoof
    far = float(flag[labels == 0].mean()) if (labels == 0).any() else float("nan")
    frr = float((~flag[labels == 1]).mean()) if (labels == 1).any() else float("nan")
    return far, frr, (far + frr) / 2.0


def grouped_breakdown(items, threshold, field):
    groups = defaultdict(list)
    for it in items:
        groups[str(it.get(field))].append(it)
    out = {}
    for name, grp in sorted(groups.items()):
        far, frr, hter = far_frr_at(grp, threshold)
        row = {"n": len(grp), "n_spoof": sum(it["label"] == 1 for it in grp),
               "n_bona": sum(it["label"] == 0 for it in grp),
               "far": far, "frr": frr, "hter": hter}
        if row["n_spoof"] and row["n_bona"]:
            row["eer"] = fast_eer([it["score"] for it in grp],
                                  [it["label"] for it in grp])
        out[name] = row
    return out


def histogram(items, bins=20, z_from=None):
    scores = np.asarray([it["score"] for it in items])
    labels = np.asarray([it["label"] for it in items])
    mu, sd = z_from if z_from else (scores.mean(), scores.std() or 1.0)
    z = (scores - mu) / sd
    edges = np.linspace(-4, 4, bins + 1)
    bona, _ = np.histogram(z[labels == 0], bins=edges)
    spoof, _ = np.histogram(z[labels == 1], bins=edges)
    return {"bin_edges": edges.tolist(), "bona": bona.tolist(),
            "spoof": spoof.tolist(), "z_mean": float(mu), "z_sd": float(sd)}


def _hier_sample(by_book, books, rng):
    picked = rng.choice(books, size=len(books), replace=True)
    out = []
    for b in picked:
        utts = by_book[b]
        idx = rng.integers(0, len(utts), size=len(utts))
        out.extend(utts[i] for i in idx)
    return out


def hierarchical_bootstrap(cells, n_resamples=1000, seed=0):
    """Resample books, then utterances within each drawn book."""
    rng = np.random.default_rng(seed)
    books = {c: sorted({it["speaker"] for it in cells[c]}) for c in "ABCD"}
    by_book = {c: defaultdict(list) for c in "ABCD"}
    for c in "ABCD":
        for it in cells[c]:
            by_book[c][it["speaker"]].append(it)

    def draw(c):
        return _hier_sample(by_book[c], books[c], rng)

    point = {c: fast_eer([i["score"] for i in cells[c]],
                         [i["label"] for i in cells[c]]) for c in "ABCD"}
    point["d_int"] = (point["D"] - point["B"]) - (point["C"] - point["A"])
    vals = {k: [] for k in ("A", "B", "C", "D", "d_acc", "d_ch", "d_int")}
    skipped = 0
    for _ in range(n_resamples):
        a, b, c_, d = draw("A"), draw("B"), draw("C"), draw("D")
        if any({i["label"] for i in x} != {0, 1} for x in (a, b, c_, d)):
            skipped += 1
            continue
        ea, eb = fast_eer([i["score"] for i in a], [i["label"] for i in a]), \
            fast_eer([i["score"] for i in b], [i["label"] for i in b])
        ec, ed = fast_eer([i["score"] for i in c_], [i["label"] for i in c_]), \
            fast_eer([i["score"] for i in d], [i["label"] for i in d])
        vals["A"].append(ea); vals["B"].append(eb)
        vals["C"].append(ec); vals["D"].append(ed)
        vals["d_acc"].append(ec - ea)
        vals["d_ch"].append(eb - ea)
        vals["d_int"].append((ed - eb) - (ec - ea))
    out = {"point": point, "n_resamples": n_resamples, "n_skipped": skipped,
           "n_books": {c: len(books[c]) for c in "ABCD"}, "ci": {}}
    for k, v in vals.items():
        arr = np.asarray(v)
        out["ci"][k] = [float(np.percentile(arr, 2.5)),
                        float(np.percentile(arr, 97.5))] if len(arr) else None
    arr = np.asarray(vals["d_int"])
    out["p_d_int_gt_0"] = float(np.mean(arr > 0)) if len(arr) else None
    return out


def speaker_bootstrap(cells, n_resamples=1000, seed=0):
    """The pre-registered cluster bootstrap, repeated here for comparison."""
    rng = np.random.default_rng(seed)
    books = {c: sorted({it["speaker"] for it in cells[c]}) for c in "ABCD"}
    by_book = {c: defaultdict(list) for c in "ABCD"}
    for c in "ABCD":
        for it in cells[c]:
            by_book[c][it["speaker"]].append(it)
    draws = []
    for _ in range(n_resamples):
        vals = {}
        ok = True
        for c in "ABCD":
            picked = rng.choice(books[c], size=len(books[c]), replace=True)
            sample = [it for b in picked for it in by_book[c][b]]
            if len({it["label"] for it in sample}) < 2:
                ok = False
                break
            vals[c] = fast_eer([i["score"] for i in sample],
                               [i["label"] for i in sample])
        if ok:
            draws.append((vals["D"] - vals["B"]) - (vals["C"] - vals["A"]))
    arr = np.asarray(draws)
    return {"n_resamples": len(arr),
            "ci_d_int": [float(np.percentile(arr, 2.5)),
                         float(np.percentile(arr, 97.5))],
            "p_d_int_gt_0": float(np.mean(arr > 0))}


def book_balanced(cells, per_book=9, n_draws=200, seed=0):
    """F-15 sensitivity: equalise books, since utterance counts vary 1..2475.

    Two views.  `macro` averages each book's own EER (every book one vote).
    `capped` repeatedly samples at most `per_book` utterances from every book
    and recomputes the cells, so a 2,475-utterance book cannot dominate the
    pooled number.
    """
    rng = np.random.default_rng(seed)
    by_book = {}
    for c in "ABCD":
        d = defaultdict(list)
        for it in cells[c]:
            d[it["speaker"]].append(it)
        by_book[c] = d
    macro = {}
    for c in "ABCD":
        eers = [fast_eer([i["score"] for i in utts], [i["label"] for i in utts])
                for utts in by_book[c].values()
                if len({i["label"] for i in utts}) == 2]
        macro[c] = float(np.mean(eers)) if eers else float("nan")
    macro["d_int"] = (macro["D"] - macro["B"]) - (macro["C"] - macro["A"])

    draws = []
    for _ in range(n_draws):
        vals = {}
        ok = True
        for c in "ABCD":
            sample = []
            for utts in by_book[c].values():
                k = min(len(utts), per_book)
                idx = rng.choice(len(utts), size=k, replace=False)
                sample.extend(utts[i] for i in idx)
            if len({i["label"] for i in sample}) < 2:
                ok = False
                break
            vals[c] = fast_eer([i["score"] for i in sample],
                               [i["label"] for i in sample])
        if ok:
            vals["d_int"] = (vals["D"] - vals["B"]) - (vals["C"] - vals["A"])
            draws.append(vals)
    ci = {}
    for k in ("A", "B", "C", "D", "d_int"):
        arr = np.asarray([d[k] for d in draws])
        ci[k] = ([float(np.percentile(arr, 2.5)),
                  float(np.percentile(arr, 97.5))] if len(arr) else None)
    return {"per_book": per_book, "macro": macro,
            "capped_mean": {k: float(np.mean([d[k] for d in draws]))
                            for k in ("A", "B", "C", "D", "d_int")},
            "capped_ci": ci, "n_draws": len(draws)}


def analyze_condition(dump, resamples):
    cells = {c: items_for(dump, c) for c in "ABCD"}
    metrics = {c: cell_metrics(cells[c]) for c in "ABCD"}
    d_int = ((metrics["D"]["dprime"] - metrics["B"]["dprime"])
             - (metrics["C"]["dprime"] - metrics["A"]["dprime"]))
    rd_int = ((metrics["D"]["rank_dprime"] - metrics["B"]["rank_dprime"])
              - (metrics["C"]["rank_dprime"] - metrics["A"]["rank_dprime"]))
    threshold, far0, frr0 = eer_threshold(
        [it["score"] for it in cells["A"]], [it["label"] for it in cells["A"]])
    fixed = {}
    for c in "ABCD":
        far, frr, hter = far_frr_at(cells[c], threshold)
        fixed[c] = {"far": far, "frr": frr, "hter": hter}
    per_gen = {c: grouped_breakdown(cells[c], threshold, "generator")
               for c in "ABCD"}
    per_lang = {c: grouped_breakdown(cells[c], threshold, "lang") for c in "ABCD"}
    mu = np.mean([it["score"] for c in "ABCD" for it in cells[c]])
    sd = np.std([it["score"] for c in "ABCD" for it in cells[c]]) or 1.0
    hists = {c: histogram(cells[c], z_from=(mu, sd)) for c in "ABCD"}
    return {
        "metrics": metrics,
        "dprime": {c: metrics[c]["dprime"] for c in "ABCD"} | {
            "d_acc": metrics["C"]["dprime"] - metrics["A"]["dprime"],
            "d_ch": metrics["B"]["dprime"] - metrics["A"]["dprime"],
            "d_int": d_int},
        "rank_dprime": {c: metrics[c]["rank_dprime"] for c in "ABCD"} | {
            "d_int": rd_int},
        "operating_point": {"cell": "A", "threshold": threshold,
                            "far": far0, "frr": frr0},
        "hter_fixed": fixed,
        "per_generator": per_gen,
        "per_language": per_lang,
        "histograms": hists,
        "book_balanced": book_balanced(cells),
        "hierarchical_bootstrap": hierarchical_bootstrap(cells, resamples),
        "speaker_bootstrap": speaker_bootstrap(cells, resamples),
    }


def markdown(source, out):
    lines = [f"# Score analysis -- {Path(source).name}", ""]
    for codec, cond in out["conditions"].items():
        m, hb, sb = cond["metrics"], cond["hierarchical_bootstrap"], cond["speaker_bootstrap"]
        lines.append(f"## {codec}")
        lines.append("")
        lines.append("| cell | EER | AUC | d-prime | rank d-prime | FAR@A | FRR@A | HTER@A |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for c in "ABCD":
            f = cond["hter_fixed"][c]
            lines.append(
                f"| {c} | {m[c]['eer']:.2f} | {m[c]['auc']:.4f} | "
                f"{m[c]['dprime']:.2f} | {m[c]['rank_dprime']:.2f} | "
                f"{100*f['far']:.2f} | {100*f['frr']:.2f} | {100*f['hter']:.2f} |")
        lines.append("")
        lines.append(f"- d-prime interaction: {cond['dprime']['d_int']:+.3f} "
                     f"(rank-scale {cond['rank_dprime']['d_int']:+.3f})")
        lines.append(f"- hierarchical bootstrap d_int CI: "
                     f"[{hb['ci']['d_int'][0]:+.2f}, {hb['ci']['d_int'][1]:+.2f}], "
                     f"P(>0) = {hb['p_d_int_gt_0']:.3f}")
        lines.append(f"- speaker bootstrap d_int CI: "
                     f"[{sb['ci_d_int'][0]:+.2f}, {sb['ci_d_int'][1]:+.2f}], "
                     f"P(>0) = {sb['p_d_int_gt_0']:.3f}")
        bb = cond["book_balanced"]
        lines.append(f"- book-balanced d_int: macro {bb['macro']['d_int']:+.2f}, "
                     f"capped-{bb['per_book']} {bb['capped_mean']['d_int']:+.2f} "
                     f"CI [{bb['capped_ci']['d_int'][0]:+.2f}, "
                     f"{bb['capped_ci']['d_int'][1]:+.2f}]")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", required=True)
    ap.add_argument("--markdown", default=None)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    dump = json.loads(Path(args.dump).read_text())
    out = {
        "source": args.dump, "model": dump.get("model"),
        "checkpoint": dump.get("checkpoint"), "corpus": dump.get("corpus"),
        "seed": dump.get("seed"), "loss": dump.get("loss", 0.0),
        "conditions": {},
    }
    for codec, cond in dump["codecs"].items():
        print("analysing", codec, flush=True)
        out["conditions"][codec] = analyze_condition(cond, args.resamples)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)
    if args.markdown:
        md = Path(args.markdown)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(markdown(args.dump, out))
        print("wrote", md)


if __name__ == "__main__":
    main()
