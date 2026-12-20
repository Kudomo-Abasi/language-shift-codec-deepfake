#!/usr/bin/env python3
"""Advisor review 2 (2026-12-20), items 4, 6, 11 and 12.

Full scale (the per-seed result JSONs, which keep point estimates and
speaker-bootstrap intervals but not per-utterance scores):
  * pooled interaction per detector: inverse-variance fixed effect and
    DerSimonian-Laird random effects over seeds, SE read from each seed's
    95% percentile interval (width / 3.92, an approximation that is stated);
  * across-seed t interval (df = 2);
  * Holm adjustment across the three detectors that train;
  * corrected min t-DCF: the shipped sweep never evaluated the trivial
    "flag nothing" operating point, whose normalised cost is exactly 1, so the
    corrected value is min(reported, 1) and needs no scores.

Reduced scale (per-utterance score dumps of the full-scale MelCNN and LCNN
checkpoints on the retained MLAAD-tiny split, G.711 A-law, three seeds):
  * nested bootstrap: seeds resampled, then books within each seed's matched
    and shifted cells;
  * book-level permutation test of the interaction (language-group labels
    permuted across test books, independently per seed);
  * calibration: Cllr, min Cllr (PAV), ECE, temperature scaling fitted on
    cell A and applied unchanged to B, C, D;
  * error rates at two fixed thresholds (0.5, and the cell-A EER threshold);
  * DET curves.

    python3 scripts/review2/inference.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from py import metrics  # noqa: E402

OUT = ROOT / "results/review2"
FIG = ROOT / "figures"
RNG = np.random.default_rng(20261220)
MODELS = {"melcnn": "MelCNN", "lcnn": "LCNN", "rawnet2": "RawNet2",
          "aasist": "AASIST"}


# ----------------------------------------------------------------- metrics
def fast_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Same definition as py.metrics.eer (threshold after each score group,
    argmin |FAR-FRR|, mean of the two), vectorised for the resampling loops."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    n_pos, n_neg = y.sum(), (1 - y).sum()
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    far = fp[last] / max(n_neg, 1)
    frr = 1.0 - tp[last] / max(n_pos, 1)
    i = int(np.argmin(np.abs(far - frr)))
    return float(100.0 * (far[i] + frr[i]) / 2.0)


def eer_threshold(scores, labels) -> float:
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    far = fp[last] / max((1 - y).sum(), 1)
    frr = 1.0 - tp[last] / max(y.sum(), 1)
    i = int(np.argmin(np.abs(far - frr)))
    return float(s[last[i]])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def cllr(llr, y):
    """y = 1 spoof (target of the countermeasure), natural-log LLRs."""
    tar, non = llr[y == 1], llr[y == 0]
    c_t = np.mean(np.logaddexp(0, -tar)) / math.log(2)
    c_n = np.mean(np.logaddexp(0, non)) / math.log(2)
    return float(0.5 * (c_t + c_n))


def min_cllr(scores, y):
    """Cllr after the optimal monotone (PAV) recalibration."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
    post = iso.fit_transform(scores, y)
    prior_logodds = math.log(y.mean() / (1 - y.mean()))
    return cllr(logit(post) - prior_logodds, y)


def min_dcf(scores, y, p_spoof):
    """Normalised minimum DCF with unit costs at spoof prior p_spoof; both
    trivial systems are included, so 1.0 is the best a detector that
    ignores its input can do."""
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    p_miss = np.r_[1.0, 1.0 - tp[last] / max(yy.sum(), 1)]
    p_fa = np.r_[0.0, fp[last] / max((1 - yy).sum(), 1)]
    cost = p_spoof * p_miss + (1 - p_spoof) * p_fa
    return float(cost.min() / min(p_spoof, 1 - p_spoof))


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def fit_temperature(p, y):
    z = logit(p)

    def nll(t):
        q = 1 / (1 + np.exp(-z / t))
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 50), method="bounded").x)


# --------------------------------------------------------------- full scale
def full_scale():
    rows = {}
    for m in MODELS:
        seeds = []
        for f in sorted((ROOT / f"results/pilot/{m}/g711_alaw").glob("fourcell_*_s*.json")):
            d = json.loads(f.read_text())
            b = d["bootstrap"]
            lo, hi = b["ci"]["d_int"]
            seeds.append({"seed": d["seed"], "d_int": b["point"]["d_int"],
                          "lo": lo, "hi": hi,
                          "p_gt0": b.get("p_d_int_gt_0"),
                          "min_tdcf": {c: d["metrics"][c]["min_tdcf"] for c in "ABCD"}})
        rows[m] = seeds

    pooled = {}
    for m, seeds in rows.items():
        x = np.array([s["d_int"] for s in seeds])
        se = np.array([(s["hi"] - s["lo"]) / 3.92 for s in seeds])
        k = len(x)
        r = {"k": k, "mean": float(x.mean()), "seeds": [float(v) for v in x]}
        if k >= 2:
            sd = float(x.std(ddof=1))
            tcrit = stats.t.ppf(0.975, k - 1)
            r["t_ci"] = [float(x.mean() - tcrit * sd / math.sqrt(k)),
                         float(x.mean() + tcrit * sd / math.sqrt(k))]
            r["t_p"] = float(stats.ttest_1samp(x, 0.0).pvalue)
            w = 1 / se ** 2
            fe = float((w * x).sum() / w.sum())
            q = float((w * (x - fe) ** 2).sum())
            tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
            wr = 1 / (se ** 2 + tau2)
            re = float((wr * x).sum() / wr.sum())
            re_se = math.sqrt(1 / wr.sum())
            r.update({
                "fixed": fe, "fixed_ci": [fe - 1.96 * math.sqrt(1 / w.sum()),
                                          fe + 1.96 * math.sqrt(1 / w.sum())],
                "Q": q, "I2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0,
                "tau": math.sqrt(tau2), "random": re,
                "random_ci": [re - 1.96 * re_se, re + 1.96 * re_se],
                "random_p": float(2 * stats.norm.sf(abs(re / re_se))),
                "sign_p": float(stats.binomtest(int((x < 0).sum()), k, 0.5).pvalue),
            })
        pooled[m] = r

    # Holm across the three detectors that train (AASIST has one seed).
    fam = [m for m in ("melcnn", "lcnn", "rawnet2")]
    ps = sorted(((pooled[m]["random_p"], m) for m in fam))
    running = 0.0
    for i, (p, m) in enumerate(ps):
        adj = min(1.0, (len(ps) - i) * p)
        running = max(running, adj)
        pooled[m]["random_p_holm"] = running

    tdcf = {}
    for m, seeds in rows.items():
        tdcf[m] = {c: {"reported": float(np.mean([s["min_tdcf"][c] for s in seeds])),
                       "corrected": float(np.mean([min(s["min_tdcf"][c], 1.0)
                                                   for s in seeds]))}
                   for c in "ABCD"}
    return {"per_seed": rows, "pooled": pooled, "min_tdcf": tdcf}


# ------------------------------------------------------------ reduced scale
def load_dump(path, codec="g711_alaw"):
    d = json.loads(Path(path).read_text())
    c = d["codecs"][codec]
    out = {}
    for grp in ("matched", "shifted"):
        items = c[grp]
        out[grp] = {
            "y": np.array([it["label"] for it in items]),
            "clean": np.array([it["clean"] for it in items], dtype=float),
            "codec": np.array([it["codec"] for it in items], dtype=float),
            "book": np.array([it["speaker"] for it in items]),
        }
    return out


def cells(dump):
    m, s = dump["matched"], dump["shifted"]
    return {"A": (m["clean"], m["y"]), "B": (m["codec"], m["y"]),
            "C": (s["clean"], s["y"]), "D": (s["codec"], s["y"])}


def d_int_of(m, s):
    A = fast_eer(m["clean"], m["y"]); B = fast_eer(m["codec"], m["y"])
    C = fast_eer(s["clean"], s["y"]); D = fast_eer(s["codec"], s["y"])
    return (D - B) - (C - A)


def take(g, idx):
    return {k: v[idx] for k, v in g.items()}


def book_index(g):
    books = np.unique(g["book"])
    return [np.nonzero(g["book"] == b)[0] for b in books]


def nested_bootstrap(dumps, n=2000):
    pre = [(book_index(d["matched"]), book_index(d["shifted"])) for d in dumps]
    vals = []
    for _ in range(n):
        picks = RNG.integers(0, len(dumps), len(dumps))
        per = []
        for p in picks:
            mb, sb = pre[p]
            mi = np.concatenate([mb[i] for i in RNG.integers(0, len(mb), len(mb))])
            si = np.concatenate([sb[i] for i in RNG.integers(0, len(sb), len(sb))])
            m, s = take(dumps[p]["matched"], mi), take(dumps[p]["shifted"], si)
            if len(np.unique(m["y"])) < 2 or len(np.unique(s["y"])) < 2:
                continue
            per.append(d_int_of(m, s))
        if per:
            vals.append(np.mean(per))
    vals = np.array(vals)
    return {"mean": float(vals.mean()), "ci": [float(np.percentile(vals, 2.5)),
                                               float(np.percentile(vals, 97.5))],
            "p_gt0": float((vals > 0).mean()), "n": len(vals)}


def permutation_test(dumps, n=2000):
    obs = float(np.mean([d_int_of(d["matched"], d["shifted"]) for d in dumps]))
    pools = []
    for d in dumps:
        both = {k: np.concatenate([d["matched"][k], d["shifted"][k]])
                for k in d["matched"]}
        books = np.unique(both["book"])
        n_m = len(np.unique(d["matched"]["book"]))
        pools.append((both, books, n_m))
    null = []
    for _ in range(n):
        per = []
        for both, books, n_m in pools:
            perm = RNG.permutation(books)
            mset = set(perm[:n_m])
            mask = np.array([b in mset for b in both["book"]])
            m, s = take(both, np.nonzero(mask)[0]), take(both, np.nonzero(~mask)[0])
            if len(np.unique(m["y"])) < 2 or len(np.unique(s["y"])) < 2:
                continue
            per.append(d_int_of(m, s))
        if per:
            null.append(np.mean(per))
    null = np.array(null)
    p = float((np.abs(null) >= abs(obs)).mean())
    return {"observed": obs, "p_two_sided": p, "n": len(null),
            "null_sd": float(null.std())}


def calibration(dumps):
    out = []
    for seed, d in enumerate(dumps):
        c = cells(d)
        pA, yA = c["A"]
        T = fit_temperature(pA, yA)
        thrA = eer_threshold(pA, yA)
        for name, (p, y) in c.items():
            z = logit(p)
            pT = 1 / (1 + np.exp(-z / T))
            out.append({
                "seed": seed, "cell": name, "eer": fast_eer(p, y),
                "cllr": cllr(z, y), "min_cllr": min_cllr(p, y),
                "ece": ece(p, y), "ece_T": ece(pT, y), "cllr_T": cllr(z / T, y),
                "T": T,
                "min_dcf_50": min_dcf(p, y, 0.5),
                "min_dcf_05": min_dcf(p, y, 0.05),
                # fixed thresholds: FAR = bona fide flagged as spoof,
                # FRR = spoof accepted as bona fide (countermeasure view)
                "far_05": float((p[y == 0] >= 0.5).mean()),
                "frr_05": float((p[y == 1] < 0.5).mean()),
                "far_thrA": float((p[y == 0] >= thrA).mean()),
                "frr_thrA": float((p[y == 1] < thrA).mean()),
            })
    return out


def summarise_cal(rows):
    keys = ["eer", "cllr", "min_cllr", "ece", "ece_T", "cllr_T", "far_05",
            "frr_05", "far_thrA", "frr_thrA", "min_dcf_50", "min_dcf_05", "T"]
    out = {}
    for cell in "ABCD":
        sub = [r for r in rows if r["cell"] == cell]
        out[cell] = {k: [float(np.mean([r[k] for r in sub])),
                         float(np.std([r[k] for r in sub], ddof=1)) if len(sub) > 1 else 0.0]
                     for k in keys}
    return out


def det_figure(dumps_by_model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT.parent / "scripts"))
    try:
        import figstyle
        figstyle.use(13)
    except Exception:
        pass
    ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    fig, axes = plt.subplots(1, len(dumps_by_model), figsize=(8.4, 5.0),
                             sharey=True)
    colours = {"A": "#1f3a5f", "B": "#c0504d", "C": "#4f81bd", "D": "#e3a33b"}
    labels = {"A": "A matched, clean", "B": "B matched, G.711",
              "C": "C shifted, clean", "D": "D shifted, G.711"}
    for ax, (model, dumps) in zip(np.atleast_1d(axes), dumps_by_model.items()):
        for cell in "ABCD":
            for k, d in enumerate(dumps):
                p, y = cells(d)[cell]
                thr = np.unique(p)
                far = np.array([(p[y == 0] >= t).mean() for t in thr])
                frr = np.array([(p[y == 1] < t).mean() for t in thr])
                ok = (far > 0) & (frr > 0) & (far < 1) & (frr < 1)
                ax.plot(stats.norm.ppf(far[ok]), stats.norm.ppf(frr[ok]),
                        color=colours[cell], lw=1.6, alpha=0.9 if k == 0 else 0.45,
                        label=labels[cell] if k == 0 else None)
        t = stats.norm.ppf(ticks)
        ax.set_xticks(t); ax.set_xticklabels([f"{int(v*100)}" for v in ticks])
        ax.set_yticks(t); ax.set_yticklabels([f"{int(v*100)}" for v in ticks])
        ax.set_xlim(t[0], stats.norm.ppf(0.6)); ax.set_ylim(t[0], stats.norm.ppf(0.6))
        ax.plot([t[0], 1], [t[0], 1], color="#999999", lw=0.8, ls=":")
        ax.set_title(MODELS[model], fontsize=13)
        ax.set_xlabel("Bona fide flagged as spoof (%)", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(True, lw=0.4, alpha=0.5)
    np.atleast_1d(axes)[0].set_ylabel("Spoof accepted as bona fide (%)", fontsize=12)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=11, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"full_scale": full_scale()}

    dumps, sweeps = {}, {}
    for m in ("melcnn", "lcnn"):
        paths = [OUT / f"scores/{m}_full_s{s}_codecs.json" for s in (0, 1, 2)]
        if all(p.exists() for p in paths):
            dumps[m] = [load_dump(p) for p in paths]
            sweeps.setdefault(m, {})
            for codec in ("g711_alaw", "g711_ulaw", "opus_16k"):
                ds_c = [load_dump(p, codec) for p in paths]
                sweeps[m][codec] = {
                    "cells": [{c: fast_eer(*cells(d)[c]) for c in "ABCD"} for d in ds_c],
                    "d_int": [d_int_of(d["matched"], d["shifted"]) for d in ds_c],
                }
    # validate the vectorised EER against the shipped implementation
    for m, ds in dumps.items():
        for cell, (p, y) in cells(ds[0]).items():
            a, b = fast_eer(p, y), metrics.eer(p, y)
            assert abs(a - b) < 1e-9, (m, cell, a, b)

    red = {}
    for m, ds in dumps.items():
        red[m] = {
            "cells": [{c: fast_eer(*cells(d)[c]) for c in "ABCD"} for d in ds],
            "d_int": [d_int_of(d["matched"], d["shifted"]) for d in ds],
            "nested_bootstrap": nested_bootstrap(ds),
            "permutation": permutation_test(ds),
            "calibration": summarise_cal(calibration(ds)),
        }
    res["reduced_scale"] = red
    res["codec_sweep"] = sweeps
    if dumps:
        det_figure(dumps, FIG / "fig-det-curves.png")
    (OUT / "inference.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["full_scale"]["pooled"], indent=1))
    print(json.dumps(res["full_scale"]["min_tdcf"], indent=1))
    for m, r in red.items():
        print(m, "cells", r["cells"], "d_int", r["d_int"])
        print(" nested", r["nested_bootstrap"], "\n perm", r["permutation"])
        for c, v in r["calibration"].items():
            print(" ", c, {k: round(x[0], 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
