#!/usr/bin/env python3
"""Re-score existing checkpoints on the MLAAD-tiny four-cell design and dump
per-utterance scores.

The reported mlaad_paired corpus (data/mlaad_full) is no longer on disk, so a
checkpoint's original evaluation split cannot be rebuilt.  The tiny design
(corpus mlaad_tiny) is fully retained: every eval file resolves, the splits
are deterministic, and the four-cell logic is unchanged.  This dumps clean and
channel scores keyed by utterance so the analysis scripts (d-prime, FAR/FRR,
fixed-threshold HTER, per-generator, hierarchical bootstrap) and the codec /
band-limit / VAD controls all run from one scoring pass.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from py import codecs, config, evaluate, manifests, pilot, train  # noqa: E402


def tiny_splits(seed: int, eval_cap: int = 600, train_cap: int = 3000):
    records = manifests.scan_mlaad_tiny(Path(config.DATA_DIR / "mlaad_tiny"))
    sp = pilot.build_splits(records, seed=seed, arm="clean")
    fit = pilot.cap_balanced(sp["fit"], train_cap, seed=seed)
    val = pilot.cap_balanced(sp["val"], eval_cap // 2, seed=seed + 1)
    matched = pilot.cap_balanced(sp["matched"], eval_cap, seed=seed + 2)
    shifted = pilot.cap_balanced(sp["shifted"], eval_cap, seed=seed + 3)
    return fit, val, matched, shifted, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--codecs", default="g711_alaw")
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--feature", default=None,
                    help="mel|wave; defaults by model as in pilot.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fullscale-manifest", default=None,
                    help="score the full-scale paired split instead: rebuild it "
                         "from this run manifest (review 2, item 7); the fakes "
                         "come from scripts/recompute/fetch_fullscale_eval.py")
    args = ap.parse_args()

    t0 = time.time()
    if args.fullscale_manifest:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fetch_fullscale_eval as F
        records = F.records_from(Path(args.fullscale_manifest))
        matched, shifted = F.test_splits(records, args.seed)
        corpus = "mlaad_paired"
    else:
        fit, val, matched, shifted, records = tiny_splits(args.seed, args.eval_cap)
        corpus = "mlaad_tiny"
    feature = args.feature or ("mel" if args.model == "melcnn" else "wave")
    print(f"{len(matched)} matched + {len(shifted)} shifted utterances", flush=True)

    model, device = train.load_checkpoint(args.model, Path(args.checkpoint),
                                          device=args.device)

    clean_fn = lambda r: codecs.normalise_cached(Path(r.path))
    rec_by_utt = {r.utt_id: r for r in records}

    def dump(items):
        out = []
        for it in items:
            rec = rec_by_utt[it["utt_id"]]
            out.append({
                "utt_id": it["utt_id"], "speaker": it["speaker"],
                "label": it["label"], "generator": rec.generator,
                "lang": rec.lang, "clean": it["clean"], "codec": it["codec"],
            })
        return out

    # The clean condition is the same for every channel; score it once.
    print("scoring clean cells", flush=True)
    mc = evaluate.score_records(model, matched, device, clean_fn, feature=feature)
    sc = evaluate.score_records(model, shifted, device, clean_fn, feature=feature)

    results = {"model": args.model, "checkpoint": args.checkpoint,
               "seed": args.seed, "corpus": corpus,
               "feature": feature, "loss": args.loss,
               "n_matched": len(matched), "n_shifted": len(shifted),
               "codecs": {}}
    for codec in [c.strip() for c in args.codecs.split(",") if c.strip()]:
        codec_fn = lambda r: codecs.channel_path(Path(r.path), codec,
                                                 seed=args.seed,
                                                 loss_fraction=args.loss)
        print(f"channel {codec} (loss={args.loss})", flush=True)
        mx = evaluate.score_records(model, matched, device, codec_fn, feature=feature)
        sx = evaluate.score_records(model, shifted, device, codec_fn, feature=feature)
        m_items = evaluate._pair_cells(mc, mx, matched)
        s_items = evaluate._pair_cells(sc, sx, shifted)
        results["codecs"][codec] = {"matched": dump(m_items),
                                    "shifted": dump(s_items)}
        from py.metrics import all_metrics
        per = {c: all_metrics([it[k] for it in grp], [it["label"] for it in grp])
               for c, k, grp in (("A", "clean", m_items), ("B", "codec", m_items),
                                 ("C", "clean", s_items), ("D", "codec", s_items))}
        print(codec, {c: round(per[c]["eer"], 2) for c in "ABCD"}, flush=True)
        results["codecs"][codec]["metrics"] = per

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))
    print(f"wrote {args.out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
