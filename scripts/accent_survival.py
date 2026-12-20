"""V4-134 — how much of the accent (language) signal survives in MLAAD-tiny fakes.

The pilot's four-cell design treats language as the accent axis: matched = the
training languages, shifted = the held-out ones.  That is only meaningful if a
synthetic utterance still carries the language identity of the recording it was
generated from.  If a generator replaces the accent with its own, then the
"accent" contrast the pilot measured is partly a contrast between generators,
and the limitation must be stated as measured rather than assumed.

The test is deliberately a one-variable one:

    train a language classifier on ORIGINALS of one speaker set, then score

      (a) held-out ORIGINALS   -> what the classifier can do on the source,
      (b) the FAKES of those same held-out speakers -> what survives synthesis.

  (a) is the ceiling.  (b)/(a) is the fraction of the accent signal the fakes
  preserve.  A classifier that cannot tell en from de in clean originals makes
  the question unanswerable, so (a) is reported first and the run is only
  interpreted if it clears 0.75 balanced accuracy.

Speaker = the audiobook a segment came from, the same proxy the pilot uses.  No
speaker appears in both halves.  Labels are never shuffled across speakers.

Features are mean and standard deviation of the 64 log-mel bands over time
(128 dims); the classifier is a balanced logistic regression.  This is a weak
model on purpose: the question is whether the accent signal is present, not
which architecture extracts it best, and a weak model that still transfers
proves more than a strong one that might be fitting generator artefacts.

Run:
    python -m scripts.accent_survival --manifest results/pilot_melcnn/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _features(path: str) -> np.ndarray:
    from py import codecs, features

    try:
        wav, sr = codecs.read_wav(Path(path))
    except Exception:
        wav, sr = codecs.read_wav(codecs.normalise_cached(Path(path)))
    mel = features.log_mel(wav).astype(np.float32)        # (64, T)
    # Static statistics alone let the classifier latch onto the recording
    # channel of an audiobook, which does not transfer to a book it has not
    # seen.  The first difference carries the spectral *movement* of the
    # language, so the classifier has a cue that survives a change of speaker.
    delta = np.diff(mel, axis=1) if mel.shape[1] > 1 else np.zeros_like(mel[:, :1])
    return np.concatenate([
        mel.mean(axis=1), mel.std(axis=1),
        delta.mean(axis=1), delta.std(axis=1),
    ])


def _load(manifest: Path) -> list[dict]:
    with open(manifest, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"empty manifest: {manifest}")
    return rows


def _split_speakers(rows: list[dict], test_fraction: float, seed: int):
    """Speaker-disjoint split, stratified by language on the original rows."""
    rng = random.Random(seed)
    by_lang: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for r in rows:
        if r["label"] != "0":
            continue
        key = (r["speaker"], r["lang"])
        if key in seen:
            continue
        seen.add(key)
        by_lang[r["lang"]].append(r["speaker"])

    test_speakers: set[str] = set()
    for lang, speakers in sorted(by_lang.items()):
        speakers = sorted(set(speakers))
        rng.shuffle(speakers)
        k = max(1, int(round(len(speakers) * test_fraction)))
        test_speakers.update(speakers[:k])
    return test_speakers


def _bootstrap_acc(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray,
                   n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Speaker-level bootstrap of balanced accuracy (speakers resampled)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        accs.append(_balanced_accuracy(y_true[idx], y_pred[idx]))
    return float(np.mean(accs)), float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    recalls = [(y_pred[y_true == c] == c).mean() for c in classes]
    return float(np.mean(recalls))


def _mel_item(args):
    """Worker: cached log-mel for one path, cropped/padded to a fixed width."""
    from py import features

    path, crop_frames = args
    mel = np.load(features.cached_mel(Path(path))).astype(np.float32)
    if mel.shape[1] > crop_frames:
        mel = mel[:, :crop_frames]
    elif mel.shape[1] < crop_frames:
        mel = np.pad(mel, ((0, 0), (0, crop_frames - mel.shape[1])))
    return mel


class MelSet:
    """Dataset over cached mels; module-level so DataLoader workers can pickle it."""

    def __init__(self, idx, labels, paths, crop_frames):
        self.idx = np.asarray(idx)
        self.labels = labels
        self.paths = paths
        self.crop_frames = crop_frames

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        import torch

        j = int(self.idx[i])
        return torch.from_numpy(_mel_item((self.paths[j], self.crop_frames))), int(self.labels[j])


def _train_cnn(rows, train_idx, val_idx, feats_paths, args):
    """Train MelCNN to tell en from de on originals; return the fitted model.

    The linear model on frame statistics could not separate the two languages
    across unseen audiobooks (balanced accuracy 0.63 on held-out originals), so
    the accent ceiling was unmeasurable with it.  The CNN reads the whole
    spectrogram, not its moments, and is the model the pilot already uses.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    from py.models.melcnn import MelCNN
    from py import features

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def loader(idx, labels, train):
        ds = MelSet(idx, labels, feats_paths, args.crop_frames)
        # num_workers=0: workers are re-spawned every epoch and their startup
        # dominated the epoch time on this machine (34 s with 2 workers against
        # 3 s without, for the same batches).  The mels are already cached, so
        # there is nothing for a worker to hide.
        return DataLoader(ds, batch_size=args.batch_size,
                          shuffle=train, num_workers=0, drop_last=False)

    def score(model, idx, labels):
        model.eval()
        preds = []
        with torch.no_grad():
            for mel, _ in loader(idx, labels, False):
                preds.append(model(mel.to(device)).argmax(1).cpu().numpy())
        return np.concatenate(preds)

    labels = np.array([0 if r["lang"] == "en" else 1 for r in rows])
    model = MelCNN(n_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.cnn_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    tl = loader(train_idx, labels, True)
    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for mel, y in tl:
            mel, y = mel.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(mel), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()) * len(y)
            seen += len(y)
        sched.step()
        acc = _balanced_accuracy(labels[val_idx], score(model, val_idx, labels))
        print(f"  epoch {epoch}: loss {total / max(seen, 1):.4f} val_bal_acc {acc:.4f}",
              flush=True)
        if acc > best:
            best = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, score, best, device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/pilot_melcnn/manifest.csv")
    ap.add_argument("--out", default="results/accent_survival.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test-fraction", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0,
                    help="debug: keep at most N rows per (label, lang) cell")
    ap.add_argument("--model", choices=["linear", "cnn"], default="linear",
                    help="linear statistics model, or the pilot's MelCNN")
    ap.add_argument("--level", choices=["utterance", "speaker"], default="utterance",
                    help="linear only: classify per utterance, or pool each speaker's "
                         "utterances into one row (accent is a speaker property)")
    ap.add_argument("--epochs", type=int, default=12, help="cnn only")
    ap.add_argument("--batch-size", type=int, default=32, help="cnn only")
    ap.add_argument("--crop-frames", type=int, default=300, help="cnn only")
    ap.add_argument("--cnn-lr", type=float, default=1e-3, help="cnn only")
    ap.add_argument("--val-fraction", type=float, default=0.15,
                    help="cnn only: speakers held out of training for early stopping")
    args = ap.parse_args()

    import torch  # noqa: F401  (features.log_mel uses torch; import in parent only)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = _load(Path(args.manifest))
    if args.limit:
        rng = random.Random(args.seed)
        by_cell: dict[tuple, list[dict]] = defaultdict(list)
        for r in rows:
            by_cell[(r["label"], r["lang"])].append(r)
        rows = []
        for cell in sorted(by_cell):
            picked = by_cell[cell]
            rng.shuffle(picked)
            rows.extend(picked[: args.limit])
    test_speakers = _split_speakers(rows, args.test_fraction, args.seed)

    print(f"speakers: {len({r['speaker'] for r in rows})}, "
          f"held out: {len(test_speakers)}", flush=True)
    print(f"utterances: {len(rows)}", flush=True)

    paths = [r["path"] for r in rows]
    feats = None
    if args.model == "linear":
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            feats = np.stack(list(ex.map(_features, paths, chunksize=64)))
        print(f"features: {feats.shape}", flush=True)

    y = np.array([0 if r["lang"] == "en" else 1 for r in rows])       # 0=en, 1=de
    is_fake = np.array([r["label"] == "1" for r in rows])
    speaker = np.array([r["speaker"] for r in rows])
    generator = np.array([r["generator"] for r in rows])
    held = np.isin(speaker, list(test_speakers))

    train_idx = np.flatnonzero(~held & ~is_fake)
    orig_test = np.flatnonzero(held & ~is_fake)
    fake_test = np.flatnonzero(held & is_fake)
    print(f"train originals {len(train_idx)}, held-out originals {len(orig_test)}, "
          f"held-out fakes {len(fake_test)}", flush=True)

    if args.model == "linear":
        X = feats
        if args.level == "speaker":
            # One row per speaker: the mean of its utterances' feature vectors.
            # Accent belongs to a speaker, and 43 of the 76 held-out speakers
            # have fewer than five utterances, so scoring them one utterance at
            # a time measures the utterance, not the accent.
            keys = np.array([f"{sp}|{lbl}" for sp, lbl in zip(speaker, is_fake)])
            uniq = sorted(set(keys))
            idx_of = {k: i for i, k in enumerate(uniq)}
            pooled = np.zeros((len(uniq), X.shape[1]), dtype=np.float32)
            counts = np.zeros(len(uniq), dtype=np.int32)
            for row, k in zip(X, keys):
                pooled[idx_of[k]] += row
                counts[idx_of[k]] += 1
            X = pooled / counts[:, None]
            first = {}
            for r, k in zip(rows, keys):
                first.setdefault(k, r)
            speaker = np.array([first[k]["speaker"] for k in uniq])
            is_fake = np.array([first[k]["label"] == "1" for k in uniq])
            y = np.array([0 if first[k]["lang"] == "en" else 1 for k in uniq])
            held = np.isin(speaker, list(test_speakers))
            train_idx = np.flatnonzero(~held & ~is_fake)
            orig_test = np.flatnonzero(held & ~is_fake)
            fake_test = np.flatnonzero(held & is_fake)
            print(f"speaker level: train {len(train_idx)}, orig {len(orig_test)}, "
                  f"fake {len(fake_test)}", flush=True)

        def fit_and_score(train_y: np.ndarray):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
            )
            clf.fit(X[train_idx], train_y)
            return clf

        clf = fit_and_score(y[train_idx])
        p_orig = clf.predict(X[orig_test])
        p_fake = clf.predict(X[fake_test])

        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(y[train_idx])
        acc_perm = _balanced_accuracy(
            y[fake_test], fit_and_score(perm).predict(X[fake_test]))
        val_acc = None
    else:
        # A slice of the training SPEAKERS is the early-stopping set; the
        # held-out speakers never enter training in any form.
        train_spk = sorted(set(speaker[train_idx]))
        rng = np.random.default_rng(args.seed)
        rng.shuffle(train_spk)
        k = max(1, int(round(len(train_spk) * args.val_fraction)))
        val_spk = set(train_spk[:k])
        fit_idx = np.array([i for i in train_idx if speaker[i] not in val_spk])
        val_idx = np.array([i for i in train_idx if speaker[i] in val_spk])
        print(f"cnn train {len(fit_idx)} / val {len(val_idx)} originals", flush=True)
        model, score, val_acc, device = _train_cnn(rows, fit_idx, val_idx, paths, args)
        p_orig = score(model, orig_test, y)
        p_fake = score(model, fake_test, y)
        acc_perm = float("nan")

    acc_orig = _balanced_accuracy(y[orig_test], p_orig)
    acc_fake = _balanced_accuracy(y[fake_test], p_fake)
    _, lo_o, hi_o = _bootstrap_acc(y[orig_test], p_orig, speaker[orig_test], seed=args.seed)
    _, lo_f, hi_f = _bootstrap_acc(y[fake_test], p_fake, speaker[fake_test], seed=args.seed)

    per_gen = {}
    gen_slice = generator[fake_test] if args.model == "cnn" or args.level == "utterance" else None
    for g in sorted(set(gen_slice)) if gen_slice is not None else []:
        sel = gen_slice == g
        if sel.sum() < 20:
            continue
        per_gen[g] = {
            "n": int(sel.sum()),
            "balanced_accuracy": round(_balanced_accuracy(y[fake_test][sel], p_fake[sel]), 4),
        }

    result = {
        "manifest": args.manifest,
        "model": args.model,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "counts": {
            "train_originals": int(len(train_idx)),
            "heldout_originals": int(len(orig_test)),
            "heldout_fakes": int(len(fake_test)),
            "heldout_speakers": len(test_speakers),
        },
        "originals_heldout": {
            "balanced_accuracy": round(acc_orig, 4),
            "ci95": [round(lo_o, 4), round(hi_o, 4)],
        },
        "fakes_heldout": {
            "balanced_accuracy": round(acc_fake, 4),
            "ci95": [round(lo_f, 4), round(hi_f, 4)],
        },
        "signal_survival_fraction": round(acc_fake / acc_orig, 4) if acc_orig > 0 else None,
        "label_permuted_control": (
            {"fakes_balanced_accuracy": round(acc_perm, 4)}
            if acc_perm == acc_perm else {"run": "cnn: not run (retraining cost)"}
        ),
        "early_stopping_val_balanced_accuracy": (
            round(val_acc, 4) if val_acc is not None else None
        ),
        "per_generator": per_gen,
        "interpretation_gate": (
            "originals balanced accuracy must clear 0.75 before the fake number "
            "is read; below that the classifier is not measuring language"
        ),
        "device": "mps" if args.model == "cnn" else "cpu",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
