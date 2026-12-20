"""Four-cell evaluation.

The only thing this module must guarantee is that A/B and C/D contain
*identical utterances* and differ only in the channel.  It scores each record
once on its clean file and once on its transcoded twin, keyed by utt_id, and
refuses to proceed if the keys do not line up.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from . import codecs, config, gate, stats
from .data_audio import make_loader
from .manifests import Record
from .metrics import all_metrics


@torch.no_grad()
def score_records(model, records: Sequence[Record], device: torch.device,
                  path_fn: Optional[Callable[[Record], Path]] = None,
                  batch_size: int = config.BATCH_SIZE,
                  feature: str = "wave") -> Dict[str, dict]:
    loader = make_loader(records, batch_size=batch_size, train=False,
                         balanced=False, path_fn=path_fn, feature=feature)
    out: Dict[str, dict] = {}
    model.eval()
    for wave, label, utt_ids in loader:
        logits = model(wave.to(device))
        probs = logits.softmax(dim=1)[:, 1].detach().cpu().numpy()
        for utt, prob, lab in zip(utt_ids, probs, label.numpy()):
            out[str(utt)] = {"score": float(prob), "label": int(lab)}
    return out


def _pair_cells(clean: Dict[str, dict], codec: Dict[str, dict],
                records: Sequence[Record]) -> List[stats.Item]:
    items: List[stats.Item] = []
    missing = []
    for r in records:
        if r.utt_id not in clean or r.utt_id not in codec:
            missing.append(r.utt_id)
            continue
        items.append({
            "speaker": r.speaker, "utt_id": r.utt_id,
            "label": clean[r.utt_id]["label"],
            "clean": clean[r.utt_id]["score"],
            "codec": codec[r.utt_id]["score"],
        })
    if missing:
        raise RuntimeError(f"{len(missing)} records missing a channel twin "
                           f"(first: {missing[0]})")
    return items


def evaluate_four_cell(model, matched: Sequence[Record], shifted: Sequence[Record],
                       device: torch.device, codec: str = "g711_alaw",
                       codec_seed: int = 0,
                       n_resamples: int = config.BOOTSTRAP_RESAMPLES,
                       seed: int = 0, feature: str = "wave") -> Dict[str, object]:
    clean_fn = lambda r: codecs.normalise_cached(Path(r.path))
    codec_fn = lambda r: codecs.channel_path(Path(r.path), codec, seed=codec_seed)

    matched_clean = score_records(model, matched, device, clean_fn, feature=feature)
    matched_codec = score_records(model, matched, device, codec_fn, feature=feature)
    shifted_clean = score_records(model, shifted, device, clean_fn, feature=feature)
    shifted_codec = score_records(model, shifted, device, codec_fn, feature=feature)

    matched_items = _pair_cells(matched_clean, matched_codec, matched)
    shifted_items = _pair_cells(shifted_clean, shifted_codec, shifted)

    boot = stats.four_cell_bootstrap(matched_items, shifted_items,
                                     n_resamples=n_resamples, seed=seed)
    decision = gate.decide(boot)

    per_cell = {
        "A": all_metrics([it["clean"] for it in matched_items],
                         [it["label"] for it in matched_items]),
        "B": all_metrics([it["codec"] for it in matched_items],
                         [it["label"] for it in matched_items]),
        "C": all_metrics([it["clean"] for it in shifted_items],
                         [it["label"] for it in shifted_items]),
        "D": all_metrics([it["codec"] for it in shifted_items],
                         [it["label"] for it in shifted_items]),
    }

    return {
        "codec": codec,
        "cells": {c: config.CELL_DESCRIPTION[c] for c in config.CELLS},
        "metrics": per_cell,
        "bootstrap": {k: v for k, v in boot.items() if k != "samples"},
        "gate": decision,
        "n_matched_utterances": len(matched_items),
        "n_shifted_utterances": len(shifted_items),
    }


def per_dataset_breakdown(items: Sequence[stats.Item],
                          records: Sequence[Record]) -> Dict[str, dict]:
    """EER per corpus and per accent group, for the appendix table."""
    by_utt = {r.utt_id: r for r in records}
    buckets: Dict[str, List[dict]] = {}
    for it in items:
        rec = by_utt.get(it["utt_id"])
        if rec is None:
            continue
        buckets.setdefault(f"dataset:{rec.dataset}", []).append(it)
        buckets.setdefault(f"accent:{rec.accent or rec.lang or 'unknown'}", []).append(it)
    out: Dict[str, dict] = {}
    for name, group in buckets.items():
        labels = [it["label"] for it in group]
        if len(set(labels)) < 2:
            continue
        out[name] = {
            "clean": all_metrics([it["clean"] for it in group], labels),
            "codec": all_metrics([it["codec"] for it in group], labels),
        }
    return out


def write_result(result: Dict[str, object], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
