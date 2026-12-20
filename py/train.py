"""Training loop.

Every run writes its exact configuration next to its checkpoint, so a result
in the paper can be traced to one JSON file.  The loop is intentionally plain:
the thesis compares conditions, and a fancier optimiser would have to be
justified in both arms.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .data_audio import make_loader
from .manifests import Record
from .metrics import eer
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    scores, labels = [], []
    for wave, label, _ in loader:
        logits = model(wave.to(device))
        prob = logits.softmax(dim=1)[:, 1]
        scores.extend(prob.detach().cpu().numpy().tolist())
        labels.extend(label.numpy().astype(int).tolist())
    if len(set(labels)) < 2:
        return {"eer": float("nan"), "n": len(labels)}
    return {"eer": eer(scores, labels), "n": len(labels)}


def train_one(model_name: str, train_records: Sequence[Record],
              val_records: Sequence[Record], out_dir: Path,
              seed: int = 0, epochs: int = config.EPOCHS,
              batch_size: int = config.BATCH_SIZE, lr: float = config.LR,
              weight_decay: float = config.WEIGHT_DECAY,
              num_workers: int = 0, device: Optional[str] = None,
              arm: str = "clean",
              patience: int = config.EARLY_STOP_PATIENCE,
              feature: str = "wave",
              augment: bool = False,
              crop_samples: int = config.CROP_SAMPLES,
              recipe: str = "pipeline") -> Dict[str, object]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(model_name).to(device)
    official = recipe == "official"
    train_loader = make_loader(train_records, batch_size=batch_size, train=True,
                               seed=seed, num_workers=num_workers,
                               feature=feature, augment=augment,
                               crop_samples=crop_samples,
                               balanced=not official)
    if official:
        # clovaai/aasist main.py + config/AASIST.conf: Adam(1e-4, wd 1e-4),
        # cosine annealing per step down to 5e-6, cross-entropy weighted
        # 0.1 spoof / 0.9 bona fide instead of class-balanced sampling, no
        # gradient clipping. Here class 0 is bona fide and class 1 spoof.
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                               weight_decay=weight_decay, amsgrad=False)
        total_steps = max(1, epochs * len(train_loader))
        lr_min = 5e-6
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: lr_min / lr + (1 - lr_min / lr) * 0.5 * (
                1 + np.cos(np.pi * min(step, total_steps) / total_steps)))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.9, 0.1], device=device))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
    val_loader = make_loader(val_records, batch_size=batch_size, train=False,
                             seed=seed, num_workers=num_workers,
                             feature=feature, crop_samples=crop_samples)

    run_config = {
        "model": model_name, "seed": seed, "arm": arm, "epochs": epochs,
        "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
        "device": str(device), "n_train": len(train_records),
        "n_val": len(val_records), "torch": torch.__version__,
        "feature": feature, "augment": augment,
        "crop_samples": crop_samples, "sample_rate": config.SAMPLE_RATE,
        "recipe": recipe,
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2))

    best_eer = float("inf")
    best_state = None
    history: List[dict] = []
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        total, seen = 0.0, 0
        for wave, label, _ in train_loader:
            wave, label = wave.to(device), label.long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(wave), label)
            loss.backward()
            if not official:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if official:
                sched.step()
            total += float(loss.item()) * len(label)
            seen += len(label)
        if not official:
            sched.step()

        val = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "loss": total / max(seen, 1),
                        "val_eer": val["eer"]})
        print(f"  epoch {epoch}: loss {total / max(seen, 1):.4f} "
              f"val_eer {val['eer']:.2f}", flush=True)
        if val["eer"] == val["eer"] and val["eer"] < best_eer:
            best_eer = val["eer"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            # Saved on every improvement, so a run cut short (a rented box
            # running out of credit) still leaves its best checkpoint.
            torch.save(best_state, out_dir / "best.pt")
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    if best_state is not None:
        torch.save(best_state, out_dir / "best.pt")
    result = {
        "config": run_config,
        "best_val_eer": best_eer,
        "epochs_run": len(history),
        "history": history,
        "checkpoint": str(out_dir / "best.pt") if best_state is not None else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def load_checkpoint(model_name: str, path: Path, device: Optional[str] = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(model_name)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model, device


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aasist")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "train"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = ap.parse_args()
    print("This entry point needs manifests; use scripts/run_all.sh instead.")
