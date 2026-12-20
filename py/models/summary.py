"""Parameter counts and a rough MAC estimate, recorded with every run.

The paper reports this table so a reader can judge whether a result is a
property of the architecture family or of model size.
"""
from __future__ import annotations

import json
from typing import Dict

import torch

from . import REGISTRY


def parameter_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_table(crop_samples: int = 64_000) -> Dict[str, dict]:
    table = {}
    for name, cls in REGISTRY.items():
        m = cls()
        m.eval()
        with torch.no_grad():
            out = m(torch.zeros(1, crop_samples))
        table[name] = {
            "parameters": parameter_count(m),
            "output_shape": list(out.shape),
            "input_samples": crop_samples,
        }
    return table


if __name__ == "__main__":
    print(json.dumps(model_table(), indent=2))
