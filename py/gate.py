"""The pre-registered decision rule.

Written before any training run (see docs/pre-registration.md).  The rule is
deliberately mechanical: a thesis that decides after seeing the numbers which
threshold it meant is not a test.
"""
from __future__ import annotations

from typing import Dict

from . import config


def decide(bootstrap_result: Dict[str, object]) -> Dict[str, object]:
    point = bootstrap_result["point"]
    ci = bootstrap_result["ci"]
    d_int = float(point["d_int"])
    ci_lo, ci_hi = [float(x) for x in ci["d_int"]]
    d_acc = abs(float(point["d_acc"]))
    d_ch = abs(float(point["d_ch"]))

    exceeds_main = d_int > max(d_acc, d_ch)
    ci_excludes_zero = ci_lo > 0.0

    if d_int >= config.GATE_GO_EER_POINTS and ci_excludes_zero and exceeds_main:
        verdict = "GO"
        reason = (
            "interaction is at least "
            f"{config.GATE_GO_EER_POINTS} points, its CI excludes zero, "
            "and it exceeds both main effects"
        )
    elif d_int < config.GATE_NOGO_EER_POINTS:
        verdict = "NO-GO"
        reason = (
            "interaction is below "
            f"{config.GATE_NOGO_EER_POINTS} points: the shifts are additive"
        )
    else:
        verdict = "INCONCLUSIVE"
        if not ci_excludes_zero:
            reason = "interaction CI includes zero"
        elif not exceeds_main:
            reason = "interaction does not exceed the larger main effect"
        else:
            reason = "interaction is above the null threshold but below the GO threshold"

    return {
        "verdict": verdict,
        "reason": reason,
        "d_int": d_int,
        "d_int_ci": [ci_lo, ci_hi],
        "d_acc": float(point["d_acc"]),
        "d_ch": float(point["d_ch"]),
        "thresholds": {
            "go": config.GATE_GO_EER_POINTS,
            "no_go": config.GATE_NOGO_EER_POINTS,
        },
        "checks": {
            "above_go_threshold": d_int >= config.GATE_GO_EER_POINTS,
            "ci_excludes_zero": ci_excludes_zero,
            "exceeds_main_effects": exceeds_main,
            "below_no_go_threshold": d_int < config.GATE_NOGO_EER_POINTS,
        },
        "secondary_gate": {
            "threshold": config.GATE_SECONDARY_EER_POINTS,
            "note": "accent-aware augmentation must reproduce a >=3 point EER "
                    "gain in cell C vs A; measured by the training comparison",
        },
    }
