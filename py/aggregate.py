"""Turn result JSON files into the paper's tables."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from . import config

# Directories whose numbers must never reach a table: runs that were re-run
# because their corpus was incomplete.  Their JSON stays on disk as evidence,
# but nothing downstream may read it.
ARCHIVED = re.compile(r"(partial|_void|_invalid)")


def collect(results_dir: Path) -> List[dict]:
    out = []
    for p in sorted(Path(results_dir).rglob("*.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if ARCHIVED.search(str(p)):
            continue                        # void runs, kept only for the record
        if isinstance(data, dict) and "gate" in data:
            data["_source"] = str(p)
            out.append(data)
    return out


def four_cell_table(results: List[dict]) -> str:
    lines = [
        "| corpus | codec | model | A | B | C | D | Δacc | Δch | Δint | 95% CI (Δint) | verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        m = r["metrics"]
        b = r["bootstrap"]["point"]
        ci = r["bootstrap"]["ci"]["d_int"]
        lines.append(
            f"| {r.get('corpus','')} | {r.get('codec','')} | {r.get('model','')} | "
            f"{m['A']['eer']:.2f} | {m['B']['eer']:.2f} | "
            f"{m['C']['eer']:.2f} | {m['D']['eer']:.2f} | "
            f"{b['d_acc']:+.2f} | {b['d_ch']:+.2f} | {b['d_int']:+.2f} | "
            f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | {r['gate']['verdict']} |"
        )
    return "\n".join(lines)


def write_csv(results: List[dict], path: Path) -> None:
    rows = []
    for r in results:
        m = r["metrics"]
        b = r["bootstrap"]["point"]
        ci = r["bootstrap"]["ci"]["d_int"]
        rows.append({
            "corpus": r.get("corpus", ""),
            "codec": r.get("codec", ""), "model": r.get("model", ""),
            "A": m["A"]["eer"], "B": m["B"]["eer"],
            "C": m["C"]["eer"], "D": m["D"]["eer"],
            "d_acc": b["d_acc"], "d_ch": b["d_ch"], "d_int": b["d_int"],
            "d_int_ci_lo": ci[0], "d_int_ci_hi": ci[1],
            "verdict": r["gate"]["verdict"],
        })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["codec"])
        w.writeheader()
        w.writerows(rows)


def _mean_sd(vals: List[float]):
    """Mean and sample sd; sd is 0.0 for a single seed rather than an error."""
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, var ** 0.5


def seed_summary(results: List[dict]) -> List[dict]:
    """Collapse the per-seed rows into one mean/sd row per (model, codec).

    The pre-registered primary outcome is the mean over seeds, so this is the
    table the paper reports.  The spread is the sample sd across seeds; a
    seed-level sd is *not* the pre-registered speaker-bootstrap CI, and both
    are reported side by side rather than one standing in for the other.
    """
    # Grouped by corpus as well as detector: the MLAAD-tiny pilot and the
    # paired full-scale run are different experiments, and averaging their
    # seeds together would report a "6-seed" mean that no single corpus
    # produced.
    groups: Dict[tuple, List[dict]] = {}
    for r in results:
        groups.setdefault((r.get("corpus") or "unknown", r.get("model", ""),
                           r.get("codec", "")), []).append(r)

    out = []
    for (corpus, model, codec), rs in sorted(groups.items()):
        if any(r.get("synthetic") for r in rs):
            continue          # the dry run is an instrument check, never a result
        rs = sorted(rs, key=lambda r: r.get("seed", 0))
        cells, contrasts = {}, {}
        for cell in "ABCD":
            cells[cell] = _mean_sd([r["metrics"][cell]["eer"] for r in rs])
        for key in ("d_acc", "d_ch", "d_int"):
            contrasts[key] = _mean_sd(
                [r["bootstrap"]["point"][key] for r in rs])
        lo = min(r["bootstrap"]["ci"]["d_int"][0] for r in rs)
        hi = max(r["bootstrap"]["ci"]["d_int"][1] for r in rs)
        verdicts = sorted({r["gate"]["verdict"] for r in rs})
        out.append({
            "corpus": corpus, "model": model, "codec": codec, "seeds": len(rs),
            "A": cells["A"], "B": cells["B"], "C": cells["C"], "D": cells["D"],
            "d_acc": contrasts["d_acc"], "d_ch": contrasts["d_ch"],
            "d_int": contrasts["d_int"], "ci_lo": lo, "ci_hi": hi,
            "verdict":
                verdicts[0] if len(verdicts) == 1 else "MIXED:" + "/".join(verdicts),
        })
    return out


def seed_table(rows: List[dict]) -> str:
    lines = [
        "| corpus | model | codec | seeds | A | B | C | D | Δacc | Δch | Δint | per-seed CI (Δint) | verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['corpus']} | {r['model']} | {r['codec']} | {r['seeds']} | "
            + " | ".join(f"{r[c][0]:.2f}±{r[c][1]:.2f}" for c in "ABCD")
            + " | "
            + " | ".join(f"{r[k][0]:+.2f}±{r[k][1]:.2f}"
                         for k in ("d_acc", "d_ch", "d_int"))
            + f" | [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['verdict']} |"
        )
    return "\n".join(lines)


def write_seed_csv(rows: List[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "model", "codec", "seeds",
                    "A_mean", "A_sd", "B_mean", "B_sd",
                    "C_mean", "C_sd", "D_mean", "D_sd",
                    "d_acc_mean", "d_acc_sd", "d_ch_mean", "d_ch_sd",
                    "d_int_mean", "d_int_sd",
                    "ci_lo", "ci_hi", "verdict"])
        for r in rows:
            row = [r["corpus"], r["model"], r["codec"], r["seeds"]]
            for c in "ABCD":
                row += [round(r[c][0], 4), round(r[c][1], 4)]
            for k in ("d_acc", "d_ch", "d_int"):
                row += [round(r[k][0], 4), round(r[k][1], 4)]
            row += [round(r["ci_lo"], 4), round(r["ci_hi"], 4), r["verdict"]]
            w.writerow(row)


if __name__ == "__main__":
    rs = collect(config.RESULTS_DIR)
    print(four_cell_table(rs))
    write_csv(rs, config.RESULTS_DIR / "summary.csv")
    rows = seed_summary(rs)
    print()
    print(seed_table(rows))
    write_seed_csv(rows, config.RESULTS_DIR / "summary_seeds.csv")
