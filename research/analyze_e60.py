"""Combine the seed-0 and seed-1/2 runs of E60."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "research" / "results"


def load_rows():
    rows = []
    for name in ("e60_proofwriter_scale_seed0.json", "e60_proofwriter_scale_seed12.json"):
        path = ROOT / name
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    return rows


def summarize(rows):
    out = {}
    for condition in ("RR", "CR"):
        out[condition] = {}
        selected = [row for row in rows if row["condition"] == condition]
        for interface in ("canonical", "random"):
            metrics = [row["test"][interface] for row in selected]
            out[condition][interface] = {
                "n": len(selected),
                "balanced": float(np.mean([m["balanced"] for m in metrics])),
                "balanced_sd": float(np.std([m["balanced"] for m in metrics], ddof=1)),
                "recalls": {
                    label: float(np.mean([m["recalls"][label] for m in metrics]))
                    for label in ("TRUE", "FALSE", "UNKNOWN")
                },
                "unknown_to_false": float(np.mean([m["unknown_to_false"] for m in metrics])),
            }
    return out


def main():
    rows = load_rows()
    summary = summarize(rows)
    cr_rr = {
        "matched_random_balanced": (
            summary["CR"]["random"]["balanced"] - summary["RR"]["random"]["balanced"]
        ),
        "common_canonical_balanced": (
            summary["CR"]["canonical"]["balanced"] - summary["RR"]["canonical"]["balanced"]
        ),
        "unknown_recall_random": (
            summary["CR"]["random"]["recalls"]["UNKNOWN"]
            - summary["RR"]["random"]["recalls"]["UNKNOWN"]
        ),
        "unknown_to_false_random": (
            summary["CR"]["random"]["unknown_to_false"]
            - summary["RR"]["random"]["unknown_to_false"]
        ),
    }
    payload = {
        "scope": "large balanced ProofWriter subset; premise order only; entity names fixed",
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "rows": rows,
        "summary": summary,
        "cr_minus_rr": cr_rr,
    }
    (ROOT / "e60_proofwriter_scale.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"summary": summary, "cr_minus_rr": cr_rr}, indent=2))


if __name__ == "__main__":
    main()
