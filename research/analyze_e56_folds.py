"""Aggregate E56 multi-token-name Pythia folds with fold-clustered intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


CONDITIONS = ("RR", "CR", "CC")
INTERFACES = ("cc", "cr", "rc", "rr")
ROOT = Path("research/results")
PATHS = [ROOT / "e56_pythia_lexical_fold0" / "e56_pythia_lexical.json"] + [
    ROOT / f"e56_pythia_lexical_fold{fold}" / "e56_pythia_lexical.json"
    for fold in range(1, 5)
]


def bootstrap_mean(values: np.ndarray, draws: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    samples = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
    }


def main():
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in PATHS]
    folds = [int(run["fold"]) for run in runs]
    if folds != list(range(5)):
        raise ValueError(f"expected folds 0--4, got {folds}")

    per_fold = {}
    for fold, run in zip(folds, runs):
        per_fold[fold] = {}
        for condition in CONDITIONS:
            selected = [row for row in run["rows"] if row["condition"] == condition]
            per_fold[fold][condition] = {
                interface: float(np.mean([row["test"][interface]["balanced"] for row in selected]))
                for interface in INTERFACES
            }

    aggregate = {
        condition: {
            interface: float(np.mean([per_fold[fold][condition][interface] for fold in folds]))
            for interface in INTERFACES
        }
        for condition in CONDITIONS
    }
    fact_gap = {
        condition: float(
            np.mean([aggregate[condition][key] for key in ("cc", "cr")])
            - np.mean([aggregate[condition][key] for key in ("rc", "rr")])
        )
        for condition in CONDITIONS
    }

    def paired(condition_a: str, condition_b: str) -> dict:
        values = np.array([
            per_fold[fold][condition_a]["cc"] - per_fold[fold][condition_b]["cc"]
            for fold in folds
        ])
        return {**bootstrap_mean(values), "folds": values.tolist()}

    def cr_fact_gap() -> dict:
        values = np.array([
            np.mean([per_fold[fold]["CR"][key] for key in ("cc", "cr")])
            - np.mean([per_fold[fold]["CR"][key] for key in ("rc", "rr")])
            for fold in folds
        ])
        return {**bootstrap_mean(values), "folds": values.tolist()}

    fold_status = {}
    for fold in folds:
        cr = per_fold[fold]["CR"]
        rr = per_fold[fold]["RR"]
        cc = per_fold[fold]["CC"]
        preserve = float(np.mean([cr["cc"], cr["cr"]]))
        randomize = float(np.mean([cr["rc"], cr["rr"]]))
        fold_status[str(fold)] = {
            "E56-P1": bool(cr["cc"] - rr["cc"] >= 0.03),
            "E56-P2": bool(preserve - randomize >= 0.10),
            "E56-P3": bool(abs(cr["cc"] - cr["cr"]) <= 0.05),
            "E56-P4": bool(cr["cc"] > rr["cc"] and cc["cc"] > rr["cc"]),
        }

    out = {
        "scope": "Pythia-70M multi-token-name follow-up; all five folds exploratory",
        "folds": folds,
        "per_fold": {str(fold): per_fold[fold] for fold in folds},
        "aggregate": aggregate,
        "fact_gap": fact_gap,
        "cr_minus_rr_cc": paired("CR", "RR"),
        "cr_minus_cc_cc": paired("CR", "CC"),
        "cc_minus_rr_cc": paired("CC", "RR"),
        "cr_fact_gap": cr_fact_gap(),
        "prediction_status_by_fold": fold_status,
        "prediction_pass_count": {
            prediction: sum(result[prediction] for result in fold_status.values())
            for prediction in ("E56-P1", "E56-P2", "E56-P3", "E56-P4")
        },
    }
    path = ROOT / "e56_pythia_lexical_fivefold.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
