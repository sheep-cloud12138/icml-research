"""Aggregate E70 controlled-English folds with fold-clustered intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


CONDITIONS = ("RR", "CR", "RC", "CC")
INTERFACES = ("cc", "cr", "rc", "rr")
ROOT = Path("research/results")
PATHS = [ROOT / "e70_controlled_nl.json"] + [
    ROOT / f"e70_controlled_nl_fold{fold}.json" for fold in range(1, 5)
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
    folds = [int(run["rows"][0]["fold"]) for run in runs]
    if folds != list(range(5)):
        raise ValueError(f"expected folds 0--4, got {folds}")

    per_fold = {}
    for fold, run in zip(folds, runs):
        per_fold[fold] = {}
        for condition in CONDITIONS:
            selected = [row for row in run["rows"] if row["condition"] == condition]
            per_fold[fold][condition] = {
                interface: {
                    metric: float(np.mean([row["test"][interface][metric] for row in selected]))
                    for metric in ("balanced", "unknown")
                }
                for interface in INTERFACES
            }

    aggregate = {
        condition: {
            interface: {
                metric: float(np.mean([per_fold[fold][condition][interface][metric] for fold in folds]))
                for metric in ("balanced", "unknown")
            }
            for interface in INTERFACES
        }
        for condition in CONDITIONS
    }

    def paired(condition_a: str, condition_b: str, interface: str, metric: str) -> dict:
        values = np.array([
            per_fold[fold][condition_a][interface][metric]
            - per_fold[fold][condition_b][interface][metric]
            for fold in folds
        ])
        return {**bootstrap_mean(values), "folds": values.tolist()}

    out = {
        "scope": "Pythia-70M controlled English; fold 0 pre-registered, folds 1--4 post-hoc",
        "folds": folds,
        "per_fold": {str(fold): per_fold[fold] for fold in folds},
        "aggregate": aggregate,
        "rc_minus_cr_cc": {
            metric: paired("RC", "CR", "cc", metric) for metric in ("balanced", "unknown")
        },
        "cc_minus_rr_cc": {
            metric: paired("CC", "RR", "cc", metric) for metric in ("balanced", "unknown")
        },
    }
    path = ROOT / "e70_controlled_nl_fivefold.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
