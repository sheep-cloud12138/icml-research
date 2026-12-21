"""E53: model-scale robustness of the symbol/fact training factorial."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import sample_templates
from research.e49_online_augmentation import cluster_bootstrap
from research.e50_dose_response import INTERFACES, predict_interfaces, render_mixed, train_model


ARCHITECTURES = {
    "small": {"width": 64, "layers": 2, "heads": 2, "ff_width": 256, "dropout": 0.05},
    "base": {"width": 128, "layers": 6, "heads": 4, "ff_width": 512, "dropout": 0.05},
    "large": {"width": 256, "layers": 6, "heads": 8, "ff_width": 1024, "dropout": 0.05},
}
CONDITIONS = {
    "RR": (1.0, 1.0),
    "CR": (1.0, 0.0),
    "RC": (0.0, 1.0),
    "CC": (0.0, 0.0),
}


def build_fold_pools(fold):
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)
    test_keys = set(fold_groups[fold])
    val_keys = set(fold_groups[(fold + 1) % 5])
    all_keys = set().union(*(set(fold_groups[index]) for index in range(5)))
    train_keys = all_keys - test_keys - val_keys
    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000,
                    (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300,
                  (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300,
                   (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    train = sample_templates([t for key in train_keys for t in groups[key]], train_counts,
                             np.random.default_rng(9000 + fold))
    val = sample_templates([t for key in val_keys for t in groups[key]], val_counts,
                           np.random.default_rng(9100 + fold))
    test = sample_templates([t for key in test_keys for t in groups[key]], test_counts,
                            np.random.default_rng(9200 + fold))
    return train, val, test


def summarize(rows):
    summary = {}
    for architecture in ARCHITECTURES:
        summary[architecture] = {}
        for condition in CONDITIONS:
            summary[architecture][condition] = {}
            selected = [row for row in rows
                        if row["architecture"] == architecture and row["condition"] == condition]
            for interface in INTERFACES:
                metrics = [
                    {"fold": row["fold"], "value": row["test"][interface]["balanced_acc"]}
                    for row in selected
                ]
                summary[architecture][condition][interface] = cluster_bootstrap(metrics, "value")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e53_architecture"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--variants", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    pools = {fold: build_fold_pools(fold) for fold in args.folds}
    rows = []
    for architecture, config in ARCHITECTURES.items():
        for fold in args.folds:
            train, val_templates, test = pools[fold]
            for condition, (p_symbol, p_fact) in CONDITIONS.items():
                val = [
                    render_mixed(template, p_symbol, p_fact, np.random.default_rng(9400 + index))
                    for index, template in enumerate(val_templates)
                ]
                for seed in args.seeds:
                    run_start = time.perf_counter()
                    model, val_bal = train_model(
                        seed, train, p_symbol, p_fact, val, device,
                        args.epochs, args.patience, config,
                    )
                    test_metrics = predict_interfaces(
                        model, test, device, args.variants, 9500 + fold * 100 + seed
                    )
                    row = {
                        "architecture": architecture,
                        "config": config,
                        "condition": condition,
                        "p_symbol": p_symbol,
                        "p_fact": p_fact,
                        "fold": fold,
                        "seed": seed,
                        "val_balanced_acc": float(val_bal),
                        "test": test_metrics,
                        "elapsed_seconds": float(time.perf_counter() - run_start),
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)

    summary = summarize(rows)
    status = {}
    checks = {key: [] for key in ("E53-P1", "E53-P2", "E53-P3", "E53-P4")}
    for architecture in ARCHITECTURES:
        table = summary[architecture]
        cr = {interface: table["CR"][interface]["mean"] for interface in INTERFACES}
        cc = table["CC"]["cc"]["mean"]
        rr = table["RR"]["cc"]["mean"]
        preserve = float(np.mean([cr["cc"], cr["cr"]]))
        randomize = float(np.mean([cr["rc"], cr["rr"]]))
        checks["E53-P1"].append(float(cr["cc"] - cc))
        checks["E53-P2"].append(float(cr["cc"] - rr))
        checks["E53-P3"].append(float(preserve - randomize))
        checks["E53-P4"].append(float(cr["cc"] - cc) > 0 and float(cr["cc"] - rr) > 0)
    status["E53-P1"] = bool(min(checks["E53-P1"]) >= 0.03)
    status["E53-P2"] = bool(min(checks["E53-P2"]) >= 0.08)
    status["E53-P3"] = bool(min(checks["E53-P3"]) >= 0.15)
    status["E53-P4"] = bool(all(checks["E53-P4"]))

    payload = {
        "scope": "clean prompt-orbit folds; model-scale robustness",
        "architectures": ARCHITECTURES,
        "conditions": CONDITIONS,
        "interfaces": {key: {"symbols": value[0], "facts": value[1]}
                       for key, value in INTERFACES.items()},
        "summary": summary,
        "checks": checks,
        "status": status,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "e53_architecture.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "checks": checks, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
