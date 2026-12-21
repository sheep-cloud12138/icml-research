"""E54: canonical facts with one fixed random symbol draw per template."""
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
from research.e49_online_augmentation import cluster_bootstrap, render_fresh, train_epochs
from research.e50_dose_response import INTERFACES, predict_interfaces


def fold_pools(fold):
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
    counts = {
        "train": {(TRUE, None): 2000, (FALSE, None): 2000,
                  (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000},
        "val": {(TRUE, None): 100, (FALSE, None): 300,
                (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250},
        "test": {(TRUE, None): 120, (FALSE, None): 300,
                 (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300},
    }
    train = sample_templates([t for key in train_keys for t in groups[key]], counts["train"],
                             np.random.default_rng(9000 + fold))
    val = sample_templates([t for key in val_keys for t in groups[key]], counts["val"],
                           np.random.default_rng(9100 + fold))
    test = sample_templates([t for key in test_keys for t in groups[key]], counts["test"],
                            np.random.default_rng(9200 + fold))
    overlap = {
        "train_test": len({canon_prompt(t) for t in train} & {canon_prompt(t) for t in test}),
        "train_val": len({canon_prompt(t) for t in train} & {canon_prompt(t) for t in val}),
        "val_test": len({canon_prompt(t) for t in val} & {canon_prompt(t) for t in test}),
    }
    return train, val, test, overlap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e54_cr_fixed"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--variants", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    rows = []
    for fold in args.folds:
        train_templates, val_templates, test, overlap = fold_pools(fold)
        fixed = [
            render_fresh(template, "random", "canon", np.random.default_rng(9300 + index))
            for index, template in enumerate(train_templates)
        ]
        val = [
            render_fresh(template, "random", "canon", np.random.default_rng(9400 + index))
            for index, template in enumerate(val_templates)
        ]
        for seed in args.seeds:
            run_start = time.perf_counter()
            model, val_bal = train_epochs(
                seed, train_templates, "random", "canon", fixed, val, device,
                args.epochs, args.patience,
            )
            test_metrics = predict_interfaces(
                model, test, device, args.variants, 9500 + fold * 100 + seed
            )
            row = {
                "condition": "CR_fixed",
                "fold": fold,
                "seed": seed,
                "val_balanced_acc": float(val_bal),
                "overlap": overlap,
                "test": test_metrics,
                "elapsed_seconds": float(time.perf_counter() - run_start),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    summary = {}
    for interface in INTERFACES:
        summary[interface] = cluster_bootstrap(
            [{"fold": row["fold"], "value": row["test"][interface]["balanced_acc"]}
             for row in rows],
            "value",
        )

    e49 = json.loads(
        (Path("research/results/e49_full/e49_online_augmentation.json")).read_text(encoding="utf-8")
    )
    by_condition = defaultdict(dict)
    for row in e49["rows"]:
        by_condition[row["condition"]][(row["fold"], row["seed"])] = row["canonical"]["balanced_acc"]
    fixed = {(row["fold"], row["seed"]): row["test"]["cc"]["balanced_acc"] for row in rows}
    comparisons = {}
    for condition in ("RR_fixed", "CR_online", "CC_fixed"):
        keys = sorted(set(fixed) & set(by_condition[condition]))
        differences = [fixed[key] - by_condition[condition][key] for key in keys]
        by_fold = defaultdict(list)
        for key, difference in zip(keys, differences):
            by_fold[key[0]].append(difference)
        folded = [float(np.mean(values)) for values in by_fold.values()]
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(5000):
            index = rng.choice(len(folded), size=len(folded), replace=True)
            draws.append(float(np.mean([folded[int(i)] for i in index])))
        comparisons[condition] = {
            "mean": float(np.mean(folded)),
            "lo": float(np.quantile(draws, 0.025)),
            "hi": float(np.quantile(draws, 0.975)),
            "folds": folded,
            "runs": len(keys),
        }

    cr = {interface: summary[interface]["mean"] for interface in INTERFACES}
    preserve = float(np.mean([cr["cc"], cr["cr"]]))
    randomize = float(np.mean([cr["rc"], cr["rr"]]))
    status = {
        "E54-P1": bool(abs(comparisons["CR_online"]["mean"]) <= 0.03),
        "E54-P2": bool(comparisons["RR_fixed"]["mean"] >= 0.08),
        "E54-P3": bool(comparisons["CC_fixed"]["mean"] >= 0.03),
        "E54-P4": bool(preserve - randomize >= 0.15),
    }
    payload = {
        "scope": "clean prompt-orbit folds; CR with one fixed random symbol draw",
        "summary": summary,
        "comparisons_to_e49_canonical": comparisons,
        "fact_preserving_minus_randomizing": float(preserve - randomize),
        "status": status,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "e54_cr_fixed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "comparisons": comparisons,
                      "fact_preserving_minus_randomizing": preserve - randomize,
                      "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
