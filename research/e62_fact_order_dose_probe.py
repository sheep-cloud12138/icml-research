"""E62: does the epistemic probe track the training-time fact-order dose?"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from research.canonical_split_train import bucket, canon_prompt
from research.e50_dose_response import render_mixed, train_model
from research.e57_epistemic_probe import (
    binary_probe_auc,
    collect,
    fit_layer_probe,
    labels_of,
    make_pools,
    probe_scores,
    recall_table,
)


PROBABILITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
PRIMARY_LAYER = 3


def rank(values):
    order = np.argsort(np.asarray(values, dtype=float), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(len(order), dtype=float)
    return ranks


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e62_fact_order_dose_probe.json"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--variants", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)

    rows = []
    for fold in args.folds:
        train_t, val_t, test_t = make_pools(fold, groups, fold_groups)
        train_labels = labels_of(train_t)
        val_labels = labels_of(val_t)
        test_labels = labels_of(test_t)
        for p_fact in PROBABILITIES:
            val_examples = [
                render_mixed(t, 1.0, p_fact, np.random.default_rng(9400 + i))
                for i, t in enumerate(val_t)
            ]
            for seed in args.seeds:
                model, val_bal = train_model(
                    seed, train_t, 1.0, p_fact, val_examples, device,
                    args.epochs, args.patience,
                )
                train_feats, _ = collect(
                    model,
                    [render_mixed(t, 1.0, p_fact, np.random.default_rng(9300 + i))
                     for i, t in enumerate(train_t)],
                    device,
                )
                val_items = [
                    collect(
                        model,
                        [render_mixed(t, 1.0, p_fact, np.random.default_rng(9500 + fold * 100 + seed + v))
                         for t in val_t],
                        device,
                    )
                    for v in range(args.variants)
                ]
                test_items = [
                    collect(
                        model,
                        [render_mixed(t, 1.0, p_fact, np.random.default_rng(9600 + fold * 100 + seed + v))
                         for t in test_t],
                        device,
                    )
                    for v in range(args.variants)
                ]
                val_variants = [item[0] for item in val_items]
                test_variants = [item[0] for item in test_items]
                val_auc, c_value, clf = fit_layer_probe(
                    train_feats, train_labels, val_variants[0], val_labels, PRIMARY_LAYER
                )
                test_scores = probe_scores(clf, test_variants, PRIMARY_LAYER)
                test_auc = binary_probe_auc(test_scores, test_labels)
                test_probs = np.mean([item[1] for item in test_items], axis=0)
                pred = test_probs.argmax(axis=1)
                recalls = recall_table(pred, test_t)
                row = {
                    "fold": fold,
                    "seed": seed,
                    "p_fact": p_fact,
                    "val_balanced": float(val_bal),
                    "probe_val_auc": float(val_auc),
                    "probe_test_auc": float(test_auc),
                    "probe_C": float(c_value),
                    "balanced": float(np.mean(list(recalls.values()))),
                    "recalls": recalls,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                torch.cuda.empty_cache()

    summary = {}
    for p_fact in PROBABILITIES:
        selected = [row for row in rows if row["p_fact"] == p_fact]
        summary[f"{p_fact:.2f}"] = {
            "probe_test_auc": float(np.mean([row["probe_test_auc"] for row in selected])),
            "balanced": float(np.mean([row["balanced"] for row in selected])),
            "unknown_recall": float(np.mean([row["recalls"]["UNKNOWN"] for row in selected])),
            "values": {
                "probe_test_auc": [float(row["probe_test_auc"]) for row in selected],
                "unknown_recall": [float(row["recalls"]["UNKNOWN"]) for row in selected],
            },
        }
    curve = [summary[f"{p:.2f}"]["probe_test_auc"] for p in PROBABILITIES]
    unknown_curve = [summary[f"{p:.2f}"]["unknown_recall"] for p in PROBABILITIES]
    cells = [(row["probe_test_auc"], row["recalls"]["UNKNOWN"]) for row in rows]
    payload = {
        "scope": "fact-order dose response; random symbols; E57 layer-3 probe",
        "rows": rows,
        "summary": summary,
        "probe_spearman": spearman(PROBABILITIES, curve),
        "unknown_spearman": spearman(PROBABILITIES, unknown_curve),
        "probe_unknown_correlation": float(np.corrcoef(
            [cell[0] for cell in cells], [cell[1] for cell in cells]
        )[0, 1]),
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
