"""E61: replicate the epistemic probe across seeds, token positions, and probes.

E57 found a weak UNKNOWN-vs-FALSE signal in RR checkpoints and a strong signal
in CR checkpoints, but used only the saved seed-4 model.  This experiment
retrains both conditions for five folds and five seeds, then asks whether the
dissociation survives (i) optimization seed, (ii) final-token versus query-span
or mean-pooled readout, and (iii) a nonlinear probe.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset.e1 import collate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from research.canonical_split_train import bucket, canon_prompt
from research.e49_online_augmentation import render_fresh, train_epochs
from research.e57_epistemic_probe import (
    LAYER_NAMES,
    apply_gate,
    binary_mask,
    binary_probe_auc,
    confusion_unknown_to_false,
    labels_of,
    make_pools,
    recall_table,
    render_variants,
    select_gate_threshold,
)


CONDITIONS = {
    "RR_fixed": ("random", "random"),
    "CR_online": ("random", "canon"),
}
READOUTS = ("final", "query", "mean")
PRIMARY_LAYER = 3
PRECLASSIFIER_LAYER = 7


@torch.no_grad()
def collect(model, examples, device):
    tokens, mask, _ = collate(examples, device)
    logits, hidden, _ = model(tokens, mask, return_hidden=True)
    hidden = list(hidden) + [model.final_norm(hidden[-1])]
    lengths = (~mask).sum(dim=1) - 1
    index = torch.arange(tokens.shape[0], device=device)
    nonpadding = (~mask).to(hidden[0].dtype)
    denom = nonpadding.sum(dim=1, keepdim=True)
    final_states = torch.stack([state[index, lengths] for state in hidden], dim=1)
    query_states = torch.stack([state[:, 23:26].mean(dim=1) for state in hidden], dim=1)
    mean_states = torch.stack(
        [(state * nonpadding.unsqueeze(-1)).sum(dim=1) / denom for state in hidden],
        dim=1,
    )
    return {
        "final": final_states.cpu().numpy(),
        "query": query_states.cpu().numpy(),
        "mean": mean_states.cpu().numpy(),
        "prob": torch.softmax(logits, dim=-1).cpu().numpy(),
    }


def collect_variants(model, variant_sets, device):
    collected = [collect(model, examples, device) for examples in variant_sets]
    return {
        readout: np.stack([item[readout] for item in collected], axis=0)
        for readout in READOUTS
    }, np.stack([item["prob"] for item in collected], axis=0)


def fit_linear(train_feats, train_labels, val_feats, val_labels, readout, layer):
    selected = binary_mask(train_labels)
    x_train = train_feats[readout][selected, layer]
    y_train = (train_labels[selected] == UNKNOWN).astype(int)
    selected_val = binary_mask(val_labels)
    x_val = val_feats[readout][0][selected_val, layer]
    y_val = (val_labels[selected_val] == UNKNOWN).astype(int)
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, max_iter=5000, class_weight="balanced"),
        ).fit(x_train, y_train)
        score = clf.predict_proba(x_val)[:, 1]
        auc = float(roc_auc_score(y_val, score))
        if best is None or auc > best[0]:
            best = (auc, c_value, clf)
    return best


def fit_mlp(train_feats, train_labels, val_feats, val_labels, readout, layer):
    selected = binary_mask(train_labels)
    x_train = train_feats[readout][selected, layer]
    y_train = (train_labels[selected] == UNKNOWN).astype(int)
    selected_val = binary_mask(val_labels)
    x_val = val_feats[readout][0][selected_val, layer]
    y_val = (val_labels[selected_val] == UNKNOWN).astype(int)
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=0.01,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=0,
        ),
    ).fit(x_train, y_train)
    score = clf.predict_proba(x_val)[:, 1]
    return float(roc_auc_score(y_val, score)), clf


def probe_scores(clf, variants, readout, layer):
    return np.mean(
        [clf.predict_proba(feats[:, layer])[:, 1] for feats in variants[readout]],
        axis=0,
    )


def aggregate(rows, condition, field):
    values = [row[condition][field] for row in rows]
    return {
        "mean": float(np.mean(values)),
        "values": [float(value) for value in values],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e61_probe_across_seeds.json"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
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

    all_rows = []
    for fold in args.folds:
        train_t, val_t, test_t = make_pools(fold, groups, fold_groups)
        train_labels = labels_of(train_t)
        val_labels = labels_of(val_t)
        test_labels = labels_of(test_t)
        for condition, (symbols, facts) in CONDITIONS.items():
            fixed = None if condition.endswith("_online") else [
                render_fresh(t, symbols, facts, np.random.default_rng(9300 + i))
                for i, t in enumerate(train_t)
            ]
            val_for_training = [
                render_fresh(t, symbols, facts, np.random.default_rng(9400 + i))
                for i, t in enumerate(val_t)
            ]
            val_variants = render_variants(
                val_t, symbols, facts, fold, 9400 + fold, args.variants
            )
            for seed in args.seeds:
                started = time.perf_counter()
                model, val_bal = train_epochs(
                    seed, train_t, symbols, facts, fixed, val_for_training,
                    device, args.epochs, args.patience,
                )
                train_feats = collect(
                    model,
                    [render_fresh(t, symbols, facts, np.random.default_rng(9300 + i))
                     for i, t in enumerate(train_t)],
                    device,
                )
                val_feats, val_probs = collect_variants(model, val_variants, device)
                test_variants = render_variants(
                    test_t, symbols, facts, fold, 9500 + fold * 100 + seed, args.variants
                )
                test_feats, test_probs = collect_variants(model, test_variants, device)
                val_probs = val_probs.mean(axis=0)
                test_probs = test_probs.mean(axis=0)

                linear = {}
                for readout in READOUTS:
                    layers = range(len(LAYER_NAMES)) if readout == "final" else (PRIMARY_LAYER, PRECLASSIFIER_LAYER)
                    linear[readout] = {}
                    for layer in layers:
                        val_auc, c_value, clf = fit_linear(
                            train_feats, train_labels, val_feats, val_labels, readout, layer
                        )
                        scores = probe_scores(clf, test_feats, readout, layer)
                        test_auc = binary_probe_auc(scores, test_labels)
                        linear[readout][LAYER_NAMES[layer]] = {
                            "val_auc": float(val_auc),
                            "test_auc": float(test_auc),
                            "C": float(c_value),
                        }

                mlp = {}
                for layer in (PRIMARY_LAYER, PRECLASSIFIER_LAYER):
                    val_auc, clf = fit_mlp(
                        train_feats, train_labels, val_feats, val_labels, "final", layer
                    )
                    scores = probe_scores(clf, test_feats, "final", layer)
                    mlp[LAYER_NAMES[layer]] = {
                        "val_auc": float(val_auc),
                        "test_auc": binary_probe_auc(scores, test_labels),
                    }

                # Refit the primary probe so the gate has the fitted classifier
                # rather than only its reported AUROC.
                val_auc, c_value, layer3_clf = fit_linear(
                    train_feats, train_labels, val_feats, val_labels,
                    "final", PRIMARY_LAYER,
                )
                layer3_scores = probe_scores(
                    layer3_clf, test_feats, "final", PRIMARY_LAYER
                )
                val_scores = probe_scores(layer3_clf, val_feats, "final", PRIMARY_LAYER)
                threshold, val_false_base = select_gate_threshold(
                    val_probs, val_scores, val_t, max_false_drop=0.05
                )
                repaired = apply_gate(test_probs, layer3_scores, threshold)
                base_pred = test_probs.argmax(axis=1)
                row = {
                    "condition": condition,
                    "fold": fold,
                    "seed": seed,
                    "val_balanced": float(val_bal),
                    "model": {
                        "balanced_acc": float(np.mean(list(recall_table(base_pred, test_t).values()))),
                        "recalls": recall_table(base_pred, test_t),
                        "unknown_to_false": confusion_unknown_to_false(base_pred, test_t),
                        "unknown_vs_false_auc": float(roc_auc_score(
                            (test_labels[binary_mask(test_labels)] == UNKNOWN).astype(int),
                            test_probs[binary_mask(test_labels), UNKNOWN],
                        )),
                    },
                    "linear": linear,
                    "mlp": mlp,
                    "layer3_gate": {
                        "threshold": float(threshold),
                        "val_false_baseline": float(val_false_base),
                        "balanced_acc": float(np.mean(list(recall_table(repaired, test_t).values()))),
                        "recalls": recall_table(repaired, test_t),
                        "unknown_to_false": confusion_unknown_to_false(repaired, test_t),
                    },
                    "elapsed_seconds": float(time.perf_counter() - started),
                }
                all_rows.append(row)
                print(json.dumps(row), flush=True)
                torch.cuda.empty_cache()

    payload = {"scope": "five folds, five seeds, seed-retrained probe replication", "rows": all_rows}
    payload["aggregate"] = {}
    for condition in CONDITIONS:
        selected = [row for row in all_rows if row["condition"] == condition]
        aggregate_condition = {
            "model_balanced_acc": {
                "mean": float(np.mean([row["model"]["balanced_acc"] for row in selected])),
                "values": [float(row["model"]["balanced_acc"]) for row in selected],
            },
            "model_recalls": {
                name: {
                    "mean": float(np.mean([row["model"]["recalls"][name] for row in selected])),
                    "values": [float(row["model"]["recalls"][name]) for row in selected],
                }
                for name in ("TRUE", "FALSE", "UNKNOWN")
            },
            "model_unknown_vs_false_auc": {
                "mean": float(np.mean([row["model"]["unknown_vs_false_auc"] for row in selected])),
                "values": [float(row["model"]["unknown_vs_false_auc"]) for row in selected],
            },
            "linear": {},
            "mlp": {},
            "layer3_gate": {
                "mean": float(np.mean([row["layer3_gate"]["balanced_acc"] for row in selected])),
                "values": [float(row["layer3_gate"]["balanced_acc"]) for row in selected],
            },
        }
        for readout in READOUTS:
            aggregate_condition["linear"][readout] = {}
            layers = LAYER_NAMES if readout == "final" else (LAYER_NAMES[PRIMARY_LAYER], LAYER_NAMES[PRECLASSIFIER_LAYER])
            for layer in layers:
                values = [row["linear"][readout][layer]["test_auc"] for row in selected]
                aggregate_condition["linear"][readout][layer] = {
                    "mean": float(np.mean(values)),
                    "values": [float(value) for value in values],
                }
        for layer in (LAYER_NAMES[PRIMARY_LAYER], LAYER_NAMES[PRECLASSIFIER_LAYER]):
            values = [row["mlp"][layer]["test_auc"] for row in selected]
            aggregate_condition["mlp"][layer] = {
                "mean": float(np.mean(values)),
                "values": [float(value) for value in values],
            }
        payload["aggregate"][condition] = aggregate_condition

    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
