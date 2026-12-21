"""Layerwise UNKNOWN-vs-FALSE probes on the clean prompt-orbit checkpoints.

E57 asks a deliberately narrow mechanism question: when the output head commits
an UNKNOWN query to FALSE, is the distinction already linearly available in an
intermediate hidden state?  The probe is trained only on the condition's
training representation and evaluated on the held-out orbit fold.  We report
model-output AUROC, probe AUROC, and a validation-selected probe gate as three
separate quantities; decodability is not treated as a repair by itself.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset.e1 import collate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import sample_templates
from research.e49_online_augmentation import render_fresh


RESULTS = Path("research/results/e49_full")
CONDITIONS = {
    "RR_fixed": ("random", "random"),
    "CR_online": ("random", "canon"),
}
LAYER_NAMES = ["embedding"] + [f"layer{i}" for i in range(1, 7)] + ["pre_classifier"]


def make_pools(fold, groups, fold_groups):
    test_keys = set(fold_groups[fold])
    val_keys = set(fold_groups[(fold + 1) % 5])
    all_keys = set().union(*(set(fold_groups[f]) for f in range(5)))
    train_keys = all_keys - test_keys - val_keys
    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000,
                    (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300,
                  (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300,
                   (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    train = sample_templates(
        [t for k in train_keys for t in groups[k]], train_counts,
        np.random.default_rng(9000 + fold),
    )
    val = sample_templates(
        [t for k in val_keys for t in groups[k]], val_counts,
        np.random.default_rng(9100 + fold),
    )
    test = sample_templates(
        [t for k in test_keys for t in groups[k]], test_counts,
        np.random.default_rng(9200 + fold),
    )
    return train, val, test


def load_checkpoint(condition, fold, seed, device, checkpoint_dir=RESULTS):
    model = TinyTransformer(
        vocab_size=17, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    path = Path(checkpoint_dir) / f"{condition}_fold{fold}_seed{seed}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def collect(model, examples, device):
    """Return per-token-final features, normalized features, and probabilities."""
    tokens, mask, _ = collate(examples, device)
    logits, hidden, _ = model(tokens, mask, return_hidden=True)
    lengths = (~mask).sum(dim=1) - 1
    index = torch.arange(tokens.shape[0], device=device)
    feats = torch.stack([h[index, lengths] for h in hidden], dim=1)
    normalized = model.final_norm(hidden[-1])[index, lengths]
    feats = torch.cat((feats, normalized[:, None, :]), dim=1).cpu().numpy()
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return feats, probs


def render_variants(templates, symbols, facts, fold, seed, variants):
    rng = np.random.default_rng(seed)
    return [
        [render_fresh(t, symbols, facts, rng) for t in templates]
        for _ in range(variants)
    ]


def collect_variants(model, template_sets, device):
    feature_sets, probability_sets = [], []
    for examples in template_sets:
        feats, probs = collect(model, examples, device)
        feature_sets.append(feats)
        probability_sets.append(probs)
    return np.stack(feature_sets), np.stack(probability_sets)


def labels_of(templates):
    return np.array([t.open_label for t in templates], dtype=int)


def binary_mask(labels):
    return (labels == UNKNOWN) | (labels == FALSE)


def fit_layer_probe(train_feats, train_labels, val_feats, val_labels, layer):
    selected = binary_mask(train_labels)
    x_train = train_feats[selected, layer]
    y_train = (train_labels[selected] == UNKNOWN).astype(int)
    selected_val = binary_mask(val_labels)
    x_val = val_feats[selected_val, layer]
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


def probe_scores(clf, feats_variants, layer):
    return np.mean(
        [clf.predict_proba(feats[:, layer])[:, 1] for feats in feats_variants],
        axis=0,
    )


def binary_probe_auc(scores, labels):
    mask = binary_mask(labels)
    return float(roc_auc_score((labels[mask] == UNKNOWN).astype(int), scores[mask]))


def select_gate_threshold(model_probs, probe_scores, templates, max_false_drop=0.05):
    """Maximize UNKNOWN recall by converting predicted FALSE to UNKNOWN."""
    labels = labels_of(templates)
    pred = model_probs.argmax(axis=1)
    base_false = float((pred[labels == FALSE] == FALSE).mean())
    best = None
    for threshold in np.quantile(probe_scores, np.linspace(0.01, 0.99, 99)):
        repaired = pred.copy()
        repaired[(pred == FALSE) & (probe_scores > threshold)] = UNKNOWN
        false_recall = float((repaired[labels == FALSE] == FALSE).mean())
        unknown_recall = float((repaired[labels == UNKNOWN] == UNKNOWN).mean())
        if false_recall >= base_false - max_false_drop:
            candidate = (unknown_recall, false_recall, threshold)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        return float(np.quantile(probe_scores, 0.99)), base_false
    return float(best[2]), base_false


def apply_gate(model_probs, probe_scores, threshold):
    pred = model_probs.argmax(axis=1).copy()
    pred[(pred == FALSE) & (probe_scores > threshold)] = UNKNOWN
    return pred


def recall_table(pred, templates):
    labels = labels_of(templates)
    return {name: float((pred[labels == label] == label).mean())
            for name, label in (("TRUE", TRUE), ("FALSE", FALSE), ("UNKNOWN", UNKNOWN))}


def confusion_unknown_to_false(pred, templates):
    labels = labels_of(templates)
    unknown = labels == UNKNOWN
    return float((pred[unknown] == FALSE).mean())


def run_fold(fold, seed, device, variants, checkpoint_dir=RESULTS):
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)
    train_t, val_t, test_t = make_pools(fold, groups, fold_groups)

    rows = {}
    for condition, (symbols, facts) in CONDITIONS.items():
        model = load_checkpoint(condition, fold, seed, device, checkpoint_dir)
        # Probe train and validation use the same surface controls as E49.  The
        # fixed condition uses its frozen per-template draw; the online condition
        # uses one fresh draw from the same training distribution.
        train_examples = [
            render_fresh(t, symbols, facts, np.random.default_rng(9300 + i))
            for i, t in enumerate(train_t)
        ]
        val_variants = render_variants(val_t, symbols, facts, fold, 9400 + fold, variants)
        test_variants = render_variants(test_t, symbols, facts, fold, 9500 + fold * 100 + seed, variants)
        train_feats, _ = collect(model, train_examples, device)
        val_feats_list, val_probs_list = collect_variants(model, val_variants, device)
        test_feats_list, test_probs_list = collect_variants(model, test_variants, device)
        val_probs = val_probs_list.mean(axis=0)
        test_probs = test_probs_list.mean(axis=0)
        val_labels = labels_of(val_t)
        test_labels = labels_of(test_t)
        train_labels = np.array([t.open_label for t in train_t], dtype=int)

        layer_rows = []
        selected_probes = []
        for layer in range(train_feats.shape[1]):
            val_auc, c_value, clf = fit_layer_probe(
                train_feats, train_labels, val_feats_list[0], val_labels, layer
            )
            test_scores = probe_scores(clf, test_feats_list, layer)
            test_auc = binary_probe_auc(test_scores, test_labels)
            selected_probes.append((layer, c_value, clf, val_auc, test_auc, test_scores))
            layer_rows.append({
                "layer": layer,
                "name": LAYER_NAMES[layer],
                "C": float(c_value),
                "val_auc": float(val_auc),
                "test_auc": float(test_auc),
            })

        base_pred = test_probs.argmax(axis=1)
        binary_test = binary_mask(test_labels)
        model_auc = float(roc_auc_score(
            (test_labels[binary_test] == UNKNOWN).astype(int),
            test_probs[binary_test, UNKNOWN],
        ))
        # The mechanism readout is frozen to layer 3 (after three blocks), while
        # the best-validation layer is reported as a secondary diagnostic.
        layer3 = selected_probes[3]
        val_scores = probe_scores(layer3[2], val_feats_list, 3)
        threshold, val_false_base = select_gate_threshold(
            val_probs, val_scores, val_t, max_false_drop=0.05
        )
        repaired_pred = apply_gate(test_probs, layer3[5], threshold)
        best_layer = max(selected_probes, key=lambda x: x[3])
        best_val_scores = probe_scores(best_layer[2], val_feats_list, best_layer[0])
        best_threshold, _ = select_gate_threshold(
            val_probs, best_val_scores, val_t, max_false_drop=0.05
        )
        best_pred = apply_gate(test_probs, best_layer[5], best_threshold)

        rows[condition] = {
            "fold": fold,
            "seed": seed,
            "model_unknown_vs_false_auc": model_auc,
            "layers": layer_rows,
            "model": {
                "balanced_acc": float(np.mean(list(recall_table(base_pred, test_t).values()))),
                "recalls": recall_table(base_pred, test_t),
                "unknown_to_false": confusion_unknown_to_false(base_pred, test_t),
            },
            "layer3_gate": {
                "threshold": float(threshold),
                "val_false_baseline": float(val_false_base),
                "balanced_acc": float(np.mean(list(recall_table(repaired_pred, test_t).values()))),
                "recalls": recall_table(repaired_pred, test_t),
                "unknown_to_false": confusion_unknown_to_false(repaired_pred, test_t),
                "probe_auc": float(layer3[4]),
            },
            "best_val_layer_gate": {
                "layer": int(best_layer[0]),
                "threshold": float(best_threshold),
                "balanced_acc": float(np.mean(list(recall_table(best_pred, test_t).values()))),
                "recalls": recall_table(best_pred, test_t),
                "unknown_to_false": confusion_unknown_to_false(best_pred, test_t),
                "probe_auc": float(best_layer[4]),
            },
        }
    return rows


def aggregate(rows, key, field):
    values = [row[key][field] for row in rows]
    return {"mean": float(np.mean(values)), "values": [float(v) for v in values]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e57_epistemic_probe.json"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--checkpoints", type=Path, default=RESULTS)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for fold in args.folds:
        fold_rows = run_fold(fold, args.seed, device, args.variants, args.checkpoints)
        results.append(fold_rows)
        print(json.dumps(fold_rows, indent=2), flush=True)
    payload = {"folds": results, "aggregate": {}}
    for condition in CONDITIONS:
        selected = [fold[condition] for fold in results]
        payload["aggregate"][condition] = {
            "model_balanced_acc": aggregate(selected, "model", "balanced_acc"),
            "model_recalls": {
                name: {
                    "mean": float(np.mean([row["model"]["recalls"][name] for row in selected])),
                    "values": [float(row["model"]["recalls"][name]) for row in selected],
                }
                for name in ("TRUE", "FALSE", "UNKNOWN")
            },
            "layer3_gate": aggregate(selected, "layer3_gate", "balanced_acc"),
            "layer3_probe_auc": aggregate(selected, "layer3_gate", "probe_auc"),
            "best_val_gate": aggregate(selected, "best_val_layer_gate", "balanced_acc"),
            "best_val_layer_probe_auc": aggregate(selected, "best_val_layer_gate", "probe_auc"),
            "model_auc_values": [row["model_unknown_vs_false_auc"] for row in selected],
        }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
