"""Audit whether hidden-truth AUC survives within shared canonical classes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.auc_decomposition import decompose_auc


SEEDS = (0, 1, 2, 3, 4)
MODELS = {
    "tiny_standard": Path("research/results/e17_standard5_pat8"),
    "tiny_balanced": Path("research/results/e17_uniform5_pat8"),
}


def load_model(directory: Path, seed: int, device: torch.device) -> TinyTransformer:
    model = TinyTransformer(
        vocab_size=16,
        width=128,
        layers=6,
        heads=4,
        ff_width=512,
        dropout=0.05,
    ).to(device)
    state = torch.load(directory / f"model_seed{seed}.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def hidden_xy(result):
    mask = result["open_label"] == UNKNOWN
    return (
        result["pooled_hidden"][mask],
        (result["closed_label"][mask] == TRUE).astype(int),
    )


def fit_probe(train_result, val_result):
    x_train, y_train = hidden_xy(train_result)
    x_val, y_val = hidden_xy(val_result)
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        scaler = StandardScaler()
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        ).fit(scaler.fit_transform(x_train), y_train)
        val_auc = float(
            roc_auc_score(y_val, probe.predict_proba(scaler.transform(x_val))[:, 1])
        )
        if best is None or val_auc > best[0]:
            best = (val_auc, c_value, scaler, probe)
    return best


def macro_within_class(score, labels, keys, shared_keys):
    values = []
    for key in shared_keys:
        selected = np.array([item == key for item in keys])
        if len(np.unique(labels[selected])) == 2:
            values.append(float(roc_auc_score(labels[selected], score[selected])))
    return float(np.mean(values)), values


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half = float(1.96 * std / np.sqrt(len(values)))
    return {
        "mean": mean,
        "std": std,
        "lo": mean - half,
        "hi": mean + half,
        "values": [float(value) for value in values],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/within_class"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, test = build_examples("prompt")
    unknown_mask = np.array([int(example.open_label) == UNKNOWN for example in test])
    keys_all = [
        tuple(canonical_features(example).astype(int).tolist()) for example in test
    ]
    keys = [key for key, is_unknown in zip(keys_all, unknown_mask) if is_unknown]
    by_class = defaultdict(set)
    for key, example in zip(keys_all, test):
        if int(example.open_label) == UNKNOWN:
            by_class[key].add(int(example.closed_label))
    shared_keys = {key for key, labels in by_class.items() if len(labels) == 2}
    labels = np.array(
        [int(example.closed_label) for example in test if int(example.open_label) == UNKNOWN]
    )

    output = {
        "n_unknown_test": int(unknown_mask.sum()),
        "n_shared_classes": len(shared_keys),
        "n_shared_rows": int(sum(key in shared_keys for key in keys)),
        "n_shared_true": int(
            sum(key in shared_keys and label == TRUE for key, label in zip(keys, labels))
        ),
        "n_shared_false": int(
            sum(key in shared_keys and label != TRUE for key, label in zip(keys, labels))
        ),
        "models": {},
    }

    for name, directory in MODELS.items():
        rows = []
        for seed in SEEDS:
            model = load_model(directory, seed, device)
            train_result = evaluate(model, train, device, collect_hidden=True)
            val_result = evaluate(model, val, device, collect_hidden=True)
            test_result = evaluate(model, test, device, collect_hidden=True)
            val_auc, c_value, scaler, probe = fit_probe(train_result, val_result)
            x_test, y_test = hidden_xy(test_result)
            probe_score = probe.predict_proba(scaler.transform(x_test))[:, 1]
            ptrue_score = test_result["prob"][unknown_mask, TRUE]
            probe_within, probe_classes = macro_within_class(
                probe_score, y_test, keys, shared_keys
            )
            ptrue_within, ptrue_classes = macro_within_class(
                ptrue_score, y_test, keys, shared_keys
            )
            probe_decomposition = decompose_auc(probe_score, y_test, keys)
            ptrue_decomposition = decompose_auc(ptrue_score, y_test, keys)
            rows.append(
                {
                    "seed": seed,
                    "probe_val_auc": float(val_auc),
                    "probe_C": float(c_value),
                    "probe_overall_auc": float(roc_auc_score(y_test, probe_score)),
                    "probe_within_class_auc": probe_within,
                    "ptrue_overall_auc": float(roc_auc_score(y_test, ptrue_score)),
                    "ptrue_within_class_auc": ptrue_within,
                    "probe_decomposition": probe_decomposition,
                    "ptrue_decomposition": ptrue_decomposition,
                    "probe_class_values": probe_classes,
                    "ptrue_class_values": ptrue_classes,
                }
            )
            print(json.dumps(rows[-1], indent=2), flush=True)
        output["models"][name] = {
            "seeds": rows,
            "probe_overall_auc": interval([row["probe_overall_auc"] for row in rows]),
            "probe_within_class_auc": interval(
                [row["probe_within_class_auc"] for row in rows]
            ),
            "ptrue_overall_auc": interval([row["ptrue_overall_auc"] for row in rows]),
            "ptrue_within_class_auc": interval(
                [row["ptrue_within_class_auc"] for row in rows]
            ),
            "probe_within_pair_auc": interval(
                [row["probe_decomposition"]["within_auc"] for row in rows]
            ),
            "probe_between_pair_auc": interval(
                [row["probe_decomposition"]["between_auc"] for row in rows]
            ),
            "probe_within_contribution": interval(
                [row["probe_decomposition"]["within_contribution"] for row in rows]
            ),
            "probe_between_contribution": interval(
                [row["probe_decomposition"]["between_contribution"] for row in rows]
            ),
            "ptrue_within_pair_auc": interval(
                [row["ptrue_decomposition"]["within_auc"] for row in rows]
            ),
            "ptrue_between_pair_auc": interval(
                [row["ptrue_decomposition"]["between_auc"] for row in rows]
            ),
            "ptrue_within_contribution": interval(
                [row["ptrue_decomposition"]["within_contribution"] for row in rows]
            ),
            "ptrue_between_contribution": interval(
                [row["ptrue_decomposition"]["between_contribution"] for row in rows]
            ),
        }

    (args.out / "within_class.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
