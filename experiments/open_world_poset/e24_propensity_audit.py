"""E24: propensity overlap audit for the standard hidden-stratified test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .e1 import evaluate
from .e8_analysis import build_examples
from .e8_controls import canonical_features
from .poset_data import FALSE, TRUE, UNKNOWN
from .tiny_model import TinyTransformer


def wrap(items):
    return {
        "examples": items,
        "open_label": np.array([int(x.open_label) for x in items]),
        "closed_label": np.array([int(x.closed_label) for x in items]),
    }


def propensity_data(data):
    mask = data["open_label"] == UNKNOWN
    indices = np.flatnonzero(mask)
    features = np.stack([canonical_features(data["examples"][i]) for i in indices])
    labels = (data["closed_label"][indices] == TRUE).astype(int)
    return features, labels, indices


def load_tiny(path: Path, seed: int, device: torch.device):
    model = TinyTransformer(
        vocab_size=16,
        width=128,
        layers=6,
        heads=4,
        ff_width=512,
        dropout=0.05,
    ).to(device)
    model.load_state_dict(torch.load(path / f"model_seed{seed}.pt", map_location="cpu"))
    model.eval()
    return model


def raw_gap(pred, closed):
    return float(
        (pred[closed == FALSE] == FALSE).mean()
        - (pred[closed == TRUE] == FALSE).mean()
    )


def match_on_propensity(score, hidden, caliper):
    treated = np.flatnonzero(hidden == 1)
    control = np.flatnonzero(hidden == 0)
    cost = np.abs(score[treated, None] - score[None, control])
    size = max(len(treated), len(control))
    padded = np.full((size, size), 1e6)
    padded[: len(treated), : len(control)] = cost
    rows, cols = linear_sum_assignment(padded)
    pairs = [
        (treated[row], control[col], cost[row, col])
        for row, col in zip(rows, cols)
        if row < len(treated) and col < len(control) and cost[row, col] <= caliper
    ]
    return pairs


def standardized_mean_difference(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e24_propensity_audit"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--caliper", type=float, default=0.10)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, test = [wrap(items) for items in build_examples("prompt")]
    x_train, y_train, _ = propensity_data(train)
    x_val, y_val, _ = propensity_data(val)
    x_test, y_test, test_indices = propensity_data(test)
    propensity = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=0,
    ).fit(x_train, y_train)
    val_score = propensity.predict_proba(x_val)[:, 1]
    test_score = propensity.predict_proba(x_test)[:, 1]
    print(
        json.dumps(
            {
                "propensity_auc_val": float(roc_auc_score(y_val, val_score)),
                "propensity_auc_test": float(roc_auc_score(y_test, test_score)),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
            },
            indent=2,
        ),
        flush=True,
    )

    definitions = {
        "tiny_standard": Path("research/results/e17_standard5_pat8"),
        "tiny_balanced_prompt": Path("research/results/e17_uniform5_pat8"),
    }
    output = {
        "propensity": {
            "auc_val": float(roc_auc_score(y_val, val_score)),
            "auc_test": float(roc_auc_score(y_test, test_score)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "caliper": args.caliper,
        },
        "models": {},
    }
    for name, directory in definitions.items():
        rows = []
        for seed in args.seeds:
            model = load_tiny(directory, seed, device)
            result = evaluate(model, test["examples"], device)
            pred = result["pred"][test_indices]
            closed = test["closed_label"][test_indices]
            pairs = match_on_propensity(test_score, y_test, args.caliper)
            matched_gap = float(
                np.mean(
                    [
                        int(pred[false_index] == FALSE) - int(pred[true_index] == FALSE)
                        for true_index, false_index, _ in pairs
                    ]
                )
            )
            treated = np.array([p[0] for p in pairs], dtype=int)
            control = np.array([p[1] for p in pairs], dtype=int)
            row = {
                "seed": seed,
                "raw_gap": raw_gap(pred, closed),
                "matched_gap": matched_gap,
                "n_pairs": int(len(pairs)),
                "matched_false_rate_true": float(np.mean([pred[i] == FALSE for i in treated])),
                "matched_false_rate_false": float(np.mean([pred[i] == FALSE for i in control])),
                "smd_before": standardized_mean_difference(test_score[y_test == 1], test_score[y_test == 0]),
                "smd_after": standardized_mean_difference(test_score[treated], test_score[control]),
                "overlap_true": float(np.mean((test_score[y_test == 1] >= 0.1) & (test_score[y_test == 1] <= 0.9))),
                "overlap_false": float(np.mean((test_score[y_test == 0] >= 0.1) & (test_score[y_test == 0] <= 0.9))),
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)

        def summarize(key):
            values = [float(row[key]) for row in rows]
            return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "values": values}

        output["models"][name] = {
            "seeds": rows,
            "aggregate": {
                "raw_gap": summarize("raw_gap"),
                "matched_gap": summarize("matched_gap"),
                "n_pairs": summarize("n_pairs"),
                "smd_before": summarize("smd_before"),
                "smd_after": summarize("smd_after"),
                "overlap_true": summarize("overlap_true"),
                "overlap_false": summarize("overlap_false"),
            },
        }
    (args.out / "e24_propensity_audit.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
