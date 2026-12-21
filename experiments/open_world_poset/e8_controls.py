"""Post-hoc controls for E8: prompt-only prior and bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .e1 import evaluate
from .poset_data import FALSE, TRUE, UNKNOWN
from .tiny_model import TinyTransformer
from . import e8_analysis


def parse_example(example):
    tokens = example.tokens
    facts = []
    index = 2
    while index < len(tokens) and tokens[index] == 4:
        a = int(tokens[index + 1]) - 9
        b = int(tokens[index + 3]) - 9
        sign = 1 if tokens[index + 2] == 7 else 0
        facts.append((a, b, sign))
        index += 4
    if tokens[index] != 5 or tokens[index + 4] != 8:
        raise ValueError("unexpected token layout")
    query = (int(tokens[index + 1]) - 9, int(tokens[index + 3]) - 9)
    return facts, query


def canonical_features(example):
    facts, query = parse_example(example)
    best = None
    for perm in permutations(range(4)):
        positive = np.zeros((4, 4), dtype=np.int8)
        negative = np.zeros((4, 4), dtype=np.int8)
        for a, b, sign in facts:
            if sign:
                negative[perm[a], perm[b]] = 1
            else:
                positive[perm[a], perm[b]] = 1
        q = np.zeros((4, 4), dtype=np.int8)
        q[perm[query[0]], perm[query[1]]] = 1
        key = tuple(positive.ravel()) + tuple(negative.ravel()) + tuple(q.ravel())
        if best is None or key < best:
            best = key
    return np.asarray(best, dtype=np.float32)


def prompt_only_baseline(train, val, test):
    train_mask = train["open_label"] == UNKNOWN
    val_mask = val["open_label"] == UNKNOWN
    test_mask = test["open_label"] == UNKNOWN
    train_features = [canonical_features(x) for x in train["examples"]]
    val_features = [canonical_features(x) for x in val["examples"]]
    test_features = [canonical_features(x) for x in test["examples"]]
    x_train = np.stack([train_features[i] for i in np.flatnonzero(train_mask)])
    x_val = np.stack([val_features[i] for i in np.flatnonzero(val_mask)])
    x_test = np.stack([test_features[i] for i in np.flatnonzero(test_mask)])
    y_train = (train["closed_label"][train_mask] == TRUE).astype(int)
    y_val = (val["closed_label"][val_mask] == TRUE).astype(int)
    y_test = (test["closed_label"][test_mask] == TRUE).astype(int)
    trials = []
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(x_train)
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        ).fit(scaled_train, y_train)
        val_auc = float(
            roc_auc_score(y_val, probe.predict_proba(scaler.transform(x_val))[:, 1])
        )
        trials.append((val_auc, c_value, scaler, probe))
    val_auc, c_value, scaler, probe = max(trials, key=lambda item: item[0])
    test_score = probe.predict_proba(scaler.transform(x_test))[:, 1]
    return {
        "selected_C": c_value,
        "val_auc": val_auc,
        "test_auc": float(roc_auc_score(y_test, test_score)),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "trials": [{"C": c, "val_auc": auc} for auc, c, _, _ in trials],
    }


def nonlinear_prompt_only_baseline(train, val, test):
    """A flexible prompt-only model tests whether the linear control underfits."""
    train_mask = train["open_label"] == UNKNOWN
    val_mask = val["open_label"] == UNKNOWN
    test_mask = test["open_label"] == UNKNOWN
    train_features = [canonical_features(x) for x in train["examples"]]
    val_features = [canonical_features(x) for x in val["examples"]]
    test_features = [canonical_features(x) for x in test["examples"]]
    x_train = np.stack([train_features[i] for i in np.flatnonzero(train_mask)])
    x_val = np.stack([val_features[i] for i in np.flatnonzero(val_mask)])
    x_test = np.stack([test_features[i] for i in np.flatnonzero(test_mask)])
    y_train = (train["closed_label"][train_mask] == TRUE).astype(int)
    y_val = (val["closed_label"][val_mask] == TRUE).astype(int)
    y_test = (test["closed_label"][test_mask] == TRUE).astype(int)
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=0,
    )
    model.fit(x_train, y_train)
    return {
        "val_auc": float(roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])),
        "test_auc": float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "model": "hist_gradient_boosting",
    }


def load_result(model, examples, device):
    return evaluate(model, examples, device, collect_hidden=True)


def bootstrap_gap(result, rng, n_boot=5000):
    false_mask = (result["open_label"] == UNKNOWN) & (result["closed_label"] == FALSE)
    true_mask = (result["open_label"] == UNKNOWN) & (result["closed_label"] == TRUE)
    false_idx = np.flatnonzero(false_mask)
    true_idx = np.flatnonzero(true_mask)
    point = float(
        (result["pred"][false_idx] == FALSE).mean()
        - (result["pred"][true_idx] == FALSE).mean()
    )
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        f = rng.choice(false_idx, size=len(false_idx), replace=True)
        t = rng.choice(true_idx, size=len(true_idx), replace=True)
        samples[index] = (result["pred"][f] == FALSE).mean() - (
            result["pred"][t] == FALSE
        ).mean()
    return {
        "point": point,
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "n_boot": n_boot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e8-dir", type=Path, default=Path("research/results/e8_pilot"))
    ap.add_argument("--out", type=Path, default=Path("research/results/e8_controls"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split-by", choices=("query", "prompt"), default="query")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = e8_analysis.build_examples(args.split_by)
    # build_examples returns Example lists; attach them for the prompt baseline.
    def wrap(items):
        return {
            "examples": items,
            "open_label": np.array([int(x.open_label) for x in items]),
            "closed_label": np.array([int(x.closed_label) for x in items]),
        }

    baseline = prompt_only_baseline(wrap(train), wrap(val), wrap(test))
    nonlinear_baseline = nonlinear_prompt_only_baseline(
        wrap(train), wrap(val), wrap(test)
    )
    seed_reports = []
    for seed in args.seeds:
        model = TinyTransformer(
            vocab_size=16,
            width=128,
            layers=6,
            heads=4,
            ff_width=512,
            dropout=0.05,
        ).to(device)
        model.load_state_dict(
            torch.load(args.e8_dir / f"model_seed{seed}.pt", map_location=device)
        )
        model.eval()
        result = load_result(model, test, device)
        rng = np.random.default_rng(9100 + seed)
        interval = bootstrap_gap(result, rng)
        seed_reports.append({"seed": seed, "gap": interval})
    gaps = np.array([seed["gap"]["point"] for seed in seed_reports])
    aggregate = {
        "n_seeds": len(seed_reports),
        "prompt_only_baseline": baseline,
        "nonlinear_prompt_only_baseline": nonlinear_baseline,
        "mean_gap": float(gaps.mean()),
        "min_seed_gap": float(gaps.min()),
        "max_seed_gap": float(gaps.max()),
        "seed_intervals": seed_reports,
    }
    (args.out / "e8_controls_stats.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
