"""E78: causal test of the final-state UNKNOWN-versus-FALSE direction.

This is a diagnostic experiment, not a new training recipe. It asks whether a
linearly decodable RR direction can be used to repair the model's own readout
when injected at the final pooled state. The direction and injection strength
are selected without test data.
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
from research.canonical_split_train import bucket, canon_prompt
from research.e49_online_augmentation import render_fresh
from research.e57_epistemic_probe import (
    binary_mask,
    make_pools,
    load_checkpoint,
)


REPRESENTATIONS = {
    "RR_fixed": ("random", "random"),
    "CR_online": ("random", "canon"),
}
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
READOUT_LAYER = -1


def labels_of(templates):
    return np.asarray([t.open_label for t in templates], dtype=int)


def metrics(pred, probs, templates):
    labels = labels_of(templates)
    recalls = {
        "TRUE": float((pred[labels == TRUE] == TRUE).mean()),
        "FALSE": float((pred[labels == FALSE] == FALSE).mean()),
        "UNKNOWN": float((pred[labels == UNKNOWN] == UNKNOWN).mean()),
    }
    mask = (labels == FALSE) | (labels == UNKNOWN)
    return {
        "balanced": float(np.mean(list(recalls.values()))),
        **recalls,
        "unknown_vs_false_auc": float(
            roc_auc_score((labels[mask] == UNKNOWN).astype(int), probs[mask, UNKNOWN])
        ),
    }


@torch.no_grad()
def collect_features(model, templates, representation, device, seed, chunk=512):
    symbols, facts = representation
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for start in range(0, len(templates), chunk):
        examples = [
            render_fresh(t, symbols, facts, rng)
            for t in templates[start : start + chunk]
        ]
        tokens, mask, _ = collate(examples, device)
        _, hidden, _ = model(tokens, mask, return_hidden=True)
        lengths = (~mask).sum(dim=1) - 1
        index = torch.arange(tokens.shape[0], device=device)
        normalized = model.final_norm(hidden[-1])[index, lengths]
        features.append(normalized.float().cpu().numpy())
        labels.extend(int(t.open_label) for t in templates[start : start + chunk])
    return np.concatenate(features, axis=0), np.asarray(labels, dtype=int)


def fit_direction(model, train_t, val_t, representation, device):
    train_x, train_y = collect_features(model, train_t, representation, device, seed=9300)
    val_x, val_y = collect_features(model, val_t, representation, device, seed=9400)
    selected = binary_mask(train_y)
    selected_val = binary_mask(val_y)
    x_train = train_x[selected]
    y_train = (train_y[selected] == UNKNOWN).astype(int)
    x_val = val_x[selected_val]
    y_val = (val_y[selected_val] == UNKNOWN).astype(int)

    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, max_iter=5000, class_weight="balanced"),
        ).fit(x_train, y_train)
        val_auc = float(roc_auc_score(y_val, clf.predict_proba(x_val)[:, 1]))
        if best is None or val_auc > best[0]:
            best = (val_auc, c_value, clf)

    val_auc, c_value, clf = best
    scale = clf.named_steps["standardscaler"].scale_
    coef = clf.named_steps["logisticregression"].coef_[0]
    direction = coef / np.where(scale == 0, 1.0, scale)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm == 0:
        raise RuntimeError("degenerate probe direction")
    return direction / norm, {
        "probe_val_auc": val_auc,
        "C": float(c_value),
        "direction_norm": norm,
    }


@torch.no_grad()
def evaluate_alpha(model, templates, representation, direction, alpha, device, seed, variants=4):
    symbols, facts = representation
    rng = np.random.default_rng(seed)
    all_probs = []
    direction_t = None if direction is None else torch.tensor(
        direction, dtype=torch.float32, device=device
    )
    for _ in range(variants):
        examples = [render_fresh(t, symbols, facts, rng) for t in templates]
        tokens, mask, _ = collate(examples, device)
        _, _, pooled = model(tokens, mask, return_hidden=True)
        if direction_t is not None and alpha != 0.0:
            pooled = pooled + alpha * direction_t
        logits = model.classifier(pooled)
        all_probs.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
    probs = np.mean(all_probs, axis=0)
    return metrics(probs.argmax(axis=1), probs, templates)


def select_alpha(model, templates, representation, direction, device, seed):
    base = evaluate_alpha(model, templates, representation, None, 0.0, device, seed)
    rows = []
    for alpha in ALPHAS:
        result = evaluate_alpha(model, templates, representation, direction, alpha, device, seed)
        feasible = (
            result["FALSE"] >= base["FALSE"] - 0.05
            and result["TRUE"] >= base["TRUE"] - 0.05
        )
        rows.append({"alpha": float(alpha), **result, "feasible": bool(feasible)})
    pool = [row for row in rows if row["feasible"]] or [rows[0]]
    selected = max(pool, key=lambda row: (row["balanced"], row["UNKNOWN"], -abs(row["alpha"])))
    return selected, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e78_readout_steering.json"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--checkpoints", type=Path, default=Path("research/results/e49_full"))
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
        for model_name in ("RR_fixed", "CR_online"):
            model = load_checkpoint(
                model_name, fold, args.seed, device, args.checkpoints
            )
            representation = REPRESENTATIONS[model_name]
            direction, probe_info = fit_direction(
                model, train_t, val_t, representation, device
            )
            random_direction = np.random.default_rng(7800 + fold).normal(size=direction.shape)
            random_direction /= np.linalg.norm(random_direction)
            permuted_direction = np.random.default_rng(7900 + fold).permutation(direction)
            permuted_direction /= np.linalg.norm(permuted_direction)

            base_val = evaluate_alpha(
                model, val_t, representation, None, 0.0, device, 9400 + fold, args.variants
            )
            selected, val_grid = select_alpha(
                model, val_t, representation, direction, device, 9400 + fold
            )
            selected_random, random_grid = select_alpha(
                model, val_t, representation, random_direction, device, 9400 + fold
            )
            selected_permuted, permuted_grid = select_alpha(
                model, val_t, representation, permuted_direction, device, 9400 + fold
            )

            base_test = evaluate_alpha(
                model, test_t, representation, None, 0.0, device, 9500 + fold, args.variants
            )
            steered_test = evaluate_alpha(
                model, test_t, representation, direction, selected["alpha"], device,
                9500 + fold, args.variants,
            )
            random_test = evaluate_alpha(
                model, test_t, representation, random_direction, selected_random["alpha"], device,
                9500 + fold, args.variants,
            )
            permuted_test = evaluate_alpha(
                model, test_t, representation, permuted_direction, selected_permuted["alpha"], device,
                9500 + fold, args.variants,
            )
            row = {
                "fold": fold,
                "model": model_name,
                "probe": probe_info,
                "val_base": base_val,
                "val_grid": val_grid,
                "val_random_grid": random_grid,
                "val_permuted_grid": permuted_grid,
                "selected": selected,
                "selected_random": selected_random,
                "selected_permuted": selected_permuted,
                "test_base": base_test,
                "test_steered": steered_test,
                "test_random": random_test,
                "test_permuted": permuted_test,
            }
            rows.append(row)
            print(json.dumps({
                "fold": fold,
                "model": model_name,
                "probe_val_auc": probe_info["probe_val_auc"],
                "alpha": selected["alpha"],
                "base": base_test,
                "steered": steered_test,
                "random": random_test,
                "permuted": permuted_test,
            }), flush=True)

    summary = {}
    for model_name in ("RR_fixed", "CR_online"):
        selected = [row for row in rows if row["model"] == model_name]
        summary[model_name] = {}
        for key in ("test_base", "test_steered", "test_random", "test_permuted"):
            summary[model_name][key] = {
                metric: float(np.mean([row[key][metric] for row in selected]))
                for metric in ("balanced", "TRUE", "FALSE", "UNKNOWN", "unknown_vs_false_auc")
            }

    rr = summary["RR_fixed"]
    status = {
        "E78-P1": bool(
            rr["test_steered"]["UNKNOWN"] - rr["test_base"]["UNKNOWN"] >= 0.10
            and rr["test_base"]["FALSE"] - rr["test_steered"]["FALSE"] <= 0.05
        ),
        "E78-P2": bool(
            rr["test_steered"]["balanced"] - rr["test_random"]["balanced"] >= 0.05
            and rr["test_steered"]["balanced"] - rr["test_permuted"]["balanced"] >= 0.05
        ),
    }
    payload = {
        "scope": "E49 seed-4 tiny checkpoints; causal final-state steering; no retraining",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "alphas": list(ALPHAS),
        "summary": summary,
        "status": status,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
