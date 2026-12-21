"""Post-hoc bootstrap intervals for the frozen E1e, E4b, and E7b runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate
from .e1e import split_query_bank
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
    paired_examples,
)
from .tiny_model import TinyTransformer


def bootstrap_mean(values, n_boot=10000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
    }


def stratified_bootstrap(correct_by_seed, labels, n_boot=10000, seed=0):
    correct_by_seed = np.asarray(correct_by_seed, dtype=float)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    by_class = {
        cls: np.flatnonzero(labels == cls) for cls in (TRUE, FALSE, UNKNOWN)
    }
    out = {}
    for cls in (TRUE, FALSE, UNKNOWN):
        draws = []
        indices = by_class[cls]
        for _ in range(n_boot):
            chosen = rng.choice(indices, size=len(indices), replace=True)
            draws.append(correct_by_seed[:, chosen].mean())
        values = correct_by_seed[:, indices].mean(axis=1)
        out[str(cls)] = {
            "mean": float(values.mean()),
            "lo": float(np.quantile(draws, 0.025)),
            "hi": float(np.quantile(draws, 0.975)),
        }
    gaps = []
    for _ in range(n_boot):
        true_idx = rng.choice(by_class[TRUE], size=len(by_class[TRUE]), replace=True)
        unknown_idx = rng.choice(
            by_class[UNKNOWN], size=len(by_class[UNKNOWN]), replace=True
        )
        gaps.append(
            correct_by_seed[:, true_idx].mean()
            - correct_by_seed[:, unknown_idx].mean()
        )
    point = (
        correct_by_seed[:, by_class[TRUE]].mean()
        - correct_by_seed[:, by_class[UNKNOWN]].mean()
    )
    out["true_minus_unknown"] = {
        "mean": float(point),
        "lo": float(np.quantile(gaps, 0.025)),
        "hi": float(np.quantile(gaps, 0.975)),
    }
    return out


def build_e1e_data():
    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    bank4_train, bank4_val, bank4_test = split_query_bank(bank4, 4)
    all_classes = tuple(range(16))
    test_examples = balanced_examples(
        bank4_test, all_classes, np.random.default_rng(21), 700, 700
    )
    pairs = paired_examples(
        bank4_test, all_classes, np.random.default_rng(23), 400
    )
    bank7, _ = build_negative_random_bank(
        np.random.default_rng(7100), 7, 1500, repeats=1
    )
    test7_examples = five_element_examples(
        bank7, np.random.default_rng(24), 500
    )
    return test_examples, pairs, test7_examples


def e1e_intervals(out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_examples, pairs, test7_examples = build_e1e_data()
    preds, probs, labels, modes, open_labels, false_kinds = [], [], [], [], [], []
    pair_open, pair_closed, pair_open_label, pair_closed_label = [], [], [], []
    test7_preds, test7_labels = [], []
    for seed in (0, 1, 2):
        model = TinyTransformer(
            vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
        ).to(device)
        model.load_state_dict(
            torch.load(
                Path("research/results/e1e_pilot") / f"model_seed{seed}.pt",
                map_location=device,
            )
        )
        model.eval()
        result = evaluate(model, test_examples, device)
        result7 = evaluate(model, test7_examples, device)
        open_pred = evaluate(model, [pair[0] for pair in pairs], device)
        closed_pred = evaluate(model, [pair[1] for pair in pairs], device)
        preds.append(result["pred"])
        probs.append(result["prob"])
        labels.append(result["label"])
        modes.append(result["mode"])
        open_labels.append(result["open_label"])
        false_kinds.append(np.array([e.false_kind for e in test_examples], dtype=object))
        pair_open.append(open_pred["pred"])
        pair_closed.append(closed_pred["pred"])
        pair_open_label.append(open_pred["open_label"])
        pair_closed_label.append(closed_pred["closed_label"])
        test7_preds.append(result7["pred"])
        test7_labels.append(result7["label"])
        np.savez(
            out_path / f"e1e_ci_seed{seed}.npz",
            pred=result["pred"],
            prob=result["prob"],
            label=result["label"],
            mode=result["mode"],
            open_label=result["open_label"],
            false_kind=false_kinds[-1],
            pair_open=open_pred["pred"],
            pair_closed=closed_pred["pred"],
            pair_open_label=open_pred["open_label"],
            pair_closed_label=closed_pred["closed_label"],
            test7_pred=result7["pred"],
            test7_label=result7["label"],
        )
    preds = np.asarray(preds)
    labels = np.asarray(labels[0])
    open_mask = np.asarray(modes[0]) == 0
    correct = (preds == labels[None, :]).astype(float)
    out = {"test_open": stratified_bootstrap(correct[:, open_mask], labels[open_mask], seed=1)}
    error_false = []
    unknown_idx = np.flatnonzero(open_mask & (labels == UNKNOWN))
    rng = np.random.default_rng(2)
    for _ in range(10000):
        chosen = rng.choice(
            unknown_idx, size=len(unknown_idx), replace=True
        )
        errors = preds[:, chosen] != labels[None, chosen]
        error_false.append(
            float(np.sum((preds[:, chosen] == FALSE) & errors) / max(1, np.sum(errors)))
        )
    errors_all = preds[:, unknown_idx] != labels[None, unknown_idx]
    point = float(
        np.sum((preds[:, unknown_idx] == FALSE) & errors_all) / max(1, np.sum(errors_all))
    )
    out["unknown_error_false_share"] = {
        "mean": point,
        "lo": float(np.quantile(error_false, 0.025)),
        "hi": float(np.quantile(error_false, 0.975)),
    }
    kind_values = []
    for kind in ("reverse_path", "blocker"):
        indices = np.flatnonzero(
            open_mask
            & (labels == FALSE)
            & (np.asarray(false_kinds[0]) == kind)
        )
        kind_values.append(correct[:, indices].mean(axis=0))
    out["false_kind"] = {
        "reverse_path": bootstrap_mean(kind_values[0], seed=3),
        "blocker": bootstrap_mean(kind_values[1], seed=4),
    }
    pair_open = np.asarray(pair_open)
    pair_closed = np.asarray(pair_closed)
    pair_open_label = np.asarray(pair_open_label[0])
    pair_closed_label = np.asarray(pair_closed_label[0])
    selected = pair_closed_label == FALSE
    changed = pair_open[:, selected] != pair_closed[:, selected]
    out["open_closed_change"] = bootstrap_mean(changed.mean(axis=0), seed=5)
    unknown_to_false = (pair_open[:, selected] == UNKNOWN) & (
        pair_closed[:, selected] == FALSE
    )
    out["open_closed_unknown_to_false"] = bootstrap_mean(
        unknown_to_false.mean(axis=0), seed=6
    )
    test7_label = np.asarray(test7_labels[0])
    test7_correct = (np.asarray(test7_preds) == test7_label[None, :]).astype(float)
    out["test7"] = stratified_bootstrap(test7_correct, test7_label, seed=7)
    return out


def e4b_intervals(out_path):
    output = {}
    for n in (5, 6):
        raw = {}
        for seed in (0, 1, 2):
            data = np.load(out_path / f"e4b_raw_seed{seed}_n{n}.npz")
            raw[seed] = data
        output[str(n)] = {}
        for kind in ("blocker", "unknown"):
            base = np.asarray([raw[s][f"{kind}_base_pred"] for s in (0, 1, 2)])
            flip = np.asarray([raw[s][f"{kind}_flip_pred"] for s in (0, 1, 2)])
            control = np.asarray([raw[s][f"{kind}_control_pred"] for s in (0, 1, 2)])
            base_label = np.asarray([raw[s][f"{kind}_base_label"] for s in (0, 1, 2)])
            flip_label = np.asarray([raw[s][f"{kind}_flip_label"] for s in (0, 1, 2)])
            changed = (flip != base).astype(float) - (control != base).astype(float)
            values = changed.mean(axis=0)
            output[str(n)][kind] = bootstrap_mean(values, seed=10 + n)
    return output


def e7b_intervals(out_path):
    output = {}
    for seed in (0, 1, 2):
        data = np.load(out_path / f"e7_raw_seed{seed}.npz")
        logits = data["test_logits"]
        labels = data["test_labels"]
        z = data["test_z"]
        beta = float(data["beta"])
        base_pred = logits.argmax(axis=1)
        probe_pred = logits.copy()
        probe_pred[:, UNKNOWN] += beta * z
        probe_pred = probe_pred.argmax(axis=1)
        unknown_idx = np.flatnonzero(labels == UNKNOWN)
        true_idx = np.flatnonzero(labels == TRUE)
        rng = np.random.default_rng(30 + seed)
        gains = []
        true_drops = []
        for _ in range(10000):
            u = rng.choice(unknown_idx, size=len(unknown_idx), replace=True)
            t = rng.choice(true_idx, size=len(true_idx), replace=True)
            gains.append(
                float((probe_pred[u] == UNKNOWN).mean() - (base_pred[u] == UNKNOWN).mean())
            )
            true_drops.append(
                float((base_pred[t] == TRUE).mean() - (probe_pred[t] == TRUE).mean())
            )
        output[str(seed)] = {
            "unknown_gain": {
                "mean": float(np.mean(gains)),
                "lo": float(np.quantile(gains, 0.025)),
                "hi": float(np.quantile(gains, 0.975)),
            },
            "true_drop": {
                "mean": float(np.mean(true_drops)),
                "lo": float(np.quantile(true_drops, 0.025)),
                "hi": float(np.quantile(true_drops, 0.975)),
            },
        }
    return output


def main():
    root = Path("research/results")
    out = {
        "e1e": e1e_intervals(root / "e1e_pilot"),
        "e4b": e4b_intervals(root / "e4b_pilot"),
        "e7b": e7b_intervals(root / "e7b_pilot"),
    }
    (root / "bootstrap_ci.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
