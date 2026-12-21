"""E77: does an explicit consistency objective repair random fact order?"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.open_world_poset.e1 import collate, evaluate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import sample_templates
from research.e49_online_augmentation import (
    balanced_from_pred,
    eval_interface,
    render_fresh,
    train_epochs,
)


CONDITIONS = ("RR_one", "RR_two", "RR_consistency")
INTERFACES = {
    "native": ("random", "random", 0),
    "canonical": ("canon", "canon", 0),
    "raw_unseen": ("random", "random", 4),
}


def validation_balanced(model, val, device):
    result = evaluate(model, val, device)
    recalls = []
    for label in (TRUE, FALSE, UNKNOWN):
        selected = (result["mode"] == 0) & (result["label"] == label)
        recalls.append(float((result["pred"][selected] == label).mean()))
    return float(np.mean(recalls))


def train_two_view(seed, templates, val, device, epochs, patience, consistency_weight):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=17, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed + 100)
    best = None
    stale = 0
    for epoch in range(epochs):
        view1 = [render_fresh(t, "random", "random", rng) for t in templates]
        view2 = [render_fresh(t, "random", "random", rng) for t in templates]
        model.train()
        order = rng.permutation(len(view1))
        losses = []
        for start in range(0, len(order), 128):
            idx = [int(i) for i in order[start : start + 128]]
            tokens1, mask1, labels1 = collate([view1[i] for i in idx], device)
            tokens2, mask2, labels2 = collate([view2[i] for i in idx], device)
            logits1 = model(tokens1, mask1)
            logits2 = model(tokens2, mask2)
            loss = 0.5 * (
                F.cross_entropy(logits1, labels1)
                + F.cross_entropy(logits2, labels2)
            )
            if consistency_weight:
                p1 = torch.softmax(logits1, dim=-1)
                p2 = torch.softmax(logits2, dim=-1)
                symmetric_kl = 0.5 * (
                    F.kl_div(torch.log_softmax(logits1, dim=-1), p2, reduction="batchmean")
                    + F.kl_div(torch.log_softmax(logits2, dim=-1), p1, reduction="batchmean")
                )
                loss = loss + consistency_weight * symmetric_kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        score = validation_balanced(model, val, device)
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)), "val_bal": score}), flush=True)
        if best is None or score > best[0]:
            best = (score, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best[1])
    return model, float(best[0])


def bootstrap_diff(a, b, draws=20000, seed=20261106):
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(draws, len(diffs)), replace=True).mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "positive_folds": int((diffs > 0).sum()),
        "n_folds": int(len(diffs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e77_explicit_invariance_consistency.json"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--consistency-weight", type=float, default=0.5)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key, items in groups.items():
        fold_groups[bucket(key)].append(key)

    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000, (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300, (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}

    rows = []
    start_time = time.perf_counter()
    for fold in args.folds:
        test_keys = set(fold_groups[fold])
        val_keys = set(fold_groups[(fold + 1) % 5])
        all_keys = set().union(*(set(fold_groups[f]) for f in range(5)))
        train_keys = all_keys - test_keys - val_keys
        train_pool = sample_templates(
            [t for k in train_keys for t in groups[k]], train_counts,
            np.random.default_rng(9000 + fold),
        )
        val_pool = sample_templates(
            [t for k in val_keys for t in groups[k]], val_counts,
            np.random.default_rng(9100 + fold),
        )
        test_pool = sample_templates(
            [t for k in test_keys for t in groups[k]], test_counts,
            np.random.default_rng(9200 + fold),
        )
        val_examples = [
            render_fresh(t, "random", "random", np.random.default_rng(9400 + i))
            for i, t in enumerate(val_pool)
        ]
        print(json.dumps({"fold": fold, "sizes": {"train": len(train_pool), "val": len(val_pool), "test": len(test_pool)}}), flush=True)

        for condition in CONDITIONS:
            for seed in args.seeds:
                run_start = time.perf_counter()
                if condition == "RR_one":
                    model, val_bal = train_epochs(
                        seed, train_pool, "random", "random", None, val_examples,
                        device, args.epochs, args.patience,
                    )
                else:
                    weight = args.consistency_weight if condition == "RR_consistency" else 0.0
                    model, val_bal = train_two_view(
                        seed, train_pool, val_examples, device,
                        args.epochs, args.patience, weight,
                    )
                results = {}
                for interface, (symbols, facts, offset) in INTERFACES.items():
                    pred, _ = eval_interface(
                        model, test_pool, symbols, facts, offset, device,
                        args.variants, 9500 + fold * 100 + seed,
                    )
                    results[interface] = balanced_from_pred(test_pool, pred)
                row = {
                    "fold": fold,
                    "seed": seed,
                    "condition": condition,
                    "val_balanced_acc": float(val_bal),
                    "results": results,
                    "elapsed_seconds": float(time.perf_counter() - run_start),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)

    summary = {}
    for condition in CONDITIONS:
        summary[condition] = {}
        selected = [row for row in rows if row["condition"] == condition]
        for interface in INTERFACES:
            summary[condition][interface] = {
                metric: float(np.mean([row["results"][interface][metric] for row in selected]))
                for metric in ("balanced_acc", "true_acc", "false_acc", "unknown_acc")
            }

    fold_metric = {}
    for condition in CONDITIONS:
        fold_metric[condition] = {}
        for interface in INTERFACES:
            for metric in ("balanced_acc", "true_acc", "false_acc", "unknown_acc"):
                fold_metric[condition][f"{interface}_{metric}"] = [
                    float(np.mean([
                        row["results"][interface][metric]
                        for row in rows
                        if row["condition"] == condition and row["fold"] == fold
                    ]))
                    for fold in args.folds
                ]

    paired = {}
    for name, a, b in (
        ("consistency_minus_two", "RR_consistency", "RR_two"),
        ("two_minus_one", "RR_two", "RR_one"),
        ("consistency_minus_one", "RR_consistency", "RR_one"),
    ):
        paired[name] = {}
        for key in fold_metric[a]:
            paired[name][key] = bootstrap_diff(fold_metric[a][key], fold_metric[b][key])

    p1_bal = paired["consistency_minus_two"]["canonical_balanced_acc"]
    p1_unk = paired["consistency_minus_two"]["canonical_unknown_acc"]
    p2_bal = paired["two_minus_one"]["canonical_balanced_acc"]
    p2_unk = paired["two_minus_one"]["canonical_unknown_acc"]
    two_gap = float(np.mean([
        abs(a - b) for a, b in zip(
            fold_metric["RR_two"]["native_balanced_acc"],
            fold_metric["RR_two"]["canonical_balanced_acc"],
        )
    ]))
    cons_gap = float(np.mean([
        abs(a - b) for a, b in zip(
            fold_metric["RR_consistency"]["native_balanced_acc"],
            fold_metric["RR_consistency"]["canonical_balanced_acc"],
        )
    ]))
    status = {
        "E77-P1": bool(
            p1_bal["mean"] >= 0.05 and p1_unk["mean"] >= 0.08
            and p1_bal["ci95"][0] > 0.0 and p1_unk["ci95"][0] > 0.0
        ),
        "E77-P2": bool(p2_bal["mean"] <= 0.03 and p2_unk["mean"] <= 0.05),
        "E77-P3": bool(two_gap - cons_gap >= 0.05),
        "E77-P4": bool(
            summary["RR_consistency"]["canonical"]["true_acc"] > 0.50
            and summary["RR_consistency"]["canonical"]["false_acc"] > 0.50
        ),
    }
    payload = {
        "scope": "tiny Transformer; E49 clean prompt-orbit folds; explicit consistency intervention",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "summary": summary,
        "gap_native_canonical": {"RR_two": two_gap, "RR_consistency": cons_gap},
        "paired_fold_bootstrap": paired,
        "status": status,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start_time,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "gap": payload["gap_native_canonical"], "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
