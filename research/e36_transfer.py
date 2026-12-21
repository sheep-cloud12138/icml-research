"""Cross-representation transfer experiment for orbit canonicalization."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import TRUE, FALSE, UNKNOWN, enumerate_posets
from research.orbit_invariance import (
    group_templates, grouped_folds, make_examples, make_fold_data,
    metrics, train_one,
)


TRAIN_MODES = [
    ("random", "random"),
    ("canonical", "random"),
    ("random", "canonical"),
    ("canonical", "canonical"),
]
TEST_MODES = list(TRAIN_MODES)


def all_probs(model, templates, seed, symbol_mode, fact_mode, variants, device, name_pool=None):
    rng = np.random.default_rng(seed)
    examples = make_examples(templates, rng, symbol_mode, fact_mode, variants, name_pool)
    result = evaluate(model, examples, device)
    return result["prob"].reshape(len(templates), variants, 3)


def summarize(probs, labels, variants):
    """Return ensemble, mean-single, and per-variant metrics."""
    n = len(labels)
    ensemble = probs.mean(axis=1)
    ens = metrics(ensemble.argmax(axis=1), labels)
    ens["entropy"] = float(np.mean(-(ensemble * np.log(np.clip(ensemble, 1e-12, 1.0))).sum(axis=1)))
    singles = []
    for v in range(variants):
        m = metrics(probs[:, v].argmax(axis=1), labels)
        m["entropy"] = float(np.mean(-(probs[:, v] * np.log(np.clip(probs[:, v], 1e-12, 1.0))).sum(axis=1)))
        singles.append(m)
    single_bal = [m["balanced"] for m in singles]
    return {
        "ensemble": ens,
        "single_mean": {k: float(np.mean([m[k] for m in singles])) for k in ("balanced", "true", "false", "unknown", "unknown_rate", "entropy")},
        "single_min": {k: float(np.min([m[k] for m in singles])) for k in ("balanced", "true", "false", "unknown", "unknown_rate", "entropy")},
        "single_max": {k: float(np.max([m[k] for m in singles])) for k in ("balanced", "true", "false", "unknown", "unknown_rate", "entropy")},
        "single_balanced": single_bal,
        "n": n,
        "labels": labels.tolist() if hasattr(labels, "tolist") else list(labels),
        "ensemble_pred": ensemble.argmax(axis=1).tolist(),
        "variant_preds": [probs[:, v].argmax(axis=1).tolist() for v in range(variants)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", type=int, default=8)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--train-per-label", type=int, default=900)
    ap.add_argument("--val-per-label", type=int, default=70)
    ap.add_argument("--test-per-label", type=int, default=120)
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--val-variants", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("research/results/e36_transfer.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    rows = []
    for f in range(min(args.folds, 5)):
        train_t, val_t, test_t, *_ = make_fold_data(groups, folds, f, args)
        # The fold sampler may return a different count; keep one fixed test list per fold.
        labels = np.array([t.open_label for t in test_t])
        print(json.dumps({"fold": f, "test_n": len(test_t), "test_labels": {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}}), flush=True)
        for train_sym, train_fact in TRAIN_MODES:
            for seed in args.seeds:
                args.symbol_mode = train_sym
                args.fact_mode = train_fact
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                train_name = f"{train_sym}_{train_fact}"
                for test_sym, test_fact in TEST_MODES:
                    test_name = f"{test_sym}_{test_fact}"
                    for name_kind, pool in (("seen", None), ("unseen", (4, 5, 6, 7))):
                        probs = all_probs(
                            model, test_t, 5000 + f * 1000 + seed * 10 + TEST_MODES.index((test_sym, test_fact)),
                            test_sym, test_fact, args.variants, device, pool,
                        )
                        sm = summarize(probs, labels, args.variants)
                        row = {
                            "fold": f, "seed": seed, "train": train_name, "test": test_name,
                            "name_set": name_kind, "val_bal": val_bal, **sm,
                        }
                        rows.append(row)
                        print(json.dumps({
                            "fold": f, "seed": seed, "train": train_name, "test": test_name,
                            "name_set": name_kind, "balanced": sm["ensemble"]["balanced"],
                            "single_mean": sm["single_mean"]["balanced"],
                        }), flush=True)
    agg = defaultdict(list)
    for r in rows:
        agg[(r["train"], r["test"], r["name_set"])].append(r)
    summary = {}
    for (train, test, name_kind), rs in agg.items():
        key = f"{train}__{test}__{name_kind}"
        summary[key] = {
            "runs": len(rs),
            "ensemble_balanced": float(np.mean([r["ensemble"]["balanced"] for r in rs])),
            "ensemble_true": float(np.mean([r["ensemble"]["true"] for r in rs])),
            "ensemble_false": float(np.mean([r["ensemble"]["false"] for r in rs])),
            "ensemble_unknown": float(np.mean([r["ensemble"]["unknown"] for r in rs])),
            "ensemble_unknown_rate": float(np.mean([r["ensemble"]["unknown_rate"] for r in rs])),
            "single_mean_balanced": float(np.mean([r["single_mean"]["balanced"] for r in rs])),
            "single_min_balanced": float(np.mean([r["single_min"]["balanced"] for r in rs])),
            "single_max_balanced": float(np.mean([r["single_max"]["balanced"] for r in rs])),
            "ensemble_minus_single": float(np.mean([
                r["ensemble"]["balanced"] - r["single_mean"]["balanced"] for r in rs
            ])),
            "n_test": int(rs[0]["n"]),
        }
    out = {
        "config": vars(args),
        "summary": summary,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "elapsed_seconds": out["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()


