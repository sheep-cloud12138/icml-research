"""E41: does the fact-order effect require positional information?"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.orbit_invariance import (
    group_templates,
    grouped_folds,
    infer_templates,
    make_fold_data,
    train_one,
)


def mean_se(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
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
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--val-variants", type=int, default=1)
    ap.add_argument("--test-variants", type=int, default=8)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--train-per-label", type=int, default=900)
    ap.add_argument("--val-per-label", type=int, default=70)
    ap.add_argument("--test-per-label", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("research/results/e41_position_ablation.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    rows = []
    for position_mode in ("learned", "none"):
        for fold in args.folds:
            train_t, val_t, test_t, *_ = make_fold_data(groups, folds, fold, args)
            for symbol_mode, fact_mode in (("random", "random"), ("random", "canonical")):
                args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
                args.position_mode = position_mode
                for seed in args.seeds:
                    model, val_bal = train_one(seed, train_t, val_t, args, device)
                    seen = infer_templates(
                        model,
                        test_t,
                        np.random.default_rng(5100 + fold * 100 + seed),
                        symbol_mode,
                        fact_mode,
                        args.test_variants,
                        device,
                    )
                    canonical = None
                    if fact_mode == "canonical":
                        canonical = infer_templates(
                            model,
                            test_t,
                            np.random.default_rng(5200 + fold * 100 + seed),
                            "canonical",
                            "canonical",
                            args.test_variants,
                            device,
                        )
                    row = {
                        "position_mode": position_mode,
                        "condition": f"{symbol_mode}_{fact_mode}",
                        "fold": fold,
                        "seed": seed,
                        "val_bal": val_bal,
                        "seen": seen,
                        "canonical": canonical,
                    }
                    rows.append(row)
                    print(json.dumps({
                        "position": position_mode,
                        "condition": row["condition"],
                        "fold": fold,
                        "seed": seed,
                        "val_bal": val_bal,
                        "seen_bal": seen["balanced"],
                        "canonical_bal": None if canonical is None else canonical["balanced"],
                    }), flush=True)

    summary = {}
    for position_mode in ("learned", "none"):
        for condition in ("random_random", "random_canonical"):
            selected = [
                r for r in rows
                if r["position_mode"] == position_mode and r["condition"] == condition
            ]
            summary[f"{position_mode}/{condition}"] = {
                "runs": len(selected),
                "seen_mean": float(np.mean([r["seen"]["balanced"] for r in selected])),
                "seen_true": float(np.mean([r["seen"]["true"] for r in selected])),
                "seen_false": float(np.mean([r["seen"]["false"] for r in selected])),
                "seen_unknown": float(np.mean([r["seen"]["unknown"] for r in selected])),
                "seen_unknown_rate": float(np.mean([r["seen"]["unknown_rate"] for r in selected])),
                "canonical_mean": (
                    float(np.mean([r["canonical"]["balanced"] for r in selected]))
                    if selected[0]["canonical"] is not None else None
                ),
            }

    comparisons = {}
    for position_mode in ("learned", "none"):
        keyed = {}
        for r in rows:
            if r["position_mode"] == position_mode:
                keyed[(r["fold"], r["seed"], r["condition"])] = r["seen"]["balanced"]
        keys = sorted({(f, s) for f, s, _ in keyed})
        diffs = [
            keyed[(f, s, "random_canonical")] - keyed[(f, s, "random_random")]
            for f, s in keys
        ]
        comparisons[position_mode] = {"mean": float(np.mean(diffs)), "runs": len(diffs)}

    learned = comparisons["learned"]["mean"]
    none = comparisons["none"]["mean"]
    result = {
        "config": vars(args),
        "summary": summary,
        "comparisons": comparisons,
        "difference_in_differences": float(learned - none),
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "summary": summary,
        "comparisons": comparisons,
        "difference_in_differences": result["difference_in_differences"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
