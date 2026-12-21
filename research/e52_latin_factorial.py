"""E52: full symbol/fact factorial on the Latin-square task."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.latin_orbit import LatinTemplate, infer_templates, make_bank, latin_groups, train_one
from research.orbit_invariance import grouped_folds, make_fold_data


CONDITIONS = {
    "RR": ("random", "random"),
    "CR": ("random", "canonical"),
    "RC": ("canonical", "random"),
    "CC": ("canonical", "canonical"),
}
INTERFACES = {
    "cc": ("canonical", "canonical"),
    "cr": ("random", "canonical"),
    "rc": ("canonical", "random"),
    "rr": ("random", "random"),
}


def fold_means(rows, condition, interface):
    by_fold = {}
    for row in rows:
        if row["condition"] == condition:
            by_fold.setdefault(row["fold"], []).append(row["test"][interface]["balanced"])
    return {fold: float(np.mean(values)) for fold, values in by_fold.items()}


def paired_bootstrap(rows, left, right, interface):
    a = fold_means(rows, left, interface)
    b = fold_means(rows, right, interface)
    folds = sorted(set(a) & set(b))
    diffs = np.array([a[fold] - b[fold] for fold in folds], dtype=float)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(5000):
        idx = rng.choice(len(diffs), size=len(diffs), replace=True)
        draws.append(float(np.mean(diffs[idx])))
    return {
        "mean": float(np.mean(diffs)),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
        "folds": [float(value) for value in diffs],
    }


def summarize(rows):
    summary = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {}
        for interface in INTERFACES:
            values = [row["test"][interface] for row in selected]
            summary[condition][interface] = {
                key: float(np.mean([value[key] for value in values]))
                for key in ("balanced", "true", "false", "unknown")
            }
        summary[condition]["runs"] = len(selected)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e52_latin_full"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--train-per-label", type=int, default=900)
    parser.add_argument("--val-per-label", type=int, default=70)
    parser.add_argument("--test-per-label", type=int, default=120)
    parser.add_argument("--bank-per-label", type=int, default=3000)
    parser.add_argument("--train-variants", type=int, default=1)
    parser.add_argument("--val-variants", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=20261102)
    parser.add_argument("--data-seed", type=int, default=20261103)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    raw, counts = make_bank(args.bank_per_label, 5150)
    bank = [LatinTemplate(*item) for item in raw]
    groups = latin_groups(bank)
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    print(json.dumps({"bank": len(bank), "labels": counts, "groups": len(groups)}), flush=True)

    rows = []
    for fold in args.folds:
        train_t, val_t, test_t, ntr, nva, nte = make_fold_data(groups, folds, fold, args)
        print(json.dumps({"fold": fold, "train_groups": ntr, "val_groups": nva,
                          "test_groups": nte, "test": len(test_t)}), flush=True)
        for condition, (symbol_mode, fact_mode) in CONDITIONS.items():
            for seed in args.seeds:
                args.symbol_mode = symbol_mode
                args.fact_mode = fact_mode
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                test = {}
                for j, (interface, (test_symbols, test_facts)) in enumerate(INTERFACES.items()):
                    test[interface] = infer_templates(
                        model,
                        test_t,
                        np.random.default_rng(9200 + fold * 100 + seed * 10 + j),
                        test_symbols,
                        test_facts,
                        1 if (test_symbols, test_facts) == ("canonical", "canonical") else 4,
                        device,
                    )
                row = {"condition": condition, "fold": fold, "seed": seed,
                       "val_bal": val_bal, "test": test}
                rows.append(row)
                print(json.dumps(row), flush=True)

    summary = summarize(rows)
    comparisons = {
        "cr_minus_cc_cc_interface": paired_bootstrap(rows, "CR", "CC", "cc"),
        "cr_minus_rr_cc_interface": paired_bootstrap(rows, "CR", "RR", "cc"),
        "cr_fact_preserving_minus_randomizing": paired_bootstrap(rows, "CR", "CR", "cc"),
    }
    cr = summary["CR"]
    comparisons["cr_fact_preserving_minus_randomizing"] = {
        "mean": float(np.mean([cr["cc"]["balanced"], cr["cr"]["balanced"]])),
        "contrast": float(np.mean([cr["cc"]["balanced"], cr["cr"]["balanced"]]))
        - float(np.mean([cr["rc"]["balanced"], cr["rr"]["balanced"]])),
    }
    status = {
        "E52-P1": bool(cr["cc"]["balanced"] - summary["CC"]["cc"]["balanced"] >= 0.05),
        "E52-P2": bool(comparisons["cr_fact_preserving_minus_randomizing"]["contrast"] >= 0.15),
        "E52-P3": bool(abs(cr["cc"]["balanced"] - cr["cr"]["balanced"]) <= 0.06),
        "E52-P4": bool(summary["RR"]["cc"]["balanced"]
                       <= min(summary[name]["cc"]["balanced"] for name in CONDITIONS)),
    }
    payload = {
        "config": vars(args) | {"out": str(args.out)},
        "bank_counts": counts,
        "groups": len(groups),
        "summary": summary,
        "comparisons": comparisons,
        "status": status,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "e52_latin_factorial.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"summary": summary, "comparisons": comparisons, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
