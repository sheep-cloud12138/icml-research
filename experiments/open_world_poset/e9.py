"""E9: mixed complete-cover and partial-positive training in one model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate, summarize_eval
from .e1b import train_one
from .e1e import split_query_bank
from .e8 import build_partial_bank, conditional_stats, sample_examples
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    balanced_examples,
    build_negative_four_bank,
)


def mixed_examples(e1e_bank, e8_bank, mode, rng, n_per_label):
    if mode == "train":
        e1e = balanced_examples(
            e1e_bank,
            tuple(range(16)),
            rng,
            n_per_label,
            0,
        )
        e8 = sample_examples(
            e8_bank,
            rng,
            {
                (TRUE, None): n_per_label,
                (FALSE, None): n_per_label,
                (UNKNOWN, TRUE): n_per_label // 2,
                (UNKNOWN, FALSE): n_per_label // 2,
            },
            allow_repeats=True,
        )
    else:
        e1e = balanced_examples(
            e1e_bank,
            tuple(range(16)),
            rng,
            min(n_per_label, 100),
            0,
        )
        e8 = sample_examples(
            e8_bank,
            rng,
            {
                (TRUE, None): 80,
                (FALSE, None): 240,
                (UNKNOWN, TRUE): 240,
                (UNKNOWN, FALSE): 300,
            },
        )
    return e1e + e8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e9_pilot"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--train-per-label", type=int, default=1000)
    ap.add_argument("--e8-repeats", type=int, default=250)
    ap.add_argument("--e8-max-per-poset", type=int, default=400)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    posets4 = enumerate_posets(4)
    e1e_bank = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    e1e_train, e1e_val, e1e_test = split_query_bank(e1e_bank, 4)
    e8_bank = build_partial_bank(
        posets4,
        np.random.default_rng(8100),
        repeats=args.e8_repeats,
        max_per_poset=args.e8_max_per_poset,
    )
    e8_train, e8_val, e8_test = split_query_bank(e8_bank, 4)

    data_rng = np.random.default_rng(9300)
    train_examples = mixed_examples(
        e1e_train, e8_train, "train", data_rng, args.train_per_label
    )
    val_examples = mixed_examples(e1e_val, e8_val, "val", data_rng, 100)
    e1e_test_examples = balanced_examples(
        e1e_test, tuple(range(16)), np.random.default_rng(9301), 700, 0
    )
    e8_test_examples = sample_examples(
        e8_test,
        np.random.default_rng(9302),
        {
            (TRUE, None): 100,
            (FALSE, None): 500,
            (UNKNOWN, TRUE): 350,
            (UNKNOWN, FALSE): 350,
        },
    )
    config = vars(args).copy()
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "train_size": len(train_examples),
            "val_size": len(val_examples),
            "e1e_test_size": len(e1e_test_examples),
            "e8_test_size": len(e8_test_examples),
            "data_seconds": time.perf_counter() - started,
        }
    )
    (args.out / "e9_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, indent=2), flush=True)

    reports = []
    for seed in args.seeds:
        model, train_info = train_one(
            seed,
            args,
            train_examples,
            val_examples,
            device,
            np.random.default_rng(100 + seed),
        )
        e1e_result = evaluate(model, e1e_test_examples, device)
        e8_result = evaluate(model, e8_test_examples, device)
        e1e_summary = summarize_eval(e1e_result)
        e8_summary = summarize_eval(e8_result)
        e8_true = conditional_stats(
            e8_result,
            (e8_result["open_label"] == UNKNOWN)
            & (e8_result["closed_label"] == TRUE),
        )
        e8_false = conditional_stats(
            e8_result,
            (e8_result["open_label"] == UNKNOWN)
            & (e8_result["closed_label"] == FALSE),
        )
        report = {
            "seed": seed,
            "train": train_info,
            "e1e_test": e1e_summary,
            "e8_test": e8_summary,
            "e8_unknown_true": e8_true,
            "e8_unknown_false": e8_false,
            "e8_false_rate_gap_false_minus_true": (
                e8_false.get("false_rate", float("nan"))
                - e8_true.get("false_rate", float("nan"))
            ),
        }
        reports.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e9_partial.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    aggregate = {
        "n_seeds": len(reports),
        "mean_e1e_true": float(np.mean([r["e1e_test"]["open_true_acc"] for r in reports])),
        "mean_e1e_false": float(np.mean([r["e1e_test"]["open_false_acc"] for r in reports])),
        "mean_e1e_unknown": float(
            np.mean([r["e1e_test"]["open_unknown_acc"] for r in reports])
        ),
        "mean_e1e_unknown_error_false_share": float(
            np.nanmean(
                [r["e1e_test"]["unknown_error_false_share"] for r in reports]
            )
        ),
        "mean_e8_unknown": float(
            np.mean([r["e8_test"]["open_unknown_acc"] for r in reports])
        ),
        "mean_e8_hidden_true_false_rate": float(
            np.mean([r["e8_unknown_true"]["false_rate"] for r in reports])
        ),
        "mean_e8_hidden_false_false_rate": float(
            np.mean([r["e8_unknown_false"]["false_rate"] for r in reports])
        ),
        "mean_e8_false_rate_gap": float(
            np.mean([r["e8_false_rate_gap_false_minus_true"] for r in reports])
        ),
    }
    (args.out / "e9_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
