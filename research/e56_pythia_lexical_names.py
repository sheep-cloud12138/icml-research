"""E56: Pythia-70M with multi-token, non-letter entity names."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import sample_templates
from research.pythia_orbit import evaluate, train


INTERFACES = {
    "cc": ("canonical", "canonical"),
    "cr": ("random", "canonical"),
    "rc": ("canonical", "random"),
    "rr": ("random", "random"),
}
CONDITIONS = {
    "RR": ("random", "random"),
    "CR": ("random", "canonical"),
    "CC": ("canonical", "canonical"),
}
NAMES = ["zuma", "kilo", "vora", "nemi"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("research/results/e56_pythia_lexical_fold0"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=782)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)
    test_keys = set(fold_groups[args.fold])
    val_keys = set(fold_groups[(args.fold + 1) % 5])
    all_keys = set().union(*(set(fold_groups[index]) for index in range(5)))
    train_keys = all_keys - test_keys - val_keys
    train_counts = {(TRUE, None): 700, (FALSE, None): 700,
                    (UNKNOWN, TRUE): 350, (UNKNOWN, FALSE): 350}
    val_counts = {(TRUE, None): 50, (FALSE, None): 50,
                  (UNKNOWN, TRUE): 25, (UNKNOWN, FALSE): 25}
    test_counts = {(TRUE, None): 80, (FALSE, None): 80,
                   (UNKNOWN, TRUE): 40, (UNKNOWN, FALSE): 40}
    train_t = sample_templates([t for key in train_keys for t in groups[key]], train_counts,
                               np.random.default_rng(9000 + args.fold))
    val_t = sample_templates([t for key in val_keys for t in groups[key]], val_counts,
                             np.random.default_rng(9100 + args.fold))
    test_t = sample_templates([t for key in test_keys for t in groups[key]], test_counts,
                              np.random.default_rng(9200 + args.fold))
    overlap = {
        "train_test": len({canon_prompt(t) for t in train_t} & {canon_prompt(t) for t in test_t}),
        "train_val": len({canon_prompt(t) for t in train_t} & {canon_prompt(t) for t in val_t}),
        "val_test": len({canon_prompt(t) for t in val_t} & {canon_prompt(t) for t in test_t}),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model_args = SimpleNamespace(
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, eval_seed=args.eval_seed,
    )
    rows = []
    start = time.perf_counter()
    for condition, (symbol_mode, fact_mode) in CONDITIONS.items():
        model_args.symbol_mode = symbol_mode
        model_args.fact_mode = fact_mode
        for seed in args.seeds:
            run_start = time.perf_counter()
            backbone, head, val_bal = train(
                seed, train_t, val_t, model_args, tokenizer, device, names=NAMES
            )
            test = {}
            for interface, (test_symbols, test_facts) in INTERFACES.items():
                test[interface] = evaluate(
                    backbone, head, test_t, tokenizer, model_args, device,
                    test_symbols, test_facts,
                    1 if (test_symbols, test_facts) == ("canonical", "canonical")
                    else args.variants,
                    names=NAMES,
                )
            row = {
                "condition": condition,
                "fold": args.fold,
                "seed": seed,
                "val_balanced_acc": float(val_bal),
                "test": test,
                "elapsed_seconds": float(time.perf_counter() - run_start),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    summary = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {}
        for interface in INTERFACES:
            summary[condition][interface] = {
                key: float(np.mean([row["test"][interface][key] for row in selected]))
                for key in ("balanced", "true", "false", "unknown")
            }

    cr = summary["CR"]
    preserve = float(np.mean([cr["cc"]["balanced"], cr["cr"]["balanced"]]))
    randomize = float(np.mean([cr["rc"]["balanced"], cr["rr"]["balanced"]]))
    status = {
        "E56-P1": bool(cr["cc"]["balanced"] - summary["RR"]["cc"]["balanced"] >= 0.03),
        "E56-P2": bool(preserve - randomize >= 0.10),
        "E56-P3": bool(abs(cr["cc"]["balanced"] - cr["cr"]["balanced"]) <= 0.05),
        "E56-P4": bool(cr["cc"]["balanced"] > summary["RR"]["cc"]["balanced"]
                       and summary["CC"]["cc"]["balanced"] > summary["RR"]["cc"]["balanced"]),
    }
    payload = {
        "scope": "Pythia-70M; multi-token lexical names; clean prompt-orbit split",
        "names": NAMES,
        "fold": args.fold,
        "overlap": overlap,
        "summary": summary,
        "fact_preserving_minus_randomizing": preserve - randomize,
        "status": status,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.out / "e56_pythia_lexical.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status,
                      "fact_preserving_minus_randomizing": preserve - randomize}, indent=2), flush=True)


if __name__ == "__main__":
    main()
