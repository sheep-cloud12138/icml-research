"""E71: train ProofWriter with graph-order canonical entity names."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from research.e64_proofwriter_interface import (
    INSTRUCTION, infer, load_rows, render_explicit, train_one,
)
from research.e69_proofwriter_graph_names import render_graph_names


def summarize(rows):
    out = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        out[condition] = {}
        for interface in ("graph_canonical", "graph_random", "original_canonical", "original_random"):
            metrics = [row["test"][interface] for row in selected]
            out[condition][interface] = {
                "n": len(metrics),
                "balanced": float(np.mean([m["balanced"] for m in metrics])),
                "balanced_sd": float(np.std([m["balanced"] for m in metrics], ddof=1)),
                "recalls": {
                    name: float(np.mean([m["recalls"][name] for m in metrics]))
                    for name in ("TRUE", "FALSE", "UNKNOWN")
                },
                "unknown_to_false": float(np.mean([m["unknown_to_false"] for m in metrics])),
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("research/results/proofwriter_train_large.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("research/results/proofwriter_test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("research/results/e71_proofwriter_name_training.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("research/results/e71_checkpoints"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=8200)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_train = load_rows(args.train)
    test_rows = load_rows(args.test)
    rng = np.random.default_rng(20261102)
    by_label = defaultdict(list)
    for row in all_train:
        by_label[row["answer"]].append(row)
    train_rows, val_rows = [], []
    for label_rows in by_label.values():
        order = rng.permutation(len(label_rows))
        cut = int(0.8 * len(label_rows))
        train_rows.extend(label_rows[int(i)] for i in order[:cut])
        val_rows.extend(label_rows[int(i)] for i in order[cut:])

    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    conditions = {"CC_graph": "canonical", "CR_graph": "random"}
    rows = []
    started = time.perf_counter()
    for condition, mode in conditions.items():
        for seed in args.seeds:
            backbone, head, val_bal = train_one(
                seed, train_rows, val_rows, mode, args, tokenizer, device,
                render_fn=render_graph_names,
            )
            torch.save(
                {"backbone": backbone.state_dict(), "head": head.state_dict()},
                args.checkpoint_dir / f"{condition}_seed{seed}.pt",
            )
            test = {}
            for interface, render_fn, order in (
                ("graph_canonical", render_graph_names, "canonical"),
                ("graph_random", render_graph_names, "random"),
                ("original_canonical", render_explicit, "canonical"),
                ("original_random", render_explicit, "random"),
            ):
                test[interface] = infer(
                    backbone, head, test_rows, order, args.variants,
                    args.eval_seed + seed, tokenizer, device, args.max_length,
                    render_fn=render_fn,
                )
            row = {
                "condition": condition,
                "seed": seed,
                "train_mode": mode,
                "val_balanced": float(val_bal),
                "test": test,
            }
            rows.append(row)
            print(json.dumps({
                "condition": condition, "seed": seed,
                "val_balanced": float(val_bal),
                "graph_canonical": test["graph_canonical"]["balanced"],
                "graph_unknown": test["graph_canonical"]["recalls"]["UNKNOWN"],
            }), flush=True)
            torch.cuda.empty_cache()

    summary = summarize(rows)
    cc = summary["CC_graph"]["graph_canonical"]
    cr = summary["CR_graph"]["graph_canonical"]
    rr_baseline = 0.612037037037037
    rr_unknown = 0.011111111111111112
    status = {
        "E71-P1": bool(cc["balanced"] >= 0.67 and cc["recalls"]["UNKNOWN"] >= 0.20),
        "E71-P2": bool(cc["balanced"] - rr_baseline >= 0.05),
        "E71-P3": bool(cc["recalls"]["UNKNOWN"] - rr_unknown >= 0.15),
        "E71-P4": bool(cc["recalls"]["FALSE"] >= 0.80),
        "E71-P5": bool(cr["recalls"]["UNKNOWN"] >= 0.15 and abs(cr["balanced"] - cc["balanced"]) <= 0.04),
    }
    payload = {
        "scope": "ProofWriter; canonical entity names during training; same split as E65",
        "instruction": INSTRUCTION,
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "seed_counts": {
            label: sum(row["answer"] == label for row in train_rows)
            for label in ("True", "False", "Uncertain")
        },
        "summary": summary,
        "status": status,
        "baseline": {"source": "E69 RR_names graph-name canonical", "balanced": rr_baseline, "unknown": rr_unknown},
        "rows": [
            {**row, "test": {
                interface: {key: value for key, value in metric.items() if key not in ("pred", "prob")}
                for interface, metric in row["test"].items()
            }}
            for row in rows
        ],
        "elapsed_seconds": time.perf_counter() - started,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
