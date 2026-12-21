"""E65: random entity names plus premise order on ProofWriter."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from research.e64_proofwriter_interface import (
    INSTRUCTION,
    infer,
    load_rows,
    render_explicit,
    train_one,
)


ANIMALS = (
    "badger", "beaver", "bison", "camel", "deer", "ferret", "goat", "hedgehog",
    "jaguar", "koala", "lemur", "mole", "otter", "panda", "raccoon", "seal",
    "turtle", "vulture", "walrus", "zebra",
)
PERSONS = (
    "Alice", "Ben", "Cara", "Dylan", "Ella", "Felix", "Grace", "Henry", "Ivy",
    "Jack", "Kara", "Leo", "Mia", "Noah", "Olive", "Peter", "Quinn", "Rose",
    "Sam", "Tara",
)
SOURCE_ENTITIES = (
    "bald eagle", "squirrel", "rabbit", "tiger", "mouse", "bear", "lion", "cow",
    "dog", "cat", "Charlie", "Gary", "Erin", "Harry", "Anne", "Fiona", "Dave", "Bob",
)
SOURCE_TO_POOL = {
    **{name: ANIMALS for name in SOURCE_ENTITIES[:-8]},
    **{name: PERSONS for name in SOURCE_ENTITIES[-8:]},
}
PATTERN = re.compile("|".join(re.escape(name) for name in sorted(SOURCE_ENTITIES, key=len, reverse=True)))


def _name_mapping(text: str, rng: np.random.Generator):
    sources = []
    for match in PATTERN.finditer(text):
        key = match.group(0)
        if key.lower() not in {item.lower() for item in sources}:
            sources.append(key)
    mapping = {}
    for key in sources:
        lowered = key.lower()
        category = lowered if lowered in SOURCE_TO_POOL else key
        pool = SOURCE_TO_POOL[category]
        available = [name for name in pool if name not in mapping.values()]
        replacement = available[int(rng.integers(len(available)))]
        mapping[key] = replacement
        mapping[key.lower()] = replacement
    return mapping


def _apply_names(text: str, mapping):
    def replace(match):
        key = match.group(0)
        replacement = mapping.get(key, mapping.get(key.lower(), key))
        if key[0].isupper() and replacement:
            replacement = replacement[0].upper() + replacement[1:]
        return replacement
    return PATTERN.sub(replace, text)


def render_random_names(theory: str, question: str, mode: str, rng: np.random.Generator) -> str:
    mapping = _name_mapping(theory + " " + question, rng)
    return render_explicit(_apply_names(theory, mapping), _apply_names(question, mapping), mode, rng)


def summarize(rows):
    out = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        out[condition] = {}
        for interface in ("original_canonical", "original_random", "renamed_canonical", "renamed_random"):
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
    parser.add_argument("--out", type=Path, default=Path("research/results/e65_proofwriter_names.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=8100)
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
    conditions = {"RR_names": "random", "CR_names": "canonical"}
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    for condition, mode in conditions.items():
        for seed in args.seeds:
            backbone, head, val_bal = train_one(
                seed, train_rows, val_rows, mode, args, tokenizer, device,
                render_fn=render_random_names,
            )
            if args.checkpoint_dir is not None:
                torch.save(
                    {"backbone": backbone.state_dict(), "head": head.state_dict()},
                    args.checkpoint_dir / f"{condition}_seed{seed}.pt",
                )
            test = {}
            for name, render_fn in (
                ("original", render_explicit),
                ("renamed", render_random_names),
            ):
                for order in ("canonical", "random"):
                    test[f"{name}_{order}"] = infer(
                        backbone, head, test_rows, order, args.variants,
                        args.eval_seed + seed, tokenizer, device, args.max_length,
                        render_fn=render_fn,
                    )
            row = {
                "condition": condition,
                "seed": seed,
                "train_mode": mode,
                "val_balanced": val_bal,
                "test": test,
            }
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "test"}), flush=True)
            torch.cuda.empty_cache()
    payload = {
        "scope": "large balanced ProofWriter subset; consistent random entity names and premise order",
        "instruction": INSTRUCTION,
        "seeds": args.seeds,
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "seed_counts": {label: sum(row["answer"] == label for row in train_rows) for label in ("True", "False", "Uncertain")},
        "summary": summarize(rows),
        "rows": [
            {**row, "test": {interface: {key: value for key, value in metric.items()
                                         if key not in ("pred", "prob")}
                             for interface, metric in row["test"].items()}}
            for row in rows
        ],
        "elapsed_seconds": time.perf_counter() - started,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
