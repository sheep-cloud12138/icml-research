"""E69: graph-order canonical names on the frozen E65 checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from research.e64_proofwriter_interface import infer, load_rows, render_explicit
from research.e65_proofwriter_names import (
    ANIMALS,
    PERSONS,
    PATTERN,
    SOURCE_TO_POOL,
    _apply_names,
)
from research.e66_proofwriter_canonical_names import load_checkpoint
from research.e58_proofwriter_order import canonical_premises, split_sentences


SOURCE_TO_POOL_LOWER = {name.lower(): pool for name, pool in SOURCE_TO_POOL.items()}


def graph_mapping(theory: str, question: str):
    ordered = " ".join(canonical_premises(split_sentences(theory), "sort"))
    ordered = ordered + " " + question
    sources = []
    seen = set()
    for match in PATTERN.finditer(ordered):
        key = match.group(0)
        if key.lower() not in seen:
            sources.append(key)
            seen.add(key.lower())
    animal_index = 0
    person_index = 0
    mapping = {}
    for key in sources:
        pool = SOURCE_TO_POOL_LOWER.get(key.lower(), ANIMALS)
        if pool is ANIMALS:
            replacement = ANIMALS[animal_index % len(ANIMALS)]
            animal_index += 1
        else:
            replacement = PERSONS[person_index % len(PERSONS)]
            person_index += 1
        mapping[key] = replacement if key[0].isupper() else replacement.lower()
        mapping[key.lower()] = replacement.lower()
    return mapping


def render_graph_names(theory: str, question: str, mode: str, rng: np.random.Generator) -> str:
    mapping = graph_mapping(theory, question)
    return render_explicit(_apply_names(theory, mapping), _apply_names(question, mapping), mode, rng)


def summarize(rows):
    out = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        metrics = [row["test"]["graph_names_canonical"] for row in selected]
        out[condition] = {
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
    parser.add_argument("--test", type=Path, default=Path("research/results/proofwriter_test.jsonl"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("research/results/e65_checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("research/results/e69_proofwriter_graph_names.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=8200)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_rows = load_rows(args.test)
    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    rows = []
    started = time.perf_counter()
    for condition in ("RR_names", "CR_names"):
        for seed in args.seeds:
            backbone, head = load_checkpoint(
                args.checkpoint_dir / f"{condition}_seed{seed}.pt", device
            )
            metric = infer(
                backbone, head, test_rows, "canonical", args.variants,
                args.eval_seed + seed, tokenizer, device, args.max_length,
                render_fn=render_graph_names,
            )
            rows.append({"condition": condition, "seed": seed, "test": {
                "graph_names_canonical": {
                    key: value for key, value in metric.items()
                    if key not in ("pred", "prob")
                }
            }})
            print(json.dumps({"condition": condition, "seed": seed}), flush=True)
            torch.cuda.empty_cache()
    payload = {
        "scope": "E65 checkpoints evaluated with graph-order canonical names",
        "sizes": {"test": len(test_rows)},
        "seeds": args.seeds,
        "summary": summarize(rows),
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
