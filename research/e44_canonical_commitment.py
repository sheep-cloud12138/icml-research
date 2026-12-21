"""E44: can canonicalization remove residual false commitment?

Post-hoc repair experiment.  We reuse the strict E17 prompt split and compare
three representations on the same standard and paired tests:

  random  : original random symbol/fact draw
  facts   : canonical fact order, original symbol names
  full    : lexicographically smallest symbol+fact representation

The question is deliberately narrow: does a label-preserving input
canonicalization reduce FALSE commitment among paired UNKNOWN prompts without
sacrificing forced-label accuracy?  It is a post-hoc experiment, not a
pre-registered confirmation.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.open_world_poset import e8_analysis
from experiments.open_world_poset.e1 import collate, evaluate, summarize_eval
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.seq_data import (
    ARROW, BOS, EOS, FACT, NEG, OPEN, QUERY, SYM_OFFSET,
)
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.paired_eval import paired_test_examples as make_paired, summarize


def parse(example):
    tokens = example.tokens
    facts = []
    index = 2
    while index < len(tokens) and tokens[index] == FACT:
        a = int(tokens[index + 1]) - SYM_OFFSET
        b = int(tokens[index + 3]) - SYM_OFFSET
        neg = tokens[index + 2] == NEG
        facts.append((a, b, neg))
        index += 4
    if tokens[index] != QUERY or tokens[index + 4] != EOS:
        raise ValueError("unexpected token layout")
    query = (int(tokens[index + 1]) - SYM_OFFSET, int(tokens[index + 3]) - SYM_OFFSET)
    return facts, query


def make_tokens(facts, query):
    toks = [BOS, OPEN]
    for a, b, neg in facts:
        toks.extend((FACT, SYM_OFFSET + a, NEG if neg else ARROW, SYM_OFFSET + b))
    toks.extend((QUERY, SYM_OFFSET + query[0], ARROW, SYM_OFFSET + query[1], EOS))
    return tuple(toks)


def transform(example, representation):
    facts, query = parse(example)
    if representation == "random":
        tokens = example.tokens
    elif representation == "facts":
        ordered = sorted(facts, key=lambda x: (int(x[2]), x[0], x[1]))
        tokens = make_tokens(ordered, query)
    elif representation == "full":
        candidates = []
        for perm in itertools.permutations(range(4)):
            relabeled = [
                (int(perm[a]), int(perm[b]), neg) for a, b, neg in facts
            ]
            ordered = sorted(relabeled, key=lambda x: (int(x[2]), x[0], x[1]))
            q = (int(perm[query[0]]), int(perm[query[1]]))
            candidates.append(make_tokens(ordered, q))
        tokens = min(candidates)
    else:
        raise ValueError(representation)
    return replace(example, tokens=tokens)


def train_one(seed, train, val, device, epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed + 100)
    best = None
    stale = 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(order), 128):
            batch = [train[int(i)] for i in order[start:start + 128]]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        result = evaluate(model, val, device)
        recalls = []
        for label in (TRUE, FALSE, UNKNOWN):
            selected = (result["mode"] == 0) & (result["label"] == label)
            recalls.append(float((result["pred"][selected] == label).mean()))
        balanced = float(np.mean(recalls))
        if best is None or balanced > best[0]:
            best = (balanced, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best[1])
    return model, best[0]


def metrics(result):
    pred = result["pred"]
    label = result["label"]
    closed = result["closed_label"]
    mask = label == UNKNOWN
    committed = pred != UNKNOWN
    out = summarize(pred, label, closed)
    out["balanced_acc"] = float(np.mean([
        (pred[(label == value)] == value).mean() for value in (TRUE, FALSE, UNKNOWN)
    ]))
    out["forced_true_acc"] = float((pred[label == TRUE] == TRUE).mean())
    out["forced_false_acc"] = float((pred[label == FALSE] == FALSE).mean())
    out["unknown_acc"] = float((pred[label == UNKNOWN] == UNKNOWN).mean())
    out["false_share_committed"] = float((pred[committed] == FALSE).mean())
    out["unknown_error_false_share"] = (
        float((pred[(label == UNKNOWN) & (pred != UNKNOWN)] == FALSE).mean())
        if ((label == UNKNOWN) & (pred != UNKNOWN)).any() else float("nan")
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e44_canonical_commitment"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = e8_analysis.build_examples("prompt")
    paired = make_paired()
    payload = {"scope": "post-hoc repair; strict E17 prompt split; same paired bank", "conditions": {}}
    for representation in ("random", "facts", "full"):
        train_r = [transform(x, representation) for x in train]
        val_r = [transform(x, representation) for x in val]
        test_r = [transform(x, representation) for x in test]
        paired_r = [transform(x, representation) for x in paired]
        rows = []
        for seed in args.seeds:
            started = time.perf_counter()
            model, val_bal = train_one(
                seed, train_r, val_r, device, args.epochs, args.patience
            )
            standard = summarize_eval(evaluate(model, test_r, device))
            paired_result = evaluate(model, paired_r, device)
            row = {
                "seed": seed,
                "val_balanced_acc": val_bal,
                "standard": standard,
                "paired": metrics(paired_result),
                "elapsed_seconds": time.perf_counter() - started,
            }
            rows.append(row)
            print(json.dumps({"condition": representation, **row}, indent=2), flush=True)
            torch.save(model.state_dict(), args.out / f"{representation}_seed{seed}.pt")
        keys = ["balanced_acc", "forced_true_acc", "forced_false_acc", "unknown_acc", "false_share_committed", "delta", "commit_gap"]
        aggregate = {}
        for key in keys:
            vals = [r["paired"][key] for r in rows]
            aggregate[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values": vals}
        aggregate["standard_gap"] = {
            "mean": float(np.mean([r["standard"]["true_unknown_gap"] for r in rows])),
            "std": float(np.std([r["standard"]["true_unknown_gap"] for r in rows], ddof=1)),
            "values": [r["standard"]["true_unknown_gap"] for r in rows],
        }
        aggregate["standard_unknown"] = {
            "mean": float(np.mean([r["standard"]["open_unknown_acc"] for r in rows])),
            "values": [r["standard"]["open_unknown_acc"] for r in rows],
        }
        payload["conditions"][representation] = {"aggregate": aggregate, "seeds": rows}
    (args.out / "e44_canonical_commitment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
