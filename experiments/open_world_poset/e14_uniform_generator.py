"""E14: re-sample hidden labels uniformly from each prompt's version space."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .e1 import collate, evaluate, summarize_eval
from .e1b import balanced_accuracy
from .e8 import (
    build_partial_bank,
    conditional_stats,
    sample_examples,
    split_prompt_bank,
)
from .e8_analysis import fit_truth_probe
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import Template
from .tiny_model import TinyTransformer


def compatible_posets(posets, template):
    return [
        p
        for p in posets
        if all(p[a, b] for a, b in template.facts_pos)
        and all(not p[a, b] for a, b in template.facts_neg)
    ]


def reassign_bank(bank, rng):
    """Make hidden truth uniform among compatible completions."""
    posets = enumerate_posets(4)
    out = []
    for template in bank:
        compatible = compatible_posets(posets, template)
        if not compatible:
            continue
        a, b = template.query
        target_labels = (TRUE, FALSE) if template.open_label == UNKNOWN else (template.closed_label,)
        for target in target_labels:
            choices = [p for p in compatible if int(p[a, b]) == (target == TRUE)]
            if not choices:
                continue
            p = choices[int(rng.integers(len(choices)))]
            out.append(
                Template(
                    n=template.n,
                    iso_key=template.iso_key,
                    iso_class=template.iso_class,
                    query=template.query,
                    facts_pos=template.facts_pos,
                    facts_neg=template.facts_neg,
                    open_label=template.open_label,
                    closed_label=target,
                    posterior_true=template.posterior_true,
                    false_kind=template.false_kind,
                )
            )
    return out


def build_examples(seed=0):
    bank = build_partial_bank(
        enumerate_posets(4),
        np.random.default_rng(8100),
        repeats=250,
        max_per_poset=400,
    )
    train_bank, val_bank, test_bank = split_prompt_bank(bank)
    rng = np.random.default_rng(14000 + seed)
    train_bank = reassign_bank(train_bank, rng)
    val_bank = reassign_bank(val_bank, rng)
    test_bank = reassign_bank(test_bank, rng)
    data_rng = np.random.default_rng(14100 + seed)
    train = sample_examples(
        train_bank,
        data_rng,
        {
            (TRUE, None): 2000,
            (FALSE, None): 2000,
            (UNKNOWN, TRUE): 1000,
            (UNKNOWN, FALSE): 1000,
        },
        allow_repeats=True,
    )
    val = sample_examples(
        val_bank,
        data_rng,
        {
            (TRUE, None): 60,
            (FALSE, None): 300,
            (UNKNOWN, TRUE): 240,
            (UNKNOWN, FALSE): 300,
        },
    )
    test = sample_examples(
        test_bank,
        data_rng,
        {
            (TRUE, None): 80,
            (FALSE, None): 500,
            (UNKNOWN, TRUE): 350,
            (UNKNOWN, FALSE): 350,
        },
    )
    return train, val, test


def train_one(seed, args, train, val, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=16,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_state = None
    best_bal = -1.0
    stale = 0
    history = []
    rng = np.random.default_rng(seed + 100)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train))
        total = 0.0
        seen = 0
        for offset in range(0, len(order), args.batch_size):
            batch = [train[int(i)] for i in order[offset : offset + args.batch_size]]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            class_weight = torch.tensor(
                [1.0, 1.0, args.unknown_weight], dtype=torch.float32, device=device
            )
            loss = F.cross_entropy(logits, labels, weight=class_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            seen += len(batch)
        scheduler.step()
        val_result = evaluate(model, val, device)
        val_bal = balanced_accuracy(val_result)[0]
        history.append({"epoch": epoch, "train_loss": total / max(1, seen), "val_balanced_acc": val_bal})
        print(json.dumps(history[-1]), flush=True)
        if val_bal > best_bal:
            best_bal = val_bal
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best_bal, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e14_uniform"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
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
    ap.add_argument("--unknown-weight", type=float, default=1.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports = []
    for seed in args.seeds:
        started = time.perf_counter()
        train, val, test = build_examples(seed)
        model, best_bal, history = train_one(seed, args, train, val, device)
        val_result = evaluate(model, val, device, collect_hidden=True)
        test_result = evaluate(model, test, device, collect_hidden=True)
        train_result = evaluate(model, train, device, collect_hidden=True)
        probe = fit_truth_probe(train_result, val_result, test_result)
        unknown_true = conditional_stats(
            test_result,
            (test_result["open_label"] == UNKNOWN) & (test_result["closed_label"] == TRUE),
        )
        unknown_false = conditional_stats(
            test_result,
            (test_result["open_label"] == UNKNOWN) & (test_result["closed_label"] == FALSE),
        )
        report = {
            "seed": seed,
            "best_val_balanced_acc": best_bal,
            "history": history,
            "val": summarize_eval(val_result),
            "test": summarize_eval(test_result),
            "unknown_true": unknown_true,
            "unknown_false": unknown_false,
            "probe": probe,
            "gap": unknown_false["false_rate"] - unknown_true["false_rate"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        reports.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e14_partial.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    aggregate = {
        "n_seeds": len(reports),
        "mean_gap": float(np.nanmean([r["gap"] for r in reports])),
        "mean_unknown_true_false_rate": float(np.nanmean([r["unknown_true"]["false_rate"] for r in reports])),
        "mean_unknown_false_false_rate": float(np.nanmean([r["unknown_false"]["false_rate"] for r in reports])),
        "mean_probe_auc": float(np.nanmean([r["probe"]["test_auc"] for r in reports])),
        "mean_test": {
            key: float(np.nanmean([r["test"][key] for r in reports]))
            for key in ("open_true_acc", "open_false_acc", "open_unknown_acc", "true_unknown_gap")
        },
    }
    (args.out / "e14_stats.json").write_text(json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
