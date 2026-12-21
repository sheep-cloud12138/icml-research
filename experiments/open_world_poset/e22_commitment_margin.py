"""E22: a direct UNKNOWN-vs-commit margin objective for false commitment."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .e1 import collate, evaluate, summarize_eval
from .e1b import balanced_accuracy
from .e8 import build_partial_bank, split_prompt_bank
from .e8_analysis import build_examples as build_standard_examples
from .e14_uniform_generator import build_examples as build_balanced_examples
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import encode
from .tiny_model import TinyTransformer


def paired_test_examples(n_prompts: int = 350):
    bank = build_partial_bank(
        enumerate_posets(4),
        np.random.default_rng(8100),
        repeats=250,
        max_per_poset=400,
    )
    _, _, test_bank = split_prompt_bank(bank)
    pool = [template for template in test_bank if template.open_label == UNKNOWN]
    rng = np.random.default_rng(12345)
    indices = rng.choice(len(pool), size=n_prompts, replace=False)
    examples = []
    for index in indices:
        base = encode(pool[int(index)], 0, rng)
        examples.append(replace(base, closed_label=TRUE))
        examples.append(replace(base, closed_label=FALSE))
    return examples


def train_one(seed, args, train, val, device, margin, lam):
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
    best_score = -1e9
    best_balanced = -1.0
    best_commit = float("nan")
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
            loss = F.cross_entropy(logits, labels)
            ambiguous = labels == UNKNOWN
            if ambiguous.any():
                commit_logits = torch.stack((logits[:, FALSE], logits[:, TRUE]), dim=1).max(dim=1).values
                margin_loss = F.relu(commit_logits - logits[:, UNKNOWN] + margin).mean()
                loss = loss + lam * margin_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            seen += len(batch)
        scheduler.step()
        val_result = evaluate(model, val, device)
        val_bal = balanced_accuracy(val_result)[0]
        ambiguous = val_result["label"] == UNKNOWN
        val_commit = float((val_result["pred"][ambiguous] != UNKNOWN).mean())
        forced_true = float(
            (val_result["pred"][val_result["label"] == TRUE] == TRUE).mean()
        )
        score = val_bal - args.commit_penalty * val_commit
        if forced_true < args.min_forced_true:
            score = -1e9
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(1, seen),
                "val_balanced_acc": val_bal,
                "val_commit_rate": val_commit,
                "val_forced_true_acc": forced_true,
                "selection_score": score,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if score > best_score:
            best_score = score
            best_balanced = val_bal
            best_commit = val_commit
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {
        "best_val_balanced_acc": best_balanced,
        "best_val_commit_rate": best_commit,
        "best_selection_score": best_score,
        "history": history,
    }


def summarize_paired(pred, label, closed):
    mask = label == UNKNOWN
    pred = pred[mask]
    closed = closed[mask]
    committed = pred != UNKNOWN
    out = {
        "n": int(mask.sum()),
        "unknown_acc": float((pred == UNKNOWN).mean()),
        "commit_rate": float(committed.mean()),
        "false_share_committed": float((pred[committed] == FALSE).mean()) if committed.any() else float("nan"),
    }
    for name, value in (("hidden_true", TRUE), ("hidden_false", FALSE)):
        selected = closed == value
        chosen = pred[selected]
        chosen_committed = chosen != UNKNOWN
        out[name] = {
            "false_rate": float((chosen == FALSE).mean()),
            "true_rate": float((chosen == TRUE).mean()),
            "unknown_rate": float((chosen == UNKNOWN).mean()),
        }
    out["delta"] = out["hidden_false"]["false_rate"] - out["hidden_true"]["false_rate"]
    return out


def load_tiny(path, seed, device):
    model = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    model.load_state_dict(
        torch.load(path / f"model_seed{seed}.pt", map_location=torch.device("cpu"), weights_only=False)
    )
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e22_commitment_margin"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tune-seed", type=int, default=99)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--commit-penalty", type=float, default=0.5)
    ap.add_argument("--min-forced-true", type=float, default=0.5)
    ap.add_argument("--margin", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.25, 1.0, 4.0])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    paired = paired_test_examples()
    _, _, standard_test = build_standard_examples("prompt")
    baseline_dir = Path("research/results/e17_uniform5_pat8")

    def evaluate_model(train, val, seed, margin, lam):
        model, info = train_one(seed, args, train, val, device, margin, lam)
        paired_result = evaluate(model, paired, device)
        standard_result = evaluate(model, standard_test, device)
        return {
            "model": model,
            "train": info,
            "paired": summarize_paired(
                paired_result["pred"], paired_result["open_label"], paired_result["closed_label"]
            ),
            "standard": summarize_eval(standard_result),
            "standard_strata": summarize_paired(
                standard_result["pred"], standard_result["open_label"], standard_result["closed_label"]
            ),
        }

    tuning = []
    for margin in args.margin:
        for lam in args.lam:
            started = time.perf_counter()
            train, val, _ = build_balanced_examples(args.tune_seed)
            result = evaluate_model(train, val, args.tune_seed, margin, lam)
            tuning.append(
                {
                    "margin": margin,
                    "lam": lam,
                    "elapsed_seconds": time.perf_counter() - started,
                    "val": result["train"],
                    "paired": result["paired"],
                    "standard": result["standard"],
                    "standard_strata": result["standard_strata"],
                }
            )
            print(json.dumps(tuning[-1], indent=2), flush=True)
    best = max(tuning, key=lambda row: row["val"]["best_selection_score"])

    results = []
    for seed in args.seeds:
        train, val, _ = build_balanced_examples(seed)
        result = evaluate_model(train, val, seed, best["margin"], best["lam"])
        baseline = load_tiny(baseline_dir, seed, device)
        baseline_paired = evaluate(baseline, paired, device)
        baseline_standard = evaluate(baseline, standard_test, device)
        results.append(
            {
                "seed": seed,
                "train": result["train"],
                "paired": result["paired"],
                "standard": result["standard"],
                "standard_strata": result["standard_strata"],
                "baseline_paired": summarize_paired(
                    baseline_paired["pred"], baseline_paired["open_label"], baseline_paired["closed_label"]
                ),
                "baseline_standard": summarize_eval(baseline_standard),
                "baseline_standard_strata": summarize_paired(
                    baseline_standard["pred"], baseline_standard["open_label"], baseline_standard["closed_label"]
                ),
            }
        )
        print(json.dumps(results[-1], indent=2), flush=True)

    def mean(rows, key):
        values = []
        for row in rows:
            value = row
            for part in key.split("."):
                value = value[part]
            values.append(float(value))
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "values": values}

    aggregate = {}
    for name, rows in (("intervention", results), ("baseline", [{"paired": r["baseline_paired"], "standard": r["baseline_standard"], "standard_strata": r["baseline_standard_strata"]} for r in results])):
        aggregate[name] = {
            "paired_false_share_committed": mean(rows, "paired.false_share_committed"),
            "paired_unknown_acc": mean(rows, "paired.unknown_acc"),
            "paired_commit_rate": mean(rows, "paired.commit_rate"),
            "standard_gap": mean(rows, "standard_strata.delta"),
            "standard_unknown_acc": mean(rows, "standard.open_unknown_acc"),
            "standard_true_acc": mean(rows, "standard.open_true_acc"),
        }
    output = {"selected": {"margin": best["margin"], "lam": best["lam"]}, "aggregate": aggregate, "seeds": results, "tuning": tuning}
    (args.out / "e22_commitment_margin.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
