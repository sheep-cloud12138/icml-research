"""E43: Qwen2.5-0.5B boundary replication of the canonicalization factorial."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.orbit_invariance import group_templates, grouped_folds, make_fold_data
from research.pythia_orbit import batches, evaluate, make_texts


def train(seed, train_t, val_t, args, tok, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    head = torch.nn.Linear(backbone.config.hidden_size, 3).to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    best = None
    stale = 0
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        texts, labels = make_texts(
            train_t, rng, args.symbol_mode, args.fact_mode, 1
        )
        backbone.train()
        head.train()
        losses = []
        for enc, y in batches(texts, labels, tok, args.batch_size, device, True, rng):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = backbone(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                ).last_hidden_state
                lengths = enc["attention_mask"].sum(dim=1) - 1
                pooled = out[torch.arange(out.shape[0], device=device), lengths]
                logits = head(pooled.float())
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        val = evaluate(
            backbone,
            head,
            val_t,
            tok,
            args,
            device,
            args.symbol_mode,
            args.fact_mode,
            1,
        )
        print(json.dumps({
            "seed": seed,
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_bal": val["balanced"],
        }), flush=True)
        if best is None or val["balanced"] > best[0]:
            best = (
                val["balanced"],
                copy.deepcopy(backbone.state_dict()),
                copy.deepcopy(head.state_dict()),
            )
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    backbone.load_state_dict(best[1])
    head.load_state_dict(best[2])
    return backbone, head, float(best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("models/qwen2.5-0.5b-instruct"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--train-per-label", type=int, default=300)
    ap.add_argument("--val-per-label", type=int, default=50)
    ap.add_argument("--test-per-label", type=int, default=80)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--eval-seed", type=int, default=779)
    ap.add_argument("--out", type=Path, default=Path("research/results/e43_qwen_orbit.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    fold_args = SimpleNamespace(
        data_seed=args.data_seed,
        train_per_label=args.train_per_label,
        val_per_label=args.val_per_label,
        test_per_label=args.test_per_label,
    )
    train_t, val_t, test_t, *_ = make_fold_data(groups, folds, 0, fold_args)
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    rows = []
    start = time.perf_counter()
    for condition in (
        "random_random",
        "random_canonical",
        "canonical_canonical",
    ):
        symbol_mode, fact_mode = condition.split("_")
        args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
        for seed in args.seeds:
            backbone, head, val_bal = train(seed, train_t, val_t, args, tok, device)
            seen = evaluate(
                backbone, head, test_t, tok, args, device,
                symbol_mode, fact_mode, 8,
            )
            unseen = evaluate(
                backbone, head, test_t, tok, args, device,
                symbol_mode, fact_mode, 8, name_pool=(4, 5, 6, 7),
            )
            if condition == "random_canonical":
                canonical = evaluate(
                    backbone, head, test_t, tok, args, device,
                    "canonical", "canonical", 8,
                )
            else:
                canonical = None
            row = {
                "condition": condition,
                "seed": seed,
                "val_bal": val_bal,
                "seen": seen,
                "unseen": unseen,
                "canonical": canonical,
            }
            rows.append(row)
            print(json.dumps({
                "condition": condition,
                "seed": seed,
                "seen_bal": seen["balanced"],
                "unseen_bal": unseen["balanced"],
                "canonical_bal": None if canonical is None else canonical["balanced"],
            }), flush=True)
    summary = {}
    for condition in ("random_random", "random_canonical", "canonical_canonical"):
        selected = [r for r in rows if r["condition"] == condition]
        summary[condition] = {
            "runs": len(selected),
            "seen_balanced": float(np.mean([r["seen"]["balanced"] for r in selected])),
            "unseen_balanced": float(np.mean([r["unseen"]["balanced"] for r in selected])),
            "canonical_balanced": (
                float(np.mean([r["canonical"]["balanced"] for r in selected]))
                if selected[0]["canonical"] is not None else None
            ),
        }
    result = {
        "config": vars(args),
        "summary": summary,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "summary": summary,
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
