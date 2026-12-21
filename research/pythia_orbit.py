"""Pythia-70M replication of the orbit-canonicalization experiment."""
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
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from research.orbit_invariance import canonical_key, group_templates, grouped_folds, make_fold_data, metrics


def text_for(t, rng, symbol_mode: str, fact_mode: str, name_pool=None, names=None):
    if names is None:
        max_index = max(name_pool) if name_pool is not None else t.n - 1
        names = [chr(97 + i) for i in range(max_index + 1)]
    if symbol_mode == "canonical":
        _, perm = canonical_key(t, include_query=True)
    else:
        pool = tuple(range(t.n)) if name_pool is None else tuple(name_pool)
        perm = np.array([pool[int(i)] for i in rng.permutation(t.n)], dtype=int)
    facts = [(int(perm[a]), int(perm[b]), 0) for a, b in t.facts_pos]
    facts += [(int(perm[a]), int(perm[b]), 1) for a, b in t.facts_neg]
    if fact_mode == "canonical":
        facts = sorted(facts, key=lambda x: (x[2], x[0], x[1]))
    else:
        order = rng.permutation(len(facts))
        facts = [facts[int(i)] for i in order]
    q = (int(perm[t.query[0]]), int(perm[t.query[1]]))
    pieces = ["OPEN"]
    for a, b, negative in facts:
        pieces.append(f"{names[a]} {'!=' if negative else '->'} {names[b]}")
    pieces.append(f"QUERY {names[q[0]]} -> {names[q[1]]}")
    return " | ".join(pieces)


def make_texts(templates, rng, symbol_mode, fact_mode, variants, name_pool=None, names=None):
    texts, labels = [], []
    for t in templates:
        for _ in range(variants):
            texts.append(text_for(t, rng, symbol_mode, fact_mode, name_pool, names))
            labels.append(t.open_label)
    return texts, labels


def batches(texts, labels, tok, batch_size, device, shuffle=False, rng=None):
    order = np.arange(len(texts))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[int(i)] for i in idx], padding=True, truncation=True, max_length=96, return_tensors="pt")
        yield {k: v.to(device) for k, v in enc.items()}, torch.tensor([labels[int(i)] for i in idx], device=device)


@torch.inference_mode()
def evaluate(backbone, head, templates, tok, args, device, symbol_mode, fact_mode, variants, name_pool=None, names=None):
    rng = np.random.default_rng(args.eval_seed)
    texts, labels = make_texts(templates, rng, symbol_mode, fact_mode, variants, name_pool, names)
    probs = []
    for enc, _ in batches(texts, labels, tok, 128, device):
        out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        lengths = enc["attention_mask"].sum(dim=1) - 1
        pooled = out[torch.arange(out.shape[0], device=device), lengths]
        probs.append(torch.softmax(head(pooled.float()), dim=-1).cpu().numpy())
    probs = np.concatenate(probs).reshape(len(templates), variants, 3).mean(axis=1)
    pred = probs.argmax(axis=1)
    labels = np.array([t.open_label for t in templates])
    out = metrics(pred, labels)
    out["entropy"] = float(np.mean(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)))
    return out


def train(seed, train_t, val_t, args, tok, device, names=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained("models/pythia-70m", local_files_only=True, torch_dtype=torch.float32).to(device)
    head = torch.nn.Linear(backbone.config.hidden_size, 3).to(device)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    best = None
    stale = 0
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        texts, labels = make_texts(train_t, rng, args.symbol_mode, args.fact_mode, 1, names=names)
        backbone.train()
        head.train()
        losses = []
        for enc, y in batches(texts, labels, tok, args.batch_size, device, True, rng):
            out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = out[torch.arange(out.shape[0], device=device), lengths]
            loss = F.cross_entropy(head(pooled), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        val = evaluate(backbone, head, val_t, tok, args, device, args.symbol_mode, args.fact_mode, 1, names=names)
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)), "val_bal": val["balanced"]}), flush=True)
        if best is None or val["balanced"] > best[0]:
            best = (val["balanced"], copy.deepcopy(backbone.state_dict()), copy.deepcopy(head.state_dict()))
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--train-per-label", type=int, default=700)
    ap.add_argument("--val-per-label", type=int, default=50)
    ap.add_argument("--test-per-label", type=int, default=80)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--eval-seed", type=int, default=777)
    ap.add_argument("--out", type=Path, default=Path("research/results/pythia_orbit.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    fold_args = SimpleNamespace(
        data_seed=args.data_seed, train_per_label=args.train_per_label,
        val_per_label=args.val_per_label, test_per_label=args.test_per_label,
    )
    train_t, val_t, test_t, *_ = make_fold_data(groups, folds, 0, fold_args)
    tok = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    rows = []
    start = time.perf_counter()
    for symbol_mode, fact_mode in (("random", "random"), ("canonical", "canonical")):
        args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
        for seed in args.seeds:
            backbone, head, val_bal = train(seed, train_t, val_t, args, tok, device)
            seen = evaluate(backbone, head, test_t, tok, args, device, symbol_mode, fact_mode, 8)
            unseen = evaluate(backbone, head, test_t, tok, args, device, symbol_mode, fact_mode, 8, name_pool=(4, 5, 6, 7))
            row = {"condition": f"{symbol_mode}_{fact_mode}", "seed": seed, "val_bal": val_bal, "seen": seen, "unseen": unseen}
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": vars(args), "rows": rows, "elapsed_seconds": time.perf_counter() - start}, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "elapsed": time.perf_counter() - start}, indent=2), flush=True)


if __name__ == "__main__":
    main()
