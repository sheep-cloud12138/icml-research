"""E50: dose-response of fact-order and symbol-name randomization."""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.open_world_poset.e1 import collate, evaluate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import from_tokens, make_tokens, sample_templates
from research.e49_online_augmentation import (
    balanced_from_pred, best_symbol_perm, cluster_bootstrap, eval_interface,
    facts_and_query,
)


def render_mixed(t, p_symbol: float, p_fact: float, rng: np.random.Generator):
    base_facts, query = facts_and_query(t)
    if rng.random() < p_symbol:
        perm = rng.permutation(t.n)
    else:
        perm = best_symbol_perm(t)
    mapped = [(int(perm[a]), int(perm[b]), neg) for a, b, neg in base_facts]
    if rng.random() < p_fact:
        order = rng.permutation(len(mapped))
        mapped = [mapped[int(i)] for i in order]
    else:
        mapped = sorted(mapped, key=lambda x: (int(x[2]), x[0], x[1]))
    mapped_query = (int(perm[query[0]]), int(perm[query[1]]))
    return from_tokens(t, make_tokens(mapped, mapped_query))


def train_model(seed, templates, p_symbol, p_fact, val, device, epochs, patience,
                model_config=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    config = {"width": 128, "layers": 6, "heads": 4, "ff_width": 512, "dropout": 0.05}
    if model_config:
        config.update(model_config)
    model = TinyTransformer(vocab_size=16, **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed + 100)
    best = None
    stale = 0
    for epoch in range(epochs):
        train = [render_mixed(t, p_symbol, p_fact, rng) for t in templates]
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), 128):
            batch = [train[int(i)] for i in order[start:start + 128]]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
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


INTERFACES = {
    "cc": ("canon", "canon"),
    "rc": ("canon", "random"),
    "cr": ("random", "canon"),
    "rr": ("random", "random"),
}


def predict_interfaces(model, templates, device, variants, seed):
    """Evaluate the four symbol/fact interfaces on identical test templates."""
    out = {}
    for i, (name, (symbols, facts)) in enumerate(INTERFACES.items()):
        pred, _ = eval_interface(
            model, templates, symbols, facts, 0, device, variants, seed + i,
        )
        out[name] = balanced_from_pred(templates, pred)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e50_dose_response"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--variants", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for t in bank:
        groups[canon_prompt(t)].append(t)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)
    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000, (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300, (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    conditions = {}
    for p_fact in (0.0, 0.25, 0.5, 0.75, 1.0):
        name = f"fact{p_fact:.2f}_symbol1.00"
        conditions[name] = (1.0, p_fact)
    for p_symbol in (0.0, 0.25, 0.5, 0.75):
        name = f"fact0.00_symbol{p_symbol:.2f}"
        conditions[name] = (p_symbol, 0.0)

    payload = {
        "scope": "clean prompt-orbit folds; training-time dose response",
        "interfaces": {k: {"symbols": v[0], "facts": v[1]} for k, v in INTERFACES.items()},
        "conditions": {},
        "rows": [],
    }
    all_rows = []
    for fold in args.folds:
        test_keys = set(fold_groups[fold])
        val_keys = set(fold_groups[(fold + 1) % 5])
        all_keys = set().union(*(set(fold_groups[f]) for f in range(5)))
        train_keys = all_keys - test_keys - val_keys
        tr_pool = sample_templates([t for k in train_keys for t in groups[k]], train_counts, np.random.default_rng(9000 + fold))
        va_pool = sample_templates([t for k in val_keys for t in groups[k]], val_counts, np.random.default_rng(9100 + fold))
        te_pool = sample_templates([t for k in test_keys for t in groups[k]], test_counts, np.random.default_rng(9200 + fold))
        for name, (p_symbol, p_fact) in conditions.items():
            val = [render_mixed(t, p_symbol, p_fact, np.random.default_rng(9400 + i)) for i, t in enumerate(va_pool)]
            rows = []
            for seed in args.seeds:
                started = time.perf_counter()
                model, val_bal = train_model(
                    seed, tr_pool, p_symbol, p_fact, val, device, args.epochs, args.patience
                )
                started_eval = time.perf_counter()
                metrics = predict_interfaces(
                    model, te_pool, device, args.variants,
                    9500 + fold * 100 + seed,
                )
                row = {
                    "fold": fold, "seed": seed, "name": name,
                    "p_symbol": p_symbol, "p_fact": p_fact,
                    "val_balanced_acc": float(val_bal),
                    "test": metrics,
                    "elapsed_eval_seconds": float(time.perf_counter() - started_eval),
                    "elapsed_seconds": float(time.perf_counter() - started),
                }
                rows.append(row)
                all_rows.append(row)
                print(json.dumps(row), flush=True)
            payload["conditions"][name] = rows

    summary = {}
    for name in conditions:
        rows = [r for r in all_rows if r["name"] == name]
        summary[name] = {}
        for interface in INTERFACES:
            metric_rows = [
                {"fold": r["fold"], "value": r["test"][interface]["balanced_acc"]}
                for r in rows
            ]
            summary[name][interface] = cluster_bootstrap(metric_rows, "value")
    payload["summary"] = summary
    payload["rows"] = all_rows
    (args.out / "e50_dose_response.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
