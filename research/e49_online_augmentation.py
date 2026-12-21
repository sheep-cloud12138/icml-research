"""E49: online nuisance augmentation versus canonical representations.

The earlier RR condition draws one random symbol permutation and fact order per
training template.  This experiment distinguishes that fixed draw from genuine
online augmentation, where a fresh nuisance is sampled every epoch.  It also
adds the missing factorial cells and a canonical-feature upper bound on the
same clean, prompt-orbit-held-out folds.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.open_world_poset.e1 import collate, evaluate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import Template
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import from_tokens, make_tokens, open_metrics, sample_templates


def facts_and_query(t: Template):
    facts = [(a, b, False) for a, b in t.facts_pos] + [(a, b, True) for a, b in t.facts_neg]
    return facts, t.query


def best_symbol_perm(t: Template):
    facts, query = facts_and_query(t)
    best = None
    best_perm = None
    for perm in itertools.permutations(range(t.n)):
        mapped = sorted(
            ((int(perm[a]), int(perm[b]), neg) for a, b, neg in facts),
            key=lambda x: (int(x[2]), x[0], x[1]),
        )
        mapped_query = (int(perm[query[0]]), int(perm[query[1]]))
        key = (tuple(mapped), mapped_query)
        if best is None or key < best:
            best = key
            best_perm = perm
    return best_perm


def render_fresh(t: Template, symbols: str, facts: str, rng: np.random.Generator, offset: int = 0):
    base_facts, query = facts_and_query(t)
    if symbols == "canon":
        perm = best_symbol_perm(t)
    elif symbols == "random":
        perm = rng.permutation(t.n)
    else:
        raise ValueError(symbols)
    mapped = [(int(perm[a]) + offset, int(perm[b]) + offset, neg) for a, b, neg in base_facts]
    if facts == "canon":
        mapped = sorted(mapped, key=lambda x: (int(x[2]), x[0], x[1]))
    elif facts == "random":
        order = rng.permutation(len(mapped))
        mapped = [mapped[int(i)] for i in order]
    else:
        raise ValueError(facts)
    mapped_query = (int(perm[query[0]]) + offset, int(perm[query[1]]) + offset)
    return from_tokens(t, make_tokens(mapped, mapped_query))


def train_epochs(seed, templates, symbols, facts, fixed_examples, val, device, epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=17, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed + 100)
    best = None
    stale = 0
    for epoch in range(epochs):
        if fixed_examples is None:
            train = [render_fresh(t, symbols, facts, rng) for t in templates]
        else:
            train = fixed_examples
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


def average_probs(model, variants, device):
    totals = None
    with torch.no_grad():
        for examples in variants:
            tokens, mask, _ = collate(examples, device)
            probs = torch.softmax(model(tokens, mask), dim=-1)
            totals = probs if totals is None else totals + probs
        totals = totals / len(variants)
    return totals.argmax(dim=-1).cpu().numpy()


def eval_interface(model, templates, symbols, facts, offset, device, variants, seed):
    rng = np.random.default_rng(seed)
    if symbols == "canon" and facts == "canon":
        examples = [render_fresh(t, symbols, facts, rng, offset) for t in templates]
        pred = average_probs(model, [examples], device)
        return pred, examples
    variants_list = []
    for _ in range(variants):
        variants_list.append([render_fresh(t, symbols, facts, rng, offset) for t in templates])
    pred = average_probs(model, variants_list, device)
    return pred, variants_list[0]


def balanced_from_pred(templates, pred):
    labels = np.array([t.open_label for t in templates])
    recalls = [float((pred[labels == label] == label).mean()) for label in (TRUE, FALSE, UNKNOWN)]
    return {
        "balanced_acc": float(np.mean(recalls)),
        "true_acc": recalls[0],
        "false_acc": recalls[1],
        "unknown_acc": recalls[2],
    }


def cluster_bootstrap(rows, key):
    by_fold = defaultdict(list)
    for row in rows:
        by_fold[row["fold"]].append(row[key])
    folds = [np.mean(v) for v in by_fold.values()]
    values = []
    rng = np.random.default_rng(0)
    for _ in range(5000):
        sample = rng.choice(len(folds), size=len(folds), replace=True)
        values.append(float(np.mean([folds[int(i)] for i in sample])))
    return {
        "mean": float(np.mean(folds)),
        "lo": float(np.quantile(values, 0.025)),
        "hi": float(np.quantile(values, 0.975)),
        "folds": [float(v) for v in folds],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e49_online_augmentation"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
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
    for key, items in groups.items():
        fold_groups[bucket(key)].append(key)

    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000, (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300, (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    conditions = {
        "RR_fixed": ("random", "random"),
        "RR_online": ("random", "random"),
        "CR_online": ("random", "canon"),
        "RC_online": ("canon", "random"),
        "CC_fixed": ("canon", "canon"),
    }

    payload = {"scope": "clean prompt-orbit folds; online augmentation audit", "folds": {}, "gbm": {}}
    all_rows = []
    for fold in args.folds:
        test_keys = set(fold_groups[fold])
        val_keys = set(fold_groups[(fold + 1) % 5])
        all_keys = set().union(*(set(fold_groups[f]) for f in range(5)))
        train_keys = all_keys - test_keys - val_keys
        tr_pool = sample_templates([t for k in train_keys for t in groups[k]], train_counts, np.random.default_rng(9000 + fold))
        va_pool = sample_templates([t for k in val_keys for t in groups[k]], val_counts, np.random.default_rng(9100 + fold))
        te_pool = sample_templates([t for k in test_keys for t in groups[k]], test_counts, np.random.default_rng(9200 + fold))
        key = canon_prompt
        overlap = {
            "train_test": len({key(t) for t in tr_pool} & {key(t) for t in te_pool}),
            "train_val": len({key(t) for t in tr_pool} & {key(t) for t in va_pool}),
            "val_test": len({key(t) for t in va_pool} & {key(t) for t in te_pool}),
        }
        x_train = np.stack([
            canonical_features(render_fresh(t, "canon", "canon", np.random.default_rng(0)))
            for t in tr_pool
        ])
        y_train = np.array([t.open_label for t in tr_pool])
        x_test = np.stack([
            canonical_features(render_fresh(t, "canon", "canon", np.random.default_rng(0)))
            for t in te_pool
        ])
        y_test = np.array([t.open_label for t in te_pool])
        gbm = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=0,
        ).fit(x_train, y_train)
        gbm_pred = gbm.predict(x_test)
        payload["gbm"][str(fold)] = balanced_from_pred(te_pool, gbm_pred)
        payload["folds"][str(fold)] = {
            "sizes": {"train": len(tr_pool), "val": len(va_pool), "test": len(te_pool)},
            "overlap": overlap,
            "conditions": {},
        }

        for name, (symbols, facts) in conditions.items():
            fixed = None if name.endswith("_online") else [
                render_fresh(t, symbols, facts, np.random.default_rng(9300 + i))
                for i, t in enumerate(tr_pool)
            ]
            val = [
                render_fresh(t, symbols, facts, np.random.default_rng(9400 + i))
                for i, t in enumerate(va_pool)
            ]
            rows = []
            for seed in args.seeds:
                started = time.perf_counter()
                model, val_bal = train_epochs(
                    seed, tr_pool, symbols, facts, fixed, val, device,
                    args.epochs, args.patience,
                )
                native_symbols = "canon" if (symbols, facts) == ("canon", "canon") else symbols
                native_facts = "canon" if (symbols, facts) == ("canon", "canon") else facts
                native_pred, _ = eval_interface(
                    model, te_pool, native_symbols, native_facts, 0, device,
                    args.variants, 9500 + fold * 100 + seed,
                )
                raw_seen, _ = eval_interface(
                    model, te_pool, "random", "random", 0, device,
                    args.variants, 9600 + fold * 100 + seed,
                )
                raw_unseen, _ = eval_interface(
                    model, te_pool, "random", "random", 4, device,
                    args.variants, 9700 + fold * 100 + seed,
                )
                canonical, _ = eval_interface(
                    model, te_pool, "canon", "canon", 0, device,
                    args.variants, 9800 + fold * 100 + seed,
                )
                row = {
                    "fold": fold,
                    "seed": seed,
                    "val_balanced_acc": float(val_bal),
                    "native": balanced_from_pred(te_pool, native_pred),
                    "raw_seen": balanced_from_pred(te_pool, raw_seen),
                    "raw_unseen": balanced_from_pred(te_pool, raw_unseen),
                    "canonical": balanced_from_pred(te_pool, canonical),
                    "elapsed_seconds": float(time.perf_counter() - started),
                }
                rows.append(row)
                all_rows.append({"condition": name, **row})
                print(json.dumps(row), flush=True)
            payload["folds"][str(fold)]["conditions"][name] = rows
            torch.save(
                model.state_dict(),
                args.out / f"{name}_fold{fold}_seed{args.seeds[-1]}.pt",
            )

    summary = {}
    for name in conditions:
        rows = [r for r in all_rows if r["condition"] == name]
        summary[name] = {}
        for key in ("native", "raw_seen", "raw_unseen", "canonical"):
            metric_rows = [{"fold": r["fold"], "value": r[key]["balanced_acc"]} for r in rows]
            summary[name][key] = cluster_bootstrap(metric_rows, "value")
    payload["summary"] = summary
    payload["rows"] = all_rows
    (args.out / "e49_online_augmentation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
