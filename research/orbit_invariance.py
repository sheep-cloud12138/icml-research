"""Group-held-out experiments for symbol- and fact-order invariance.

The task is the open-world partial-order trichotomy from e8. A canonical group
is a prompt (or fact set) modulo renaming of its symbols. Groups are held out
whole, so a test structure cannot occur in training under another name.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.open_world_poset.e1 import collate, evaluate
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import (
    FALSE,
    TRUE,
    UNKNOWN,
    enumerate_posets,
    transitive_closure,
)
from experiments.open_world_poset.seq_data import (
    ARROW,
    BOS,
    EOS,
    FACT,
    NEG,
    OPEN,
    QUERY,
    SYM_OFFSET,
    Example,
)
from experiments.open_world_poset.tiny_model import TinyTransformer


@lru_cache(maxsize=None)
def canonical_key(t, include_query: bool):
    """Lexicographically smallest serialization over all symbol permutations."""
    best = None
    best_perm = None
    for perm in itertools.permutations(range(t.n)):
        facts = tuple(sorted(
            [(int(perm[a]), int(perm[b]), 0) for a, b in t.facts_pos]
            + [(int(perm[a]), int(perm[b]), 1) for a, b in t.facts_neg]
        ))
        query = (int(perm[t.query[0]]), int(perm[t.query[1]]))
        key = (facts, query) if include_query else facts
        if best is None or key < best:
            best = key
            best_perm = perm
    return best, best_perm


def render(t, rng, symbol_mode: str, fact_mode: str, name_pool=None) -> Example:
    if symbol_mode == "canonical":
        _, perm = canonical_key(t, include_query=True)
    else:
        pool = tuple(range(t.n)) if name_pool is None else tuple(name_pool)
        if len(pool) < t.n:
            raise ValueError("name_pool is too small")
        perm = np.array([pool[int(i)] for i in rng.permutation(t.n)], dtype=int)
    facts = [(int(perm[a]), int(perm[b]), 0) for a, b in t.facts_pos]
    facts += [(int(perm[a]), int(perm[b]), 1) for a, b in t.facts_neg]
    if fact_mode == "canonical":
        facts = sorted(facts, key=lambda x: (x[2], x[0], x[1]))
    else:
        order = rng.permutation(len(facts))
        facts = [facts[int(i)] for i in order]
    query = (int(perm[t.query[0]]), int(perm[t.query[1]]))
    tokens = [BOS, OPEN]
    for a, b, negative in facts:
        tokens.extend((FACT, SYM_OFFSET + a, NEG if negative else ARROW, SYM_OFFSET + b))
    tokens.extend((QUERY, SYM_OFFSET + query[0], ARROW, SYM_OFFSET + query[1], EOS))
    return Example(
        tokens=tuple(tokens),
        label=t.open_label,
        mode=0,
        open_label=t.open_label,
        closed_label=t.closed_label,
        posterior_true=t.posterior_true,
        iso_class=t.iso_class,
        template_id=id(t),
        n=t.n,
        false_kind=t.false_kind,
    )


def group_templates(bank, kind: str):
    groups = defaultdict(list)
    include_query = kind == "prompt"
    for t in bank:
        groups[canonical_key(t, include_query)[0]].append(t)
    return groups


def grouped_folds(groups, n_folds: int, seed: int):
    """Round-robin whole groups, keeping TRUE-bearing groups in every fold."""
    keys = list(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    counts = {
        key: np.array([sum(t.open_label == k for t in groups[key]) for k in (TRUE, FALSE, UNKNOWN)], dtype=float)
        for key in keys
    }
    true_keys = [k for k in keys if counts[k][TRUE] > 0]
    other_keys = [k for k in keys if counts[k][TRUE] == 0]
    folds = [[] for _ in range(n_folds)]
    for i, key in enumerate(sorted(true_keys, key=lambda k: (-len(groups[k]), str(k)))):
        folds[i % n_folds].append(key)
    for i, key in enumerate(sorted(other_keys, key=lambda k: (-len(groups[k]), str(k)))):
        folds[i % n_folds].append(key)
    if any(not any(counts[k][TRUE] > 0 for k in ks) for ks in folds):
        raise ValueError("not enough TRUE-bearing groups to fill every fold")
    return folds, counts

def choose_templates(templates, rng, per_label: int, replace: bool):
    out = []
    for label in (TRUE, FALSE, UNKNOWN):
        pool = [t for t in templates if t.open_label == label]
        if not pool:
            raise ValueError(f"empty pool for label {label}")
        n = per_label if replace else min(per_label, len(pool))
        idx = rng.choice(len(pool), size=n, replace=replace)
        out.extend(pool[int(i)] for i in idx)
    rng.shuffle(out)
    return out


def make_examples(templates, rng, symbol_mode: str, fact_mode: str, variants: int, name_pool=None):
    out = []
    for t in templates:
        for _ in range(variants):
            out.append(render(t, rng, symbol_mode, fact_mode, name_pool))
    return out


def metrics(pred, labels):
    rows = {}
    for name, label in (("true", TRUE), ("false", FALSE), ("unknown", UNKNOWN)):
        mask = labels == label
        rows[name] = float((pred[mask] == label).mean()) if mask.any() else float("nan")
    vals = [rows[k] for k in ("true", "false", "unknown") if np.isfinite(rows[k])]
    rows["balanced"] = float(np.mean(vals)) if vals else float("nan")
    rows["unknown_rate"] = float((pred == UNKNOWN).mean())
    rows["n"] = int(len(pred))
    rows["counts"] = {name: int((labels == label).sum()) for name, label in (("true", TRUE), ("false", FALSE), ("unknown", UNKNOWN))}
    return rows


@torch.no_grad()
def infer_templates(model, templates, rng, symbol_mode: str, fact_mode: str, variants: int, device, name_pool=None):
    examples = make_examples(templates, rng, symbol_mode, fact_mode, variants, name_pool)
    result = evaluate(model, examples, device)
    probs = result["prob"].reshape(len(templates), variants, 3).mean(axis=1)
    pred = probs.argmax(axis=1)
    labels = np.array([t.open_label for t in templates])
    out = metrics(pred, labels)
    out["entropy"] = float(np.mean(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)))
    return out


def train_one(seed, train_templates, val_templates, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=18,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
        position_mode=getattr(args, "position_mode", "learned"),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    data_rng = np.random.default_rng(seed + 1000)
    best = None
    stale = 0
    for epoch in range(args.epochs):
        train_examples = make_examples(
            train_templates, data_rng, args.symbol_mode, args.fact_mode, args.train_variants
        )
        model.train()
        order = data_rng.permutation(len(train_examples))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = [train_examples[int(i)] for i in order[start:start + args.batch_size]]
            tokens, mask, labels = collate(batch, device)
            loss = F.cross_entropy(model(tokens, mask), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val = infer_templates(
            model, val_templates, np.random.default_rng(seed + 2000), args.symbol_mode,
            args.fact_mode, args.val_variants, device,
        )
        score = val["balanced"]
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)), "val_bal": score}), flush=True)
        if best is None or score > best[0]:
            best = (score, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best[1])
    return model, float(best[0])


def feature_matrix(templates):
    rows = []
    for t in templates:
        _, perm = canonical_key(t, include_query=True)
        pos = np.zeros((t.n, t.n), dtype=np.float32)
        neg = np.zeros((t.n, t.n), dtype=np.float32)
        q = np.zeros((t.n, t.n), dtype=np.float32)
        for a, b in t.facts_pos:
            pos[int(perm[a]), int(perm[b])] = 1.0
        for a, b in t.facts_neg:
            neg[int(perm[a]), int(perm[b])] = 1.0
        q[int(perm[t.query[0]]), int(perm[t.query[1]])] = 1.0
        closure = transitive_closure(np.eye(t.n, dtype=bool) | pos.astype(bool)).astype(np.float32)
        rows.append(np.concatenate([pos.ravel(), neg.ravel(), q.ravel(), closure.ravel(), [len(t.facts_pos), len(t.facts_neg)]]))
    return np.stack(rows)


def gbm_baseline(train_templates, test_templates):
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=0,
    )
    model.fit(feature_matrix(train_templates), np.array([t.open_label for t in train_templates]))
    pred = model.predict(feature_matrix(test_templates))
    return metrics(pred, np.array([t.open_label for t in test_templates]))


def make_fold_data(groups, folds, f, args):
    test_keys = folds[f]
    val_keys = folds[(f + 1) % len(folds)]
    train_keys = [k for j, ks in enumerate(folds) if j not in (f, (f + 1) % len(folds)) for k in ks]
    test_t = [t for k in test_keys for t in groups[k]]
    val_t = [t for k in val_keys for t in groups[k]]
    train_all = [t for k in train_keys for t in groups[k]]
    rng = np.random.default_rng(args.data_seed + f)
    train_t = choose_templates(train_all, rng, args.train_per_label, replace=True)
    val_t = choose_templates(val_t, rng, args.val_per_label, replace=False)
    test_t = choose_templates(test_t, rng, args.test_per_label, replace=False)
    return train_t, val_t, test_t, len(train_keys), len(val_keys), len(test_keys)


def run_e30(args, device):
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, args.group_kind)
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    output = {"config": vars(args), "split": {}, "conditions": {}, "folds": []}
    conditions = [("random", "random"), ("canonical", "canonical")]
    rows = {f"{s}_{f}": [] for s, f in conditions}
    for f in range(5):
        train_t, val_t, test_t, ntr, nva, nte = make_fold_data(groups, folds, f, args)
        output["split"][str(f)] = {
            "train_templates": len(train_t), "val_templates": len(val_t), "test_templates": len(test_t),
            "train_groups": ntr, "val_groups": nva, "test_groups": nte,
            "test_labels": dict(Counter(t.open_label for t in test_t)),
        }
        print(json.dumps({"fold": f, "split": output["split"][str(f)]}), flush=True)
        for symbol_mode, fact_mode in conditions:
            for seed in args.seeds:
                args.symbol_mode = symbol_mode
                args.fact_mode = fact_mode
                start = time.perf_counter()
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                test = infer_templates(
                    model, test_t, np.random.default_rng(3000 + f * 100 + seed),
                    symbol_mode, fact_mode, args.test_variants, device,
                )
                unseen = infer_templates(
                    model, test_t, np.random.default_rng(3500 + f * 100 + seed),
                    symbol_mode, fact_mode, args.test_variants, device, name_pool=(4, 5, 6, 7),
                )
                row = {"fold": f, "seed": seed, "val_bal": val_bal, "test": test, "unseen": unseen, "elapsed": time.perf_counter() - start}
                rows[f"{symbol_mode}_{fact_mode}"].append(row)
                output["folds"].append({"condition": f"{symbol_mode}_{fact_mode}", **row})
                print(json.dumps({"condition": f"{symbol_mode}_{fact_mode}", **row}), flush=True)
        if args.run_gbm:
            g = gbm_baseline(train_t, test_t)
            output.setdefault("gbm", []).append({"fold": f, **g})
    for name, rs in rows.items():
        output["conditions"][name] = {
            "balanced_mean": float(np.nanmean([r["test"]["balanced"] for r in rs])),
            "true_mean": float(np.nanmean([r["test"]["true"] for r in rs])),
            "false_mean": float(np.nanmean([r["test"]["false"] for r in rs])),
            "unknown_mean": float(np.nanmean([r["test"]["unknown"] for r in rs])),
            "unknown_rate_mean": float(np.nanmean([r["test"]["unknown_rate"] for r in rs])),
            "unseen_balanced_mean": float(np.nanmean([r["unseen"]["balanced"] for r in rs])),
            "unseen_true_mean": float(np.nanmean([r["unseen"]["true"] for r in rs])),
            "unseen_false_mean": float(np.nanmean([r["unseen"]["false"] for r in rs])),
            "unseen_unknown_mean": float(np.nanmean([r["unseen"]["unknown"] for r in rs])),
            "unseen_unknown_rate_mean": float(np.nanmean([r["unseen"]["unknown_rate"] for r in rs])),
            "runs": len(rs),
        }
    if "gbm" in output:
        output["gbm_summary"] = {
            "balanced_mean": float(np.nanmean([r["balanced"] for r in output["gbm"]])),
            "true_mean": float(np.nanmean([r["true"] for r in output["gbm"]])),
            "false_mean": float(np.nanmean([r["false"] for r in output["gbm"]])),
            "unknown_mean": float(np.nanmean([r["unknown"] for r in output["gbm"]])),
        }
    return output


def run_e31(args, device):
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    conditions = [("random", "random"), ("canonical", "random"), ("random", "canonical"), ("canonical", "canonical")]
    output = {"config": vars(args), "conditions": {}, "folds": []}
    rows = {f"{s}_{f}": [] for s, f in conditions}
    for f in range(5):
        train_t, val_t, test_t, *_ = make_fold_data(groups, folds, f, args)
        for symbol_mode, fact_mode in conditions:
            for seed in args.seeds:
                args.symbol_mode = symbol_mode
                args.fact_mode = fact_mode
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                test = infer_templates(
                    model, test_t, np.random.default_rng(4000 + f * 100 + seed),
                    symbol_mode, fact_mode, args.test_variants, device,
                )
                row = {"condition": f"{symbol_mode}_{fact_mode}", "fold": f, "seed": seed, "val_bal": val_bal, "test": test}
                rows[f"{symbol_mode}_{fact_mode}"].append(row)
                output["folds"].append(row)
                print(json.dumps(row), flush=True)
    for name, rs in rows.items():
        output["conditions"][name] = {k: float(np.nanmean([r["test"][k] for r in rs])) for k in ("balanced", "true", "false", "unknown", "unknown_rate")}
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["e30", "e31"], default="e30")
    ap.add_argument("--group-kind", choices=["facts", "prompt"], default="facts")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--train-per-label", type=int, default=900)
    ap.add_argument("--val-per-label", type=int, default=70)
    ap.add_argument("--test-per-label", type=int, default=120)
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--val-variants", type=int, default=1)
    ap.add_argument("--test-variants", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--position-mode", choices=["learned", "none"], default="learned")
    ap.add_argument("--run-gbm", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("research/results/orbit_invariance.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    output = run_e30(args, device) if args.exp == "e30" else run_e31(args, device)
    output["elapsed_seconds"] = time.perf_counter() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "elapsed": output["elapsed_seconds"], "summary": output["conditions"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
