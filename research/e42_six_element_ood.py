"""E42: six-element structural OOD on an independently generated bank."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import (
    FALSE,
    TRUE,
    UNKNOWN,
    enumerate_posets,
    relation_label_open,
    transitive_closure,
)
from experiments.open_world_poset.seq_data import Template
from research.orbit_invariance import (
    group_templates,
    grouped_folds,
    infer_templates,
    make_fold_data,
    train_one,
)


def random_poset(n, rng):
    order = rng.permutation(n)
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    mat = np.eye(n, dtype=bool)
    probability = float(rng.uniform(0.2, 0.8))
    for a in range(n):
        for b in range(n):
            if rank[a] < rank[b] and rng.random() < probability:
                mat[a, b] = True
    return transitive_closure(mat)


def make_bank(n, per_label, seed, max_tries=1_000_000):
    rng = np.random.default_rng(seed)
    counts = {TRUE: 0, FALSE: 0, UNKNOWN: 0}
    bank = []
    for _ in range(max_tries):
        if all(v >= per_label for v in counts.values()):
            break
        p = random_poset(n, rng)
        true_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and p[i, j]]
        incomparable = [
            (i, j) for i in range(n) for j in range(n)
            if i != j and not p[i, j] and not p[j, i]
        ]
        if len(true_pairs) < 3 or len(incomparable) < 2:
            continue
        pos = {true_pairs[int(i)] for i in rng.choice(len(true_pairs), 3, replace=False)}
        neg = {incomparable[int(i)] for i in rng.choice(len(incomparable), 2, replace=False)}
        queries = [
            (i, j) for i in range(n) for j in range(n)
            if i != j and (i, j) not in pos and (j, i) not in pos
            and (i, j) not in neg and (j, i) not in neg
        ]
        if not queries:
            continue
        q = queries[int(rng.integers(len(queries)))]
        label = relation_label_open(n, pos, neg, q)
        if counts[label] >= per_label:
            continue
        counts[label] += 1
        bank.append(Template(
            n=n,
            iso_key=-1,
            iso_class=-1,
            query=q,
            facts_pos=tuple(sorted(pos)),
            facts_neg=tuple(sorted(neg)),
            open_label=label,
            closed_label=TRUE if p[q[0], q[1]] else FALSE,
            posterior_true=float("nan"),
        ))
    if min(counts.values()) < per_label:
        raise RuntimeError(f"could only generate {counts}")
    return bank, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-elements", type=int, default=6)
    ap.add_argument("--per-label", type=int, default=120)
    ap.add_argument("--bank-seed", type=int, default=20261104)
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
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--val-variants", type=int, default=1)
    ap.add_argument("--test-variants", type=int, default=8)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--train-per-label", type=int, default=900)
    ap.add_argument("--val-per-label", type=int, default=70)
    ap.add_argument("--test-per-label", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("research/results/e42_six_element_ood.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    bank4 = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = group_templates(bank4, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    bank, counts = make_bank(args.n_elements, args.per_label, args.bank_seed)
    rows = []
    for fold in args.folds:
        train_t, val_t, test4_t, *_ = make_fold_data(groups, folds, fold, args)
        for condition in ("random_random", "random_canonical", "canonical_canonical"):
            symbol_mode, fact_mode = condition.split("_")
            args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
            for seed in args.seeds:
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                native = infer_templates(
                    model,
                    bank,
                    np.random.default_rng(6100 + fold * 100 + seed),
                    symbol_mode,
                    fact_mode,
                    args.test_variants,
                    device,
                )
                canonical = infer_templates(
                    model,
                    bank,
                    np.random.default_rng(6200 + fold * 100 + seed),
                    "canonical",
                    "canonical",
                    args.test_variants,
                    device,
                )
                row = {
                    "condition": condition,
                    "fold": fold,
                    "seed": seed,
                    "val_bal": val_bal,
                    "native": native,
                    "canonical": canonical,
                }
                rows.append(row)
                print(json.dumps({
                    "condition": condition,
                    "fold": fold,
                    "seed": seed,
                    "val_bal": val_bal,
                    "native_bal": native["balanced"],
                    "canonical_bal": canonical["balanced"],
                }), flush=True)

    summary = {}
    for condition in ("random_random", "random_canonical", "canonical_canonical"):
        selected = [r for r in rows if r["condition"] == condition]
        summary[condition] = {
            "runs": len(selected),
            "native_balanced": float(np.mean([r["native"]["balanced"] for r in selected])),
            "canonical_balanced": float(np.mean([r["canonical"]["balanced"] for r in selected])),
            "canonical_true": float(np.mean([r["canonical"]["true"] for r in selected])),
            "canonical_false": float(np.mean([r["canonical"]["false"] for r in selected])),
            "canonical_unknown": float(np.mean([r["canonical"]["unknown"] for r in selected])),
            "canonical_unknown_rate": float(np.mean([r["canonical"]["unknown_rate"] for r in selected])),
        }

    keyed = {(r["fold"], r["seed"], r["condition"]): r["canonical"]["balanced"] for r in rows}
    pairs = {}
    for name, left, right in (
        ("asymmetric_minus_cc", "random_canonical", "canonical_canonical"),
        ("asymmetric_minus_rr", "random_canonical", "random_random"),
        ("cc_minus_rr", "canonical_canonical", "random_random"),
    ):
        diffs = [
            keyed[(f, s, left)] - keyed[(f, s, right)]
            for f, s in sorted({(k[0], k[1]) for k in keyed})
        ]
        pairs[name] = {
            "mean": float(np.mean(diffs)),
            "positive_runs": int(sum(d > 0 for d in diffs)),
            "runs": len(diffs),
        }

    result = {
        "config": vars(args),
        "bank_counts": counts,
        "summary": summary,
        "paired": pairs,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "bank_counts": counts,
        "summary": summary,
        "paired": pairs,
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
