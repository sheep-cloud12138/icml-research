"""Five-element structural OOD for four-element orbit canonicalization."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import (
    FALSE, TRUE, UNKNOWN, enumerate_posets, relation_label_open,
)
from experiments.open_world_poset.seq_data import Template, _random_poset_five
from research.orbit_invariance import (
    group_templates, grouped_folds, infer_templates, make_fold_data, train_one,
)


def make_five_bank(rng, per_label=120, max_tries=500000):
    bank = []
    counts = {TRUE: 0, FALSE: 0, UNKNOWN: 0}
    for _ in range(max_tries):
        if all(v >= per_label for v in counts.values()):
            break
        p = _random_poset_five(rng)
        true_pairs = [(i, j) for i in range(5) for j in range(5) if i != j and p[i, j]]
        incomparable = [
            (i, j) for i in range(5) for j in range(5)
            if i != j and not p[i, j] and not p[j, i]
        ]
        if len(true_pairs) < 3 or len(incomparable) < 2:
            continue
        pos = {true_pairs[int(i)] for i in rng.choice(len(true_pairs), size=3, replace=False)}
        neg = {incomparable[int(i)] for i in rng.choice(len(incomparable), size=2, replace=False)}
        queries = [
            (i, j) for i in range(5) for j in range(5)
            if i != j and (i, j) not in pos and (j, i) not in pos
            and (i, j) not in neg and (j, i) not in neg
        ]
        if not queries:
            continue
        q = queries[int(rng.integers(len(queries)))]
        label = relation_label_open(5, pos, neg, q)
        if counts[label] >= per_label:
            continue
        counts[label] += 1
        bank.append(Template(
            n=5, iso_key=-1, iso_class=-1, query=q,
            facts_pos=tuple(sorted(pos)), facts_neg=tuple(sorted(neg)),
            open_label=label, closed_label=TRUE if p[q[0], q[1]] else FALSE,
            posterior_true=float('nan'),
        ))
    if min(counts.values()) < per_label:
        raise RuntimeError(f'could only generate {counts}')
    return bank, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--folds', type=int, nargs='+', default=[0])
    ap.add_argument('--per-label', type=int, default=120)
    ap.add_argument('--epochs', type=int, default=16)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--width', type=int, default=128)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--ff-width', type=int, default=512)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--train-variants', type=int, default=1)
    ap.add_argument('--val-variants', type=int, default=1)
    ap.add_argument('--test-variants', type=int, default=8)
    ap.add_argument('--split-seed', type=int, default=20261102)
    ap.add_argument('--data-seed', type=int, default=20261103)
    ap.add_argument('--train-per-label', type=int, default=900)
    ap.add_argument('--val-per-label', type=int, default=70)
    ap.add_argument('--test-per-label', type=int, default=120)
    ap.add_argument('--out', type=Path, default=Path('research/results/e33_five_element.json'))
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start = time.perf_counter()
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, 'facts')
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    five, five_counts = make_five_bank(np.random.default_rng(424242), args.per_label)
    rows = []
    for f in args.folds:
        train_t, val_t, test4_t, *_ = make_fold_data(groups, folds, f, args)
        for symbol_mode, fact_mode in (('random', 'random'), ('canonical', 'canonical')):
            for seed in args.seeds:
                args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                test4 = infer_templates(
                    model, test4_t, np.random.default_rng(7000 + f * 100 + seed),
                    symbol_mode, fact_mode, args.test_variants, device,
                )
                test5 = infer_templates(
                    model, five, np.random.default_rng(8000 + f * 100 + seed),
                    symbol_mode, fact_mode, args.test_variants, device,
                )
                row = {
                    'condition': f'{symbol_mode}_{fact_mode}', 'fold': f, 'seed': seed,
                    'val_bal': val_bal, 'four': test4, 'five': test5,
                }
                rows.append(row)
                print(json.dumps({k: row[k] for k in ('condition', 'fold', 'seed', 'val_bal')} | {
                    'four_bal': test4['balanced'], 'five_bal': test5['balanced'],
                    'five_true': test5['true'], 'five_false': test5['false'], 'five_unknown': test5['unknown'],
                    'five_unknown_rate': test5['unknown_rate'],
                }), flush=True)
    summary = {}
    for condition in ('random_random', 'canonical_canonical'):
        rs = [r for r in rows if r['condition'] == condition]
        summary[condition] = {
            'runs': len(rs),
            'four_balanced': float(np.mean([r['four']['balanced'] for r in rs])),
            'five_balanced': float(np.mean([r['five']['balanced'] for r in rs])),
            'five_true': float(np.mean([r['five']['true'] for r in rs])),
            'five_false': float(np.mean([r['five']['false'] for r in rs])),
            'five_unknown': float(np.mean([r['five']['unknown'] for r in rs])),
            'five_unknown_rate': float(np.mean([r['five']['unknown_rate'] for r in rs])),
            'drop': float(np.mean([r['four']['balanced'] - r['five']['balanced'] for r in rs])),
        }
    out = {'config': vars(args), 'five_counts': five_counts, 'summary': summary, 'rows': rows,
           'elapsed_seconds': time.perf_counter() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'summary': summary, 'elapsed_seconds': out['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
