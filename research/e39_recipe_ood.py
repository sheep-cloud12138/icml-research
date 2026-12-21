"""E39: evaluate the asymmetric canonicalization recipe on five-element OOD."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.five_element_ood import make_five_bank
from research.orbit_invariance import group_templates, grouped_folds, infer_templates, make_fold_data, train_one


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
    ap.add_argument('--out', type=Path, default=Path('research/results/e39_recipe_ood.json'))
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start = time.perf_counter()
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, 'facts')
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    five, counts = make_five_bank(np.random.default_rng(424242), args.per_label)
    rows = []
    for f in args.folds:
        train_t, val_t, test4_t, *_ = make_fold_data(groups, folds, f, args)
        for seed in args.seeds:
            args.symbol_mode, args.fact_mode = 'random', 'canonical'
            model, val_bal = train_one(seed, train_t, val_t, args, device)
            four = infer_templates(model, test4_t, np.random.default_rng(9100 + f * 100 + seed), 'canonical', 'canonical', args.test_variants, device)
            five_m = infer_templates(model, five, np.random.default_rng(9200 + f * 100 + seed), 'canonical', 'canonical', args.test_variants, device)
            row = {'condition': 'random_canonical_train__canonical_test', 'fold': f, 'seed': seed,
                   'val_bal': val_bal, 'four': four, 'five': five_m}
            rows.append(row)
            print(json.dumps({'fold': f, 'seed': seed, 'val_bal': val_bal, 'four_bal': four['balanced'],
                              'five_bal': five_m['balanced'], 'five_true': five_m['true'],
                              'five_false': five_m['false'], 'five_unknown': five_m['unknown'],
                              'five_unknown_rate': five_m['unknown_rate']}), flush=True)
    summary = {
        'condition': 'random_canonical_train__canonical_test',
        'runs': len(rows),
        'four_balanced': float(np.mean([r['four']['balanced'] for r in rows])),
        'five_balanced': float(np.mean([r['five']['balanced'] for r in rows])),
        'five_true': float(np.mean([r['five']['true'] for r in rows])),
        'five_false': float(np.mean([r['five']['false'] for r in rows])),
        'five_unknown': float(np.mean([r['five']['unknown'] for r in rows])),
        'five_unknown_rate': float(np.mean([r['five']['unknown_rate'] for r in rows])),
        'drop': float(np.mean([r['four']['balanced'] - r['five']['balanced'] for r in rows])),
    }
    out = {'config': vars(args), 'five_counts': counts, 'summary': summary, 'rows': rows, 'elapsed_seconds': time.perf_counter() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'summary': summary, 'elapsed_seconds': out['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
