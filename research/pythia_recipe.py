"""Pythia-70M test of the asymmetric canonicalization recipe."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.orbit_invariance import group_templates, grouped_folds, make_fold_data
from research.pythia_orbit import evaluate, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--patience', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--train-per-label', type=int, default=700)
    ap.add_argument('--val-per-label', type=int, default=50)
    ap.add_argument('--test-per-label', type=int, default=80)
    ap.add_argument('--split-seed', type=int, default=20261102)
    ap.add_argument('--data-seed', type=int, default=20261103)
    ap.add_argument('--eval-seed', type=int, default=778)
    ap.add_argument('--out', type=Path, default=Path('research/results/pythia_recipe.json'))
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, 'facts')
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    fold_args = SimpleNamespace(data_seed=args.data_seed, train_per_label=args.train_per_label,
                                val_per_label=args.val_per_label, test_per_label=args.test_per_label)
    train_t, val_t, test_t, *_ = make_fold_data(groups, folds, 0, fold_args)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/pythia-70m', local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    rows = []
    start = time.perf_counter()
    for seed in args.seeds:
        args.symbol_mode, args.fact_mode = 'random', 'canonical'
        backbone, head, val_bal = train(seed, train_t, val_t, args, tok, device)
        seen = evaluate(backbone, head, test_t, tok, args, device, 'canonical', 'canonical', 8)
        unseen = evaluate(backbone, head, test_t, tok, args, device, 'canonical', 'canonical', 8, name_pool=(4, 5, 6, 7))
        row = {'condition': 'random_canonical_train__canonical_test', 'seed': seed, 'val_bal': val_bal,
               'seen': seen, 'unseen': unseen}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = {'config': vars(args), 'rows': rows, 'elapsed_seconds': time.perf_counter() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'elapsed_seconds': out['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
