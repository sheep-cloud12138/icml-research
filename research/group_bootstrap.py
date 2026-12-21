"""Cluster bootstrap for the E30 canonical-minus-random gap."""
from __future__ import annotations

import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.orbit_invariance import canonical_key, group_templates, grouped_folds, make_fold_data


def balanced(pred, labels):
    vals = []
    for c in (0, 1, 2):
        mask = labels == c
        if mask.any():
            vals.append(float((pred[mask] == c).mean()))
    return float(np.mean(vals))


def main():
    d = json.load(open('research/results/e36_transfer.json'))
    cfg = SimpleNamespace(**d['config'])
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, 'facts')
    folds, _ = grouped_folds(groups, 5, cfg.split_seed)
    key_of = {t: canonical_key(t, False)[0] for t in bank}
    run_rows = defaultdict(list)
    for r in d['rows']:
        if r['name_set'] != 'seen':
            continue
        if r['train'] not in ('random_random', 'canonical_canonical'):
            continue
        if r['train'] != r['test']:
            continue
        run_rows[(r['fold'], r['seed'])].append(r)
    # Build per-fold arrays and group ids using the same deterministic fold sampler.
    fold_data = {}
    for f in range(5):
        test_t, *_ = make_fold_data(groups, folds, f, cfg)[2:]
        labels = np.array([t.open_label for t in test_t])
        gids = np.array([str(key_of[t]) for t in test_t])
        fold_data[f] = (test_t, labels, gids)
    for f, (test_t, labels, gids) in fold_data.items():
        for r in d['rows']:
            if r['fold'] == f and r['name_set'] == 'seen':
                assert np.array_equal(np.array(r['labels']), labels), (f, r['train'], r['test'], len(r['labels']))
    # Paired cluster bootstrap. Each iteration samples whole test groups within each fold,
    # then uses the same sampled groups for every seed and condition.
    rng = np.random.default_rng(12345)
    diffs = []
    accs_c = []
    accs_r = []
    for _ in range(4000):
        cs, rs = [], []
        for f in range(5):
            _, labels, gids = fold_data[f]
            unique = np.unique(gids)
            sampled = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([np.flatnonzero(gids == g) for g in sampled])
            y = labels[idx]
            if len(np.unique(y)) < 3:
                continue
            for seed in ([0, 1, 2] if False else sorted({r['seed'] for r in d['rows']})):
                cr = [r for r in d['rows'] if r['fold'] == f and r['seed'] == seed and r['name_set'] == 'seen'
                      and r['train'] == 'canonical_canonical' and r['test'] == 'canonical_canonical']
                rr = [r for r in d['rows'] if r['fold'] == f and r['seed'] == seed and r['name_set'] == 'seen'
                      and r['train'] == 'random_random' and r['test'] == 'random_random']
                if not cr or not rr:
                    continue
                pc = np.array(cr[0]['ensemble_pred'])[idx]
                pr = np.array(rr[0]['ensemble_pred'])[idx]
                cs.append(balanced(pc, y))
                rs.append(balanced(pr, y))
        if cs:
            accs_c.append(np.mean(cs))
            accs_r.append(np.mean(rs))
            diffs.append(np.mean(cs) - np.mean(rs))
    out = {
        'n_bootstrap': len(diffs),
        'canonical_mean': float(np.mean(accs_c)),
        'random_mean': float(np.mean(accs_r)),
        'diff_mean': float(np.mean(diffs)),
        'diff_ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        'canonical_ci95': [float(np.percentile(accs_c, 2.5)), float(np.percentile(accs_c, 97.5))],
        'random_ci95': [float(np.percentile(accs_r, 2.5)), float(np.percentile(accs_r, 97.5))],
    }
    open('research/results/group_bootstrap.json', 'w').write(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
