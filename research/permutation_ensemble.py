"""Pilot: semantic permutation ensemble (test-time augmentation), batched."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import encode
from experiments.open_world_poset.tiny_model import TinyTransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load(path, seed):
    m = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    m.load_state_dict(torch.load(path / f'model_seed{seed}.pt', map_location=device)); m.eval(); return m

def test_groups(seed=123):
    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    _, _, test = split_prompt_bank(bank)
    rng = np.random.default_rng(seed)
    out = []
    for name, pred, n in (
        ('true', lambda t: t.open_label == TRUE, 80),
        ('false', lambda t: t.open_label == FALSE, 500),
        ('unknown_true', lambda t: t.open_label == UNKNOWN and t.closed_label == TRUE, 350),
        ('unknown_false', lambda t: t.open_label == UNKNOWN and t.closed_label == FALSE, 350),
    ):
        pool = [t for t in test if pred(t)]
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        out.extend((name, pool[int(i)]) for i in idx)
    return out

def build_rows(groups, k, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _, template in groups:
        rows.append([encode(template, 0, rng) for _ in range(k)])
    return rows

def summarize(groups, pred, is_unknown, true_label):
    out={}
    for name, label in (('single', 0), ('mean', 1), ('vote', 2)):
        p = pred[name]
        out[name] = {
            'overall': float((p == true_label).mean()),
            'unknown_acc': float((p[is_unknown] == UNKNOWN).mean()),
            'forced_acc': float((p[~is_unknown] == true_label[~is_unknown]).mean()),
            'unknown_false_rate': float((p[is_unknown] == FALSE).mean()),
            'unknown_true_rate': float((p[is_unknown] == TRUE).mean()),
        }
    return out

def main():
    groups = test_groups()
    labels = np.array([g for g, _ in groups])
    is_unknown = np.array([g.startswith('unknown') for g in labels])
    true_label = np.where(is_unknown, UNKNOWN, np.where(labels == 'true', TRUE, FALSE))
    for k in (1, 4, 8, 16, 32):
        payload = {}
        for name, path in (('standard', Path('research/results/e17_standard5_pat8')), ('balanced', Path('research/results/e17_uniform5_pat8'))):
            rows = []
            for seed in range(5):
                model = load(path, seed)
                examples = build_rows(groups, k, 1000 + seed)
                flat = [x for row in examples for x in row]
                r = evaluate(model, flat, device)
                pred = r['pred'].reshape(len(groups), k)
                prob = r['prob'].reshape(len(groups), k, 3)
                single = pred[:, 0]
                mean = prob.mean(axis=1).argmax(axis=1)
                vote = np.array([np.bincount(row, minlength=3).argmax() for row in pred])
                rows.append(summarize(groups, {'single': single, 'mean': mean, 'vote': vote}, is_unknown, true_label))
            payload[name] = {key: {m: float(np.mean([r[key][m] for r in rows])) for m in rows[0][key]} for key in rows[0]}
        print('k', k, json.dumps(payload, indent=2), flush=True)
        Path(f'research/results/permutation_ensemble_k{k}.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')

if __name__ == '__main__': main()
