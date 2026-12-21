"""Pilot: selective abstention from the model's own FALSE-vs-UNKNOWN margin."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.paired_eval import paired_test_examples, summarize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load(path, seed):
    m = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    m.load_state_dict(torch.load(path / f'model_seed{seed}.pt', map_location=device)); m.eval(); return m

def score(result, mode='false_minus_unknown'):
    p = result['prob']
    if mode == 'false_minus_unknown': return p[:, FALSE] - p[:, UNKNOWN]
    if mode == 'max_commit_minus_unknown': return np.maximum(p[:, TRUE], p[:, FALSE]) - p[:, UNKNOWN]
    if mode == 'entropy': return -(p * np.log(np.clip(p, 1e-9, 1))).sum(axis=1)
    raise ValueError(mode)

def apply(result, s, threshold):
    pred = result['pred'].copy(); pred[s > threshold] = UNKNOWN
    vals = {}
    for name, lab in (('true', TRUE), ('false', FALSE), ('unknown', UNKNOWN)):
        sel = (result['mode'] == 0) & (result['label'] == lab)
        vals[name] = float((pred[sel] == lab).mean())
    vals['balanced'] = float(np.mean(list(vals.values())))
    wrong = (result['mode'] == 0) & (result['label'] == UNKNOWN) & (pred != UNKNOWN)
    vals['unknown_error_false_share'] = float((pred[wrong] == FALSE).mean()) if wrong.any() else float('nan')
    return vals

train, val, test = build_examples('prompt')
paired = paired_test_examples()
out = {}
for name, path in [('standard', Path('research/results/e17_standard5_pat8')), ('balanced', Path('research/results/e17_uniform5_pat8'))]:
    rows = []
    for seed in range(5):
        m = load(path, seed)
        va = evaluate(m, val, device); te = evaluate(m, test, device); pe = evaluate(m, paired, device)
        best = None
        for mode in ('false_minus_unknown','max_commit_minus_unknown','entropy'):
            sv = score(va, mode); st = score(te, mode); sp = score(pe, mode)
            for th in np.quantile(sv, np.linspace(0.01,0.99,99)):
                rv = apply(va, sv, th)
                key = (rv['balanced'], -abs(rv['unknown_error_false_share']))
                if best is None or key > best[0]: best = (key, mode, float(th), rv, apply(te, st, th), apply(pe, sp, th))
        rows.append({'seed': seed, 'mode': best[1], 'threshold': best[2], 'val': best[3], 'test': best[4], 'paired': best[5], 'baseline_test': apply(te, np.full(len(te['label']), -999), 0), 'baseline_paired': apply(pe, np.full(len(pe['label']), -999), 0)})
        print(name, seed, json.dumps(rows[-1], indent=2))
    for key in ('balanced','unknown','unknown_error_false_share'):
        out[f'{name}_{key}_base'] = float(np.nanmean([r['baseline_test'][key] for r in rows]))
        out[f'{name}_{key}_repair'] = float(np.nanmean([r['test'][key] for r in rows]))
        out[f'{name}_{key}_paired_base'] = float(np.nanmean([r['baseline_paired'][key] for r in rows]))
        out[f'{name}_{key}_paired_repair'] = float(np.nanmean([r['paired'][key] for r in rows]))
    out[name] = rows
Path('research/results/margin_abstention.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if not isinstance(v,list)}, indent=2))
