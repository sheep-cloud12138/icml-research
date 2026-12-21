"""Pilot: replace the classifier with a linear readout on frozen pooled states."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset.e1 import evaluate, summarize_eval
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer

ROOT = Path('.')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load(path, seed):
    m = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    m.load_state_dict(torch.load(path / f'model_seed{seed}.pt', map_location=device))
    m.eval(); return m

def metrics(result, pred):
    mask = result['mode'] == 0
    out = {}
    for name, value in (('true', TRUE), ('false', FALSE), ('unknown', UNKNOWN)):
        sel = mask & (result['label'] == value)
        out[name] = float((pred[sel] == value).mean())
    out['balanced'] = float(np.mean(list(out.values())))
    out['overall'] = float((pred[mask] == result['label'][mask]).mean())
    wrong = mask & (result['label'] == UNKNOWN) & (pred != UNKNOWN)
    out['unknown_error_false_share'] = float((pred[wrong] == FALSE).mean()) if wrong.any() else float('nan')
    return out

train, val, test = build_examples('prompt')
payload = {}
for name, path in [('standard', Path('research/results/e17_standard5_pat8')), ('balanced', Path('research/results/e17_uniform5_pat8'))]:
    rows = []
    for seed in range(5):
        model = load(path, seed)
        tr = evaluate(model, train, device, collect_hidden=True)
        va = evaluate(model, val, device, collect_hidden=True)
        te = evaluate(model, test, device, collect_hidden=True)
        best = None
        for C in (0.001, 0.01, 0.1, 1.0):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))
            clf.fit(tr['pooled_hidden'][tr['mode'] == 0], tr['label'][tr['mode'] == 0])
            pv = clf.predict(va['pooled_hidden'][va['mode'] == 0])
            yv = va['label'][va['mode'] == 0]
            score = np.mean([(pv[yv == c] == c).mean() for c in (TRUE, FALSE, UNKNOWN)])
            if best is None or score > best[0]:
                best = (score, C, clf)
        _, C, clf = best
        pt = clf.predict(te['pooled_hidden'][te['mode'] == 0])
        # reconstruct full prediction array for metrics
        pred = np.full(len(te['label']), -1)
        pred[te['mode'] == 0] = pt
        row = {'seed': seed, 'C': C, 'linear': metrics(te, pred), 'original': summarize_eval(te)}
        rows.append(row)
        print(name, json.dumps(row, indent=2))
    payload[name] = rows
Path('research/results/linear_readout.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
