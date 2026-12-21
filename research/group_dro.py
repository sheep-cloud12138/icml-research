"""Pilot: group DRO over open label and hidden-truth strata."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.open_world_poset.e1 import collate, evaluate, summarize_eval
from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.paired_eval import paired_test_examples, summarize


def group_of(example):
    if example.open_label == UNKNOWN:
        return 3 + int(example.closed_label == TRUE)
    return int(example.open_label)


def train_one(seed, args, train, val, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    groups = np.array([group_of(e) for e in train])
    q = np.ones(5, dtype=np.float64) / 5
    best = None
    stale = 0
    history = []
    rng = np.random.default_rng(seed + 100)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train))
        sums = np.zeros(5); counts = np.zeros(5)
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start+args.batch_size]
            batch = [train[int(i)] for i in idx]
            gb = groups[idx]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            losses = F.cross_entropy(logits, labels, reduction='none')
            # group mean loss, with q as DRO weights
            group_losses = []
            for g in range(5):
                sel = gb == g
                if sel.any():
                    group_losses.append(losses[torch.tensor(sel, device=device)].mean())
                else:
                    group_losses.append(torch.zeros((), device=device))
            group_losses = torch.stack(group_losses)
            loss = (torch.tensor(q, device=device, dtype=torch.float32) * group_losses).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for g in range(5):
                sel = gb == g
                if sel.any():
                    sums[g] += float(group_losses[g].detach()) * int(sel.sum())
                    counts[g] += int(sel.sum())
        sched.step()
        if args.eta > 0:
            means = np.divide(sums, np.maximum(counts, 1))
            q = q * np.exp(args.eta * (means - means.max()))
            q = q / q.sum()
        val_result = evaluate(model, val, device)
        val_bal, _ = balanced_accuracy(val_result)
        history.append({'epoch': epoch, 'val_balanced_acc': val_bal, 'q': q.tolist(), 'group_loss': (sums/np.maximum(counts,1)).tolist()})
        print(json.dumps(history[-1]), flush=True)
        if best is None or val_bal > best[0]:
            best = (val_bal, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best[1])
    return model, {'best_val_balanced_acc': best[0], 'history': history}


def balanced_accuracy(result):
    vals = []
    for label in (TRUE, FALSE, UNKNOWN):
        sel = (result['mode'] == 0) & (result['label'] == label)
        vals.append(float((result['pred'][sel] == label).mean()) if sel.any() else float('nan'))
    return float(np.nanmean(vals)), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('research/results/group_dro'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--eta', type=float, default=0.5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train, val, test = build_examples('prompt')
    paired = paired_test_examples()
    rows = []
    for seed in args.seeds:
        started = time.perf_counter()
        model, info = train_one(seed, args, train, val, device)
        te = evaluate(model, test, device)
        pe = evaluate(model, paired, device)
        row = {
            'seed': seed,
            'train': info,
            'test': summarize_eval(te),
            'paired': summarize(pe['pred'], pe['open_label'], pe['closed_label']),
            'elapsed_seconds': time.perf_counter() - started,
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
        torch.save(model.state_dict(), args.out / f'model_seed{seed}.pt')
        (args.out / 'partial.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    agg = {}
    for name, vals in {
        'test_unknown_acc': [r['test']['open_unknown_acc'] for r in rows],
        'test_true_acc': [r['test']['open_true_acc'] for r in rows],
        'test_false_acc': [r['test']['open_false_acc'] for r in rows],
        'paired_unknown_acc': [r['paired']['unknown_acc'] for r in rows],
        'paired_false_share': [r['paired']['false_share_committed'] for r in rows],
        'paired_commit_rate': [r['paired']['commit_rate'] for r in rows],
        'paired_delta': [r['paired']['delta'] for r in rows],
    }.items():
        arr = np.array(vals, dtype=float)
        agg[name] = {'mean': float(np.nanmean(arr)), 'std': float(np.nanstd(arr, ddof=1)), 'values': arr.tolist()}
    (args.out / 'stats.json').write_text(json.dumps({'args': vars(args), 'aggregate': agg, 'seeds': rows}, indent=2), encoding='utf-8')
    print(json.dumps(agg, indent=2))


if __name__ == '__main__':
    main()
