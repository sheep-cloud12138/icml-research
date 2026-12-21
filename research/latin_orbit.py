"""Orbit-grouped 3x3 Latin-square trichotomy task."""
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

from experiments.open_world_poset.e1 import collate, evaluate
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.seq_data import Example
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.orbit_invariance import choose_templates, grouped_folds, make_fold_data, metrics


PAD, BOS, OPEN, FACT, QUERY, ARROW, NEQ, EOS = range(8)
CELL_OFFSET = 8
VAL_OFFSET = CELL_OFFSET + 9
VOCAB_SIZE = VAL_OFFSET + 3
PERMS3 = tuple(itertools.permutations(range(3)))


def _solutions():
    out = []
    for a in PERMS3:
        for b in PERMS3:
            c = tuple(next(v for v in range(3) if v not in (a[j], b[j])) for j in range(3))
            if len(set(c)) == 3:
                out.append((a, b, c))
    return tuple(out)


SOLS = _solutions()
assert len(SOLS) == 12


@lru_cache(maxsize=None)
def canonical_key(facts_pos, facts_neg, query, include_query=True):
    best = None
    best_perm = None
    for rp in PERMS3:
        for cp in PERMS3:
            for vp in PERMS3:
                facts = []
                for sign, values in ((1, facts_pos), (0, facts_neg)):
                    for cell, value in values:
                        facts.append((sign, rp[cell // 3] * 3 + cp[cell % 3], vp[value]))
                facts = tuple(sorted(facts))
                qcell, qval = query
                q = (rp[qcell // 3] * 3 + cp[qcell % 3], vp[qval])
                key = (facts, q) if include_query else (facts,)
                if best is None or key < best:
                    best = key
                    best_perm = (rp, cp, vp)
    return best, best_perm


def render(t, rng, symbol_mode: str, fact_mode: str):
    if symbol_mode == "canonical":
        _, perm = canonical_key(t.facts_pos, t.facts_neg, t.query)
        rp, cp, vp = perm
    else:
        rp, cp, vp = (tuple(rng.permutation(3)) for _ in range(3))
    def cell(c):
        return int(rp[c // 3]) * 3 + int(cp[c % 3])
    def val(v):
        return int(vp[v])
    facts = [(cell(c), val(v), 0) for c, v in t.facts_neg]
    facts += [(cell(c), val(v), 1) for c, v in t.facts_pos]
    if fact_mode == "canonical":
        facts = sorted(facts, key=lambda x: (x[2], x[0], x[1]))
    else:
        facts = [facts[int(i)] for i in rng.permutation(len(facts))]
    qcell, qval = t.query
    toks = [BOS, OPEN]
    for c, v, sign in facts:
        toks.extend((FACT, CELL_OFFSET + c, ARROW if sign else NEQ, VAL_OFFSET + v))
    toks.extend((QUERY, CELL_OFFSET + cell(qcell), ARROW, VAL_OFFSET + val(qval), EOS))
    return Example(
        tokens=tuple(toks), label=t.open_label, mode=0,
        open_label=t.open_label, closed_label=t.closed_label,
        posterior_true=t.posterior_true, iso_class=-1, template_id=id(t),
        n=3, false_kind=None,
    )


def exact_label(facts_pos, facts_neg, query):
    consistent = []
    for sol in SOLS:
        if all(sol[c // 3][c % 3] == v for c, v in facts_pos) and all(
            sol[c // 3][c % 3] != v for c, v in facts_neg
        ):
            consistent.append(sol)
    if not consistent:
        return None, 0, 0
    qc, qv = query
    yes = sum(sol[qc // 3][qc % 3] == qv for sol in consistent)
    if yes == len(consistent):
        label = TRUE
    elif yes == 0:
        label = FALSE
    else:
        label = UNKNOWN
    return label, len(consistent), yes


def make_bank(n_per_label: int, seed: int, max_samples: int = 1000000):
    rng = np.random.default_rng(seed)
    bank = []
    counts = {TRUE: 0, FALSE: 0, UNKNOWN: 0}
    for _ in range(max_samples):
        if min(counts.values()) >= n_per_label:
            break
        sol = SOLS[int(rng.integers(len(SOLS)))]
        cells = rng.permutation(9)
        pos_cells = [int(c) for c in cells[:2]]
        neg_cells = [int(c) for c in cells[2:4]]
        qcell = int(cells[4])
        qval = int(rng.integers(3))
        fpos = tuple(sorted((c, sol[c // 3][c % 3]) for c in pos_cells))
        fneg = []
        for c in neg_cells:
            choices = [v for v in range(3) if v != sol[c // 3][c % 3]]
            fneg.append((c, int(rng.choice(choices))))
        fneg = tuple(sorted(fneg))
        label, n_cons, n_yes = exact_label(fpos, fneg, (qcell, qval))
        if label is None or counts[label] >= n_per_label:
            continue
        counts[label] += 1
        bank.append((fpos, fneg, (qcell, qval), label, n_cons, n_yes))
    if min(counts.values()) < n_per_label:
        raise RuntimeError(f"could not fill Latin bank: {counts}")
    return bank, counts


class LatinTemplate:
    __slots__ = ("facts_pos", "facts_neg", "query", "open_label", "closed_label", "posterior_true", "n_cons", "n_yes")
    def __init__(self, fpos, fneg, query, label, n_cons, n_yes):
        self.facts_pos = fpos
        self.facts_neg = fneg
        self.query = query
        self.open_label = label
        self.closed_label = TRUE if n_yes else FALSE
        self.posterior_true = float(n_yes / n_cons) if n_cons else float("nan")
        self.n_cons = n_cons
        self.n_yes = n_yes
    def __hash__(self):
        return hash((self.facts_pos, self.facts_neg, self.query, self.open_label))
    def __eq__(self, other):
        return (self.facts_pos, self.facts_neg, self.query, self.open_label) == (
            other.facts_pos, other.facts_neg, other.query, other.open_label
        )


def latin_groups(bank):
    groups = defaultdict(list)
    for t in bank:
        groups[canonical_key(t.facts_pos, t.facts_neg, t.query)[0]].append(t)
    return groups


def make_examples(templates, rng, symbol_mode, fact_mode, variants):
    return [render(t, rng, symbol_mode, fact_mode) for t in templates for _ in range(variants)]


def infer_templates(model, templates, rng, symbol_mode, fact_mode, variants, device):
    examples = make_examples(templates, rng, symbol_mode, fact_mode, variants)
    result = evaluate(model, examples, device)
    probs = result["prob"].reshape(len(templates), variants, 3).mean(axis=1)
    labels = np.array([t.open_label for t in templates])
    out = metrics(probs.argmax(axis=1), labels)
    out["entropy"] = float(np.mean(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)))
    return out


def train_one(seed, train_t, val_t, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=VOCAB_SIZE, width=args.width, layers=args.layers, heads=args.heads,
        ff_width=args.ff_width, dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    data_rng = np.random.default_rng(seed + 1000)
    best = None
    stale = 0
    for epoch in range(args.epochs):
        examples = make_examples(train_t, data_rng, args.symbol_mode, args.fact_mode, args.train_variants)
        model.train()
        order = data_rng.permutation(len(examples))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = [examples[int(i)] for i in order[start:start + args.batch_size]]
            tokens, mask, labels = collate(batch, device)
            loss = F.cross_entropy(model(tokens, mask), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val = infer_templates(model, val_t, np.random.default_rng(seed + 2000), args.symbol_mode, args.fact_mode, args.val_variants, device)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-per-label", type=int, default=3000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--train-per-label", type=int, default=900)
    ap.add_argument("--val-per-label", type=int, default=70)
    ap.add_argument("--test-per-label", type=int, default=120)
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--val-variants", type=int, default=4)
    ap.add_argument("--test-variants", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--out", type=Path, default=Path("research/results/latin_orbit.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    raw, counts = make_bank(args.bank_per_label, 5150)
    bank = [LatinTemplate(*x) for x in raw]
    groups = latin_groups(bank)
    print(json.dumps({"bank": len(bank), "labels": counts, "groups": len(groups)}), flush=True)
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    rows = []
    for f in range(min(args.folds, 5)):
        train_t, val_t, test_t, ntr, nva, nte = make_fold_data(groups, folds, f, args)
        print(json.dumps({"fold": f, "train_groups": ntr, "val_groups": nva, "test_groups": nte,
                          "test": len(test_t), "labels": dict(Counter(t.open_label for t in test_t))}), flush=True)
        for symbol_mode, fact_mode in (("random", "random"), ("canonical", "canonical")):
            for seed in args.seeds:
                args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
                model, val_bal = train_one(seed, train_t, val_t, args, device)
                test = infer_templates(model, test_t, np.random.default_rng(9000 + f * 100 + seed), symbol_mode, fact_mode, args.test_variants, device)
                row = {"condition": f"{symbol_mode}_{fact_mode}", "fold": f, "seed": seed, "val_bal": val_bal, "test": test}
                rows.append(row)
                print(json.dumps(row), flush=True)
    summary = {}
    for condition in ("random_random", "canonical_canonical"):
        rs = [r for r in rows if r["condition"] == condition]
        summary[condition] = {k: float(np.mean([r["test"][k] for r in rs])) for k in ("balanced", "true", "false", "unknown", "unknown_rate")}
        summary[condition]["runs"] = len(rs)
    out = {"config": vars(args), "bank_counts": counts, "groups": len(groups), "summary": summary, "rows": rows, "elapsed_seconds": time.perf_counter() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "summary": summary, "elapsed_seconds": out["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
