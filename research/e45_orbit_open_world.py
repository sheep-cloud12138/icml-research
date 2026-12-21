"""E45: open-world relational ICL on canonical-orbit-held-out splits.

This is the clean-split replacement for the earlier E17 analysis.  Whole
canonical prompt orbits (facts and query modulo symbol permutation and fact
reordering) are held out, so a test prompt cannot be a relabeling of a training
prompt.

Conditions
----------
standard       random symbols + random fact order, random interface
fact_canon     random symbols + canonical fact order in training; full
               canonicalization (symbols + facts) at inference
full_canon     canonical symbols + canonical facts in training and inference

The experiment reports open-world accuracy, hidden-truth predictability,
within-class decomposition, and paired false commitment.  It is post-hoc after
the E17 analysis exposed orbit leakage; it is not a pre-registered confirmation.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.open_world_poset import e8_analysis
from experiments.open_world_poset.e1 import collate, evaluate, summarize_eval
from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import (
    ARROW, BOS, EOS, FACT, NEG, OPEN, QUERY, SYM_OFFSET, Example, Template, encode,
)
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import canon_prompt, split_groups
from research.paired_eval import summarize


def parse_template(t: Template):
    facts = [(a, b, False) for a, b in t.facts_pos] + [(a, b, True) for a, b in t.facts_neg]
    return sorted(facts, key=lambda x: (int(x[2]), x[0], x[1])), t.query


def make_tokens(facts, query):
    toks = [BOS, OPEN]
    for a, b, neg in facts:
        toks.extend((FACT, SYM_OFFSET + a, NEG if neg else ARROW, SYM_OFFSET + b))
    toks.extend((QUERY, SYM_OFFSET + query[0], ARROW, SYM_OFFSET + query[1], EOS))
    return tuple(toks)


def from_tokens(t: Template, tokens):
    return Example(
        tokens=tuple(tokens), label=t.open_label, mode=0,
        open_label=t.open_label, closed_label=t.closed_label,
        posterior_true=t.posterior_true, iso_class=t.iso_class,
        template_id=id(t), n=t.n, false_kind=t.false_kind,
    )


def render_template(t: Template, representation: str, rng: np.random.Generator):
    if representation == "random":
        return encode(t, 0, rng)
    facts, query = parse_template(t)
    if representation == "facts":
        return from_tokens(t, make_tokens(facts, query))
    if representation == "full":
        candidates = []
        for perm in itertools.permutations(range(t.n)):
            relabeled = [(int(perm[a]), int(perm[b]), neg) for a, b, neg in facts]
            relabeled = sorted(relabeled, key=lambda x: (int(x[2]), x[0], x[1]))
            q = (int(perm[query[0]]), int(perm[query[1]]))
            candidates.append(make_tokens(relabeled, q))
        return from_tokens(t, min(candidates))
    raise ValueError(representation)


def sample_templates(pool, counts, rng):
    """Deterministic sampling with replacement if a pool is smaller than needed."""
    out = []
    for key, count in counts.items():
        if key == (UNKNOWN, None):
            selected = [t for t in pool if t.open_label == UNKNOWN]
        elif key == (UNKNOWN, TRUE):
            selected = [t for t in pool if t.open_label == UNKNOWN and t.closed_label == TRUE]
        elif key == (UNKNOWN, FALSE):
            selected = [t for t in pool if t.open_label == UNKNOWN and t.closed_label == FALSE]
        else:
            label = key[0]
            selected = [t for t in pool if t.open_label == label]
        if not selected:
            raise ValueError(f"empty pool {key}")
        idx = rng.choice(len(selected), size=count, replace=len(selected) < count)
        out.extend(selected[int(i)] for i in idx)
    return out


def train_model(seed, train, val, device, epochs=15, patience=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(seed + 100)
    best = None
    stale = 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(order), 128):
            batch = [train[int(i)] for i in order[start:start + 128]]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        result = evaluate(model, val, device)
        recalls = []
        for label in (TRUE, FALSE, UNKNOWN):
            selected = (result["mode"] == 0) & (result["label"] == label)
            recalls.append(float((result["pred"][selected] == label).mean()))
        balanced = float(np.mean(recalls))
        if best is None or balanced > best[0]:
            best = (balanced, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best[1])
    return model, best[0]


def open_metrics(result):
    out = summarize_eval(result)
    out["balanced_acc"] = float(np.mean([
        (result["pred"][result["label"] == value] == value).mean()
        for value in (TRUE, FALSE, UNKNOWN)
    ]))
    return out


def hidden_pairs(result):
    mask = result["open_label"] == UNKNOWN
    y = (result["closed_label"][mask] == TRUE).astype(int)
    return mask, y


def fit_probe(train_result, val_result, test_result, test_examples):
    mask_tr, y_tr = hidden_pairs(train_result)
    mask_va, y_va = hidden_pairs(val_result)
    mask_te, y_te = hidden_pairs(test_result)
    x_tr = train_result["pooled_hidden"][mask_tr]
    x_va = val_result["pooled_hidden"][mask_va]
    x_te = test_result["pooled_hidden"][mask_te]
    trials = []
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, max_iter=3000, class_weight="balanced"),
        ).fit(x_tr, y_tr)
        auc = roc_auc_score(y_va, clf.predict_proba(x_va)[:, 1])
        trials.append((float(auc), c_value, clf))
    _, best_c, best_clf = max(trials, key=lambda x: x[0])
    score = best_clf.predict_proba(x_te)[:, 1]
    return {
        "C": best_c,
        "val_auc": max(x[0] for x in trials),
        "test_auc": float(roc_auc_score(y_te, score)),
        "score": score,
        "labels": y_te,
        "keys": [canonical_features(x).tobytes() for x, m in zip(test_examples, mask_te) if m],
    }


def prompt_only(train_templates, test_templates):
    def xy(templates):
        x = np.stack([canonical_features(render_template(t, "full", np.random.default_rng(0))) for t in templates])
        y = np.array([int(t.closed_label) == int(TRUE) for t in templates], dtype=int)
        return x, y
    train_u = [t for t in train_templates if t.open_label == UNKNOWN]
    test_u = [t for t in test_templates if t.open_label == UNKNOWN]
    x_tr, y_tr = xy(train_u)
    x_te, y_te = xy(test_u)
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=0,
    ).fit(x_tr, y_tr)
    return {
        "test_auc": float(roc_auc_score(y_te, model.predict_proba(x_te)[:, 1])),
        "n_train": len(y_tr), "n_test": len(y_te),
        "score": model.predict_proba(x_te)[:, 1].tolist(),
        "labels": y_te.tolist(),
    }


def macro_within(score, labels, keys):
    by = defaultdict(list)
    for s, y, k in zip(score, labels, keys):
        by[k].append((float(s), int(y)))
    aucs = []
    for rows in by.values():
        ys = {y for _, y in rows}
        if len(ys) < 2:
            continue
        pos = [s for s, y in rows if y == 1]
        neg = [s for s, y in rows if y == 0]
        vals = []
        for p in pos:
            for n in neg:
                vals.append(1.0 if p > n else 0.5 if p == n else 0.0)
        aucs.append(float(np.mean(vals)))
    return float(np.mean(aucs)) if aucs else float("nan"), len(aucs)


def paired_metrics(result):
    return summarize(result["pred"], result["label"], result["closed_label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e45_orbit_open_world"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    tr_t, va_t, te_t, groups = split_groups(bank, "prompt")
    key = canon_prompt
    overlap = {
        "train_test": len({key(t) for t in tr_t} & {key(t) for t in te_t}),
        "train_val": len({key(t) for t in tr_t} & {key(t) for t in va_t}),
        "val_test": len({key(t) for t in va_t} & {key(t) for t in te_t}),
        "n_groups": len(groups),
    }
    print("overlap", overlap, flush=True)

    # Balanced training pools.  The open-world class prior is highly imbalanced
    # in the orbit split, so we sample each answer class equally.
    train_counts = {(TRUE, None): 2000, (FALSE, None): 2000, (UNKNOWN, TRUE): 1000, (UNKNOWN, FALSE): 1000}
    val_counts = {(TRUE, None): 100, (FALSE, None): 300, (UNKNOWN, TRUE): 250, (UNKNOWN, FALSE): 250}
    test_counts = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    rng = np.random.default_rng(4500)
    tr_pool = sample_templates(tr_t, train_counts, rng)
    va_pool = sample_templates(va_t, val_counts, rng)
    te_pool = sample_templates(te_t, test_counts, rng)

    # Paired prompts use UNKNOWN test templates; both hidden labels are assigned
    # to the same surface.
    unknown_test = [t for t in te_t if t.open_label == UNKNOWN]
    prng = np.random.default_rng(4510)
    idx = prng.choice(len(unknown_test), size=300, replace=False)
    paired_templates = [unknown_test[int(i)] for i in idx]

    payload = {
        "scope": "post-hoc clean-split replacement for E17; canonical prompt orbit held out",
        "overlap": overlap,
        "label_counts": {
            "train": dict(Counter(t.open_label for t in tr_pool)),
            "test": dict(Counter(t.open_label for t in te_pool)),
        },
        "conditions": {},
    }

    for condition, train_rep, test_rep in (
        ("standard", "random", "random"),
        ("fact_canon", "facts", "full"),
        ("full_canon", "full", "full"),
    ):
        train = [render_template(t, train_rep, np.random.default_rng(1000 + i)) for i, t in enumerate(tr_pool)]
        val = [render_template(t, test_rep if condition != "standard" else train_rep, np.random.default_rng(2000 + i)) for i, t in enumerate(va_pool)]
        test = [render_template(t, test_rep, np.random.default_rng(3000 + i)) for i, t in enumerate(te_pool)]
        # For fact_canon, validation/test use the canonical interface; training
        # sees canonical fact order but original random symbol names.
        paired = []
        for i, t in enumerate(paired_templates):
            base = render_template(t, test_rep, np.random.default_rng(4000 + i))
            paired.append(replace(base, closed_label=TRUE))
            paired.append(replace(base, closed_label=FALSE))
        rows = []
        for seed in args.seeds:
            started = time.perf_counter()
            model, val_bal = train_model(seed, train, val, device, args.epochs, args.patience)
            train_result = evaluate(model, train, device, collect_hidden=True)
            val_result = evaluate(model, val, device, collect_hidden=True)
            test_result = evaluate(model, test, device, collect_hidden=True)
            paired_result = evaluate(model, paired, device)
            probe = fit_probe(train_result, val_result, test_result, test)
            within_auc, within_n = macro_within(probe["score"], probe["labels"], probe["keys"])
            # Exact uniform version-space posterior on the same hidden-balanced test.
            hidden_mask, hidden_y = hidden_pairs(test_result)
            posterior = test_result["posterior"][hidden_mask]
            posterior_auc = float(roc_auc_score(hidden_y, posterior))
            row = {
                "seed": seed,
                "val_balanced_acc": val_bal,
                "open": open_metrics(test_result),
                "paired": paired_metrics(paired_result),
                "probe": {
                    "val_auc": probe["val_auc"], "test_auc": probe["test_auc"],
                    "within_class_auc": within_auc, "n_shared_classes": within_n,
                },
                "posterior_auc": posterior_auc,
                "elapsed_seconds": time.perf_counter() - started,
            }
            rows.append(row)
            print(json.dumps({"condition": condition, **row}, indent=2), flush=True)
            torch.save(model.state_dict(), args.out / f"{condition}_seed{seed}.pt")

        # Prompt-only hidden-truth baseline uses the training and test templates,
        # not model hidden states.
        po = prompt_only(tr_pool, te_pool)
        payload["conditions"][condition] = {
            "prompt_only_hidden_auc": po["test_auc"],
            "aggregate": {},
            "seeds": rows,
        }
        for key_name in ("balanced_acc", "open_true_acc", "open_false_acc", "open_unknown_acc", "true_unknown_gap"):
            vals = [r["open"][key_name] for r in rows]
            payload["conditions"][condition]["aggregate"][key_name] = {
                "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values": vals,
            }
        for key_name in ("unknown_acc", "commit_rate", "false_share_committed", "delta", "commit_gap"):
            vals = [r["paired"][key_name] for r in rows]
            payload["conditions"][condition]["aggregate"][key_name] = {
                "mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)), "values": vals,
            }
        for key_name in ("test_auc", "within_class_auc"):
            vals = [r["probe"][key_name] for r in rows]
            payload["conditions"][condition]["aggregate"]["probe_" + key_name] = {
                "mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)), "values": vals,
            }

    (args.out / "e45_orbit_open_world.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
