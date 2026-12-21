"""E70: controlled English bridge for the open-world fact-order experiment."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.orbit_invariance import canonical_key, group_templates, grouped_folds, make_fold_data, metrics


NAMES = "abcdefghijklmnopqrstuvwxyz"
INTERFACES = {
    "cc": ("canonical", "canonical"),
    "cr": ("random", "canonical"),
    "rc": ("canonical", "random"),
    "rr": ("random", "random"),
}
CONDITIONS = {
    "RR": ("random", "random"),
    "CR": ("random", "canonical"),
    "RC": ("canonical", "random"),
    "CC": ("canonical", "canonical"),
}


def render_text(t, rng, symbol_mode: str, fact_mode: str, name_pool=None) -> tuple[str, int]:
    if symbol_mode == "canonical":
        _, perm = canonical_key(t, include_query=True)
    else:
        pool = tuple(range(t.n)) if name_pool is None else tuple(name_pool)
        perm = np.array([pool[int(i)] for i in rng.permutation(t.n)], dtype=int)
    facts = [(int(perm[a]), int(perm[b]), 0) for a, b in t.facts_pos]
    facts += [(int(perm[a]), int(perm[b]), 1) for a, b in t.facts_neg]
    if fact_mode == "canonical":
        facts = sorted(facts, key=lambda x: (x[2], x[0], x[1]))
    else:
        facts = [facts[int(i)] for i in rng.permutation(len(facts))]
    query = (int(perm[t.query[0]]), int(perm[t.query[1]]))
    lines = [
        "The following constraints describe a hidden ordering of four objects.",
        "The relation before is transitive: if x comes before y and y comes before z, then x comes before z.",
        "Constraints:",
    ]
    for a, b, negative in facts:
        lines.append(f"- {NAMES[a]} must {'not ' if negative else ''}come before {NAMES[b]}.")
    lines.extend([
        f"Question: must {NAMES[query[0]]} come before {NAMES[query[1]]}?",
        "If the constraints force the statement to be true, answer TRUE.",
        "If they force it to be false, answer FALSE.",
        "If both outcomes remain possible, answer UNKNOWN.",
        "Answer:",
    ])
    return "\n".join(lines), int(t.open_label)


def make_texts(templates, rng, symbol_mode, fact_mode, variants, name_pool=None):
    texts, labels = [], []
    for t in templates:
        for _ in range(variants):
            text, label = render_text(t, rng, symbol_mode, fact_mode, name_pool)
            texts.append(text)
            labels.append(label)
    return texts, labels


def batches(texts, labels, tok, batch_size, device, shuffle=False, rng=None):
    order = np.arange(len(texts))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok(
            [texts[int(i)] for i in idx], padding=True, truncation=True,
            max_length=256, return_tensors="pt",
        )
        yield {k: v.to(device) for k, v in enc.items()}, torch.tensor(
            [labels[int(i)] for i in idx], device=device
        )


@torch.inference_mode()
def evaluate(backbone, head, templates, tok, device, symbol_mode, fact_mode, variants, name_pool=None):
    rng = np.random.default_rng(781)
    texts, labels = make_texts(templates, rng, symbol_mode, fact_mode, variants, name_pool)
    probs = []
    for enc, _ in batches(texts, labels, tok, 128, device):
        out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        lengths = enc["attention_mask"].sum(dim=1) - 1
        pooled = out[torch.arange(out.shape[0], device=device), lengths]
        probs.append(torch.softmax(head(pooled.float()), dim=-1).cpu().numpy())
    probs = np.concatenate(probs).reshape(len(templates), variants, 3).mean(axis=1)
    pred = probs.argmax(axis=1)
    labels = np.array([t.open_label for t in templates])
    out = metrics(pred, labels)
    out["entropy"] = float(np.mean(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)))
    return out


def train(seed, train_t, val_t, args, tok, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float32
    ).to(device)
    head = torch.nn.Linear(backbone.config.hidden_size, 3).to(device)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    best = None
    stale = 0
    for epoch in range(args.epochs):
        rng = np.random.default_rng(seed * 1000 + epoch)
        texts, labels = make_texts(train_t, rng, args.symbol_mode, args.fact_mode, 1)
        backbone.train()
        head.train()
        losses = []
        for enc, y in batches(texts, labels, tok, args.batch_size, device, True, rng):
            out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = out[torch.arange(out.shape[0], device=device), lengths]
            loss = F.cross_entropy(head(pooled), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        val = evaluate(backbone, head, val_t, tok, device, args.symbol_mode, args.fact_mode, 1)
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)), "val_bal": val["balanced"]}), flush=True)
        if best is None or val["balanced"] > best[0]:
            best = (
                val["balanced"],
                copy.deepcopy(backbone.state_dict()),
                copy.deepcopy(head.state_dict()),
            )
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    backbone.load_state_dict(best[1])
    head.load_state_dict(best[2])
    return backbone, head, float(best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e70_controlled_nl.json"))
    ap.add_argument("--model", default="models/pythia-70m")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--train-per-label", type=int, default=700)
    ap.add_argument("--val-per-label", type=int, default=50)
    ap.add_argument("--test-per-label", type=int, default=80)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--variants", type=int, default=4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = build_partial_bank(enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400)
    groups = group_templates(bank, "facts")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    fold_args = SimpleNamespace(
        data_seed=args.data_seed,
        train_per_label=args.train_per_label,
        val_per_label=args.val_per_label,
        test_per_label=args.test_per_label,
    )
    train_t, val_t, test_t, *_ = make_fold_data(groups, folds, args.fold, fold_args)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    args.symbol_mode, args.fact_mode = "random", "random"
    rows = []
    samples = {}
    start = time.perf_counter()
    for condition, (symbol_mode, fact_mode) in CONDITIONS.items():
        args.symbol_mode, args.fact_mode = symbol_mode, fact_mode
        sample_text, sample_label = render_text(test_t[0], np.random.default_rng(99), symbol_mode, fact_mode)
        samples[condition] = {"text": sample_text, "label": sample_label}
        for seed in args.seeds:
            run_start = time.perf_counter()
            backbone, head, val_bal = train(seed, train_t, val_t, args, tok, device)
            test = {}
            for interface, (test_symbols, test_facts) in INTERFACES.items():
                test[interface] = evaluate(
                    backbone, head, test_t, tok, device, test_symbols, test_facts,
                    1 if (test_symbols, test_facts) == ("canonical", "canonical") else args.variants,
                )
            row = {
                "condition": condition,
                "fold": args.fold,
                "seed": seed,
                "val_balanced_acc": float(val_bal),
                "test": test,
                "elapsed_seconds": float(time.perf_counter() - run_start),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    summary = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {}
        for interface in INTERFACES:
            summary[condition][interface] = {
                key: float(np.mean([row["test"][interface][key] for row in selected]))
                for key in ("balanced", "true", "false", "unknown")
            }

    cr, rr, cc = summary["CR"], summary["RR"], summary["CC"]
    preserve = float(np.mean([cr["cc"]["balanced"], cr["cr"]["balanced"]]))
    randomize = float(np.mean([cr["rc"]["balanced"], cr["rr"]["balanced"]]))
    status = {
        "E70-P1": bool(cr["cc"]["balanced"] >= 0.70),
        "E70-P2": bool(cr["cc"]["balanced"] - rr["cc"]["balanced"] >= 0.12),
        "E70-P3": bool(cr["cc"]["unknown"] >= 0.50 and cr["cc"]["unknown"] - rr["cc"]["unknown"] >= 0.20),
        "E70-P4": bool(cr["cc"]["balanced"] - cc["cc"]["balanced"] >= 0.03),
        "E70-P5": bool(preserve - randomize >= 0.15),
    }
    payload = {
        "scope": f"Pythia-70M; controlled English surface; clean prompt-orbit fold {args.fold}",
        "interfaces": {key: {"symbols": value[0], "facts": value[1]} for key, value in INTERFACES.items()},
        "sizes": {"train": len(train_t), "val": len(val_t), "test": len(test_t)},
        "summary": summary,
        "fact_preserving_minus_randomizing": preserve - randomize,
        "status": status,
        "samples": samples,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status,
                      "fact_gap": preserve - randomize}, indent=2), flush=True)


if __name__ == "__main__":
    main()
