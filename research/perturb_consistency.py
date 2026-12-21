"""Pilot: does meaning-preserving prompt permutation identify epistemic uncertainty?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import encode
from experiments.open_world_poset.tiny_model import TinyTransformer


def templates():
    bank = build_partial_bank(
        enumerate_posets(4),
        np.random.default_rng(8100),
        repeats=250,
        max_per_poset=400,
    )
    _, _, test = split_prompt_bank(bank)
    return test


def sample_groups(test, n_true=80, n_false=500, n_unknown_true=350, n_unknown_false=350, seed=123):
    rng = np.random.default_rng(seed)
    pools = {
        "true": [t for t in test if t.open_label == TRUE],
        "false": [t for t in test if t.open_label == FALSE],
        "unknown_true": [t for t in test if t.open_label == UNKNOWN and t.closed_label == TRUE],
        "unknown_false": [t for t in test if t.open_label == UNKNOWN and t.closed_label == FALSE],
    }
    out = []
    for name, n in (("true", n_true), ("false", n_false), ("unknown_true", n_unknown_true), ("unknown_false", n_unknown_false)):
        pool = pools[name]
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        out.extend((name, pool[int(i)]) for i in idx)
    return out


def make_examples(groups, k, seed=777):
    rng = np.random.default_rng(seed)
    rows = []
    for name, template in groups:
        rows.append([encode(template, 0, rng) for _ in range(k)])
    return rows


def model_predictions(model, rows, device):
    flat = [example for group in rows for example in group]
    result = evaluate(model, flat, device)
    pred = result["pred"].reshape(len(rows), -1)
    prob = result["prob"].reshape(len(rows), -1, 3)
    return pred, prob


def summarize(pred, prob, groups):
    # pred: [groups, k], prob: [groups, k, 3]
    conflict = []
    entropy = []
    for row in pred:
        counts = np.bincount(row, minlength=3) / len(row)
        conflict.append(1.0 - counts.max())
        p = np.clip(counts, 1e-9, 1.0)
        entropy.append(float(-(p * np.log(p)).sum()))
    conflict = np.array(conflict)
    entropy = np.array(entropy)
    labels = np.array([name for name, _ in groups])
    is_unknown = np.array([name.startswith("unknown") for name in labels])
    out = {
        "n_groups": len(groups),
        "k": int(pred.shape[1]),
        "conflict_mean": float(conflict.mean()),
        "conflict_unknown": float(conflict[is_unknown].mean()),
        "conflict_forced": float(conflict[~is_unknown].mean()),
        "entropy_mean": float(entropy.mean()),
        "auc_conflict_unknown_vs_forced": float(roc_auc_score(is_unknown, conflict)),
        "auc_entropy_unknown_vs_forced": float(roc_auc_score(is_unknown, entropy)),
        "agreement_all": float((conflict == 0).mean()),
        "per_stratum": {},
    }
    for name in ("true", "false", "unknown_true", "unknown_false"):
        mask = labels == name
        out["per_stratum"][name] = {
            "n": int(mask.sum()),
            "conflict": float(conflict[mask].mean()),
            "all_agree": float((conflict[mask] == 0).mean()),
            "pred_false_rate": float((pred[mask] == FALSE).mean()),
            "pred_unknown_rate": float((pred[mask] == UNKNOWN).mean()),
        }
    for threshold in (0.0, 0.25, 0.5):
        pred_override = (conflict > threshold)
        # evaluate forced accuracy with abstention override
        forced = ~is_unknown
        out[f"override_{threshold}"] = {
            "forced_unknown_rate": float(pred_override[forced].mean()),
            "unknown_abstain_rate": float(pred_override[is_unknown].mean()),
        }
    return out, conflict, entropy


def load_model(path, seed, device):
    model = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    model.load_state_dict(torch.load(path / f"model_seed{seed}.pt", map_location=device))
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, default=Path("research/results/perturb_consistency"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = sample_groups(templates())
    rows = make_examples(groups, args.k)
    payload = {}
    for name, path in (("tiny_standard", Path("research/results/e17_standard5_pat8")), ("tiny_balanced", Path("research/results/e17_uniform5_pat8"))):
        seed_out = []
        for seed in args.seeds:
            model = load_model(path, seed, device)
            pred, prob = model_predictions(model, rows, device)
            summary, conflict, entropy = summarize(pred, prob, groups)
            seed_out.append({"seed": seed, **summary})
        payload[name] = {"seeds": seed_out}
        for key in ("auc_conflict_unknown_vs_forced", "auc_entropy_unknown_vs_forced", "conflict_unknown", "conflict_forced"):
            vals = [row[key] for row in seed_out]
            payload[name][key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values": vals}
        print(name, json.dumps(payload[name], indent=2))
    (args.out / "pilot.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
