"""E75: frozen Qwen final-state readout on the controlled-English bridge."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import enumerate_posets
from research.e70_controlled_nl import render_text
from research.orbit_invariance import group_templates, grouped_folds, make_fold_data


CONDITIONS = {
    "CC": ("canonical", "canonical"),
    "CR": ("random", "canonical"),
    "RC": ("canonical", "random"),
    "RR": ("random", "random"),
}


def extract_features(model, tokenizer, templates, symbol_mode, fact_mode, seed, device):
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for template in templates:
        text, label = render_text(template, rng, symbol_mode, fact_mode)
        texts.append(text)
        labels.append(label)

    features = []
    for start in range(0, len(texts), 16):
        enc = tokenizer(
            texts[start : start + 16],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**enc, output_hidden_states=True).hidden_states[-1]
        lengths = enc["attention_mask"].sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=device), lengths]
        features.append(pooled.float().cpu().numpy())
    return np.concatenate(features), np.asarray(labels)


def metrics(y, prob):
    pred = prob.argmax(axis=1)
    recalls = {
        name: float((pred[y == label] == label).mean())
        for name, label in (("true", 0), ("false", 1), ("unknown", 2))
    }
    mask = (y == 1) | (y == 2)
    return {
        "balanced": float(np.mean(list(recalls.values()))),
        **recalls,
        "unknown_vs_false_auc": float(
            roc_auc_score((y[mask] == 2).astype(int), prob[mask, 2])
        ),
    }


def paired_interval(rows, condition_a, condition_b, metric, draws=20000, seed=20261104):
    """Fold-level paired bootstrap; folds, not templates, are the unit."""
    by_fold = {}
    for row in rows:
        by_fold.setdefault(row["fold"], {})[row["condition"]] = row
    diffs = np.asarray([
        values[condition_a][metric] - values[condition_b][metric]
        for values in by_fold.values()
        if condition_a in values and condition_b in values
    ], dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(draws, len(diffs)), replace=True).mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "positive_folds": int((diffs > 0).sum()),
        "n_folds": int(len(diffs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--out", type=Path, default=Path("research/results/e75_qwen_frozen_probe_prereg300_prompt.json"))
    ap.add_argument("--group-kind", choices=["facts", "prompt"], default="prompt")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--train-per-label", type=int, default=300)
    ap.add_argument("--val-per-label", type=int, default=50)
    ap.add_argument("--test-per-label", type=int, default=80)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    ap.add_argument("--readout-C", type=float, default=0.1)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = group_templates(bank, args.group_kind)
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    split_args = SimpleNamespace(
        data_seed=args.data_seed,
        train_per_label=args.train_per_label,
        val_per_label=args.val_per_label,
        test_per_label=args.test_per_label,
    )

    rows = []
    split = {}
    for fold in args.folds:
        train_t, val_t, test_t, n_train_groups, n_val_groups, n_test_groups = make_fold_data(
            groups, folds, fold, split_args
        )
        split[str(fold)] = {
            "train_groups": n_train_groups,
            "val_groups": n_val_groups,
            "test_groups": n_test_groups,
            "train_templates": len(train_t),
            "val_templates": len(val_t),
            "test_templates": len(test_t),
            "test_label_counts": dict(Counter(int(t.open_label) for t in test_t)),
        }
        # The common interface is CC for every condition, matching E70.
        x_test, y_test = extract_features(
            model, tokenizer, test_t, "canonical", "canonical", 8100 + fold, device
        )
        for condition, (symbol_mode, fact_mode) in CONDITIONS.items():
            x_train, y_train = extract_features(
                model, tokenizer, train_t, symbol_mode, fact_mode, 8200 + fold, device
            )
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=args.readout_C,
                    random_state=0,
                ),
            ).fit(x_train, y_train)
            prob = clf.predict_proba(x_test)
            row = {
                "fold": fold,
                "condition": condition,
                "train_interface": condition,
                "test_interface": "CC",
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                **metrics(y_test, prob),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    summary = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            key: float(np.mean([row[key] for row in selected]))
            for key in ("balanced", "true", "false", "unknown", "unknown_vs_false_auc")
        }

    cc = summary["CC"]
    cr = summary["CR"]
    rc = summary["RC"]
    rr = summary["RR"]
    status = {
        "E75-P1": bool(cc["balanced"] >= 0.80 and cc["unknown"] >= 0.65),
        "E75-P2": bool(
            cc["balanced"] - cr["balanced"] >= 0.10
            and cc["unknown"] - cr["unknown"] >= 0.08
        ),
        "E75-P3": bool(
            cc["balanced"] - rr["balanced"] >= 0.15
            and min(cr["balanced"], rc["balanced"]) >= rr["balanced"]
            and max(cr["balanced"], rc["balanced"]) <= cc["balanced"]
        ),
    }
    paired = {
        f"{a}-{b}": {
            metric: paired_interval(rows, a, b, metric)
            for metric in ("balanced", "unknown", "unknown_vs_false_auc")
        }
        for a, b in (("CC", "CR"), ("CC", "RR"), ("CR", "RR"), ("CC", "RC"))
    }
    payload = {
        "scope": (
            "frozen Qwen2.5-0.5B-Instruct; common CC test interface; "
            f"{args.group_kind}-group folds; pre-registered {args.train_per_label}/label"
        ),
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "split": split,
        "summary": summary,
        "paired_fold_bootstrap": paired,
        "status": status,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
