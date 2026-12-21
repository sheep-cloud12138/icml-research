"""E76: causal steering test for the Qwen UNKNOWN-vs-FALSE direction."""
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
from research.e75_qwen_frozen_probe import extract_features, metrics
from research.orbit_invariance import group_templates, grouped_folds, make_fold_data


ALPHAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def paired_interval(rows, key_a, key_b, metric, draws=20000, seed=20261105):
    diffs = np.asarray([
        row[key_a][metric] - row[key_b][metric]
        for row in rows
    ], dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(draws, len(diffs)), replace=True).mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "positive_folds": int((diffs > 0).sum()),
        "n_folds": int(len(diffs)),
    }


def answer_ids(tokenizer):
    ids = {}
    for name in ("TRUE", "FALSE", "UNKNOWN"):
        pieces = tokenizer.encode(f" {name}", add_special_tokens=False)
        if len(pieces) != 1:
            raise ValueError(f"{name!r} is not one token: {pieces}")
        ids[name] = pieces[0]
    return ids


def candidate_scores(model, tokenizer, templates, direction, alpha, ids, device):
    texts, labels = [], []
    rng = np.random.default_rng(7600)
    for template in templates:
        text, label = render_text(template, rng, "canonical", "canonical")
        texts.append(text)
        labels.append(label)
    probs = []
    head = model.lm_head
    for start in range(0, len(texts), 16):
        enc = tokenizer(
            texts[start : start + 16],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
        lengths = enc["attention_mask"].sum(dim=1) - 1
        hidden = out.hidden_states[-1][torch.arange(len(lengths), device=device), lengths]
        hidden = hidden.float()
        if alpha != 0.0:
            hidden = hidden + alpha * direction.to(hidden.device, hidden.dtype)
        with torch.inference_mode():
            logits = head(hidden.to(head.weight.dtype))[:, [ids["TRUE"], ids["FALSE"], ids["UNKNOWN"]]]
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    prob = np.concatenate(probs, axis=0)
    return metrics(np.asarray(labels), prob), prob


def probe_direction(x, y, seed=0):
    keep = (y == 1) | (y == 2)
    x2, y2 = x[keep], (y[keep] == 2).astype(int)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.05,
            max_iter=4000,
            class_weight="balanced",
            random_state=seed,
        ),
    ).fit(x2, y2)
    scale = clf.named_steps["standardscaler"].scale_
    coef = clf.named_steps["logisticregression"].coef_[0]
    vector = coef / np.where(scale == 0, 1.0, scale)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("degenerate probe direction")
    return vector / norm, float(clf.score(x2, y2)), float(
        roc_auc_score(y2, clf.predict_proba(x2)[:, 1])
    )


def choose_alpha(model, tokenizer, templates, direction, ids, device):
    candidates = []
    for alpha in ALPHAS:
        result, _ = candidate_scores(model, tokenizer, templates, direction, alpha, ids, device)
        candidates.append({"alpha": alpha, **result})
    feasible = [row for row in candidates if row["false"] >= 0.80]
    pool = feasible or candidates
    best = max(pool, key=lambda row: (row["balanced"], row["unknown"], -row["alpha"]))
    return best, candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--out", type=Path, default=Path("research/results/e76_qwen_unknown_steering.json"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--train-per-label", type=int, default=300)
    ap.add_argument("--val-per-label", type=int, default=50)
    ap.add_argument("--test-per-label", type=int, default=80)
    ap.add_argument("--split-seed", type=int, default=20261102)
    ap.add_argument("--data-seed", type=int, default=20261103)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    ids = answer_ids(tokenizer)

    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = group_templates(bank, "prompt")
    folds, _ = grouped_folds(groups, 5, args.split_seed)
    split_args = SimpleNamespace(
        data_seed=args.data_seed,
        train_per_label=args.train_per_label,
        val_per_label=args.val_per_label,
        test_per_label=args.test_per_label,
    )

    rows = []
    for fold in args.folds:
        train_t, val_t, test_t, *_ = make_fold_data(groups, folds, fold, split_args)
        x_train, y_train = extract_features(
            model, tokenizer, train_t, "canonical", "canonical", 8100 + fold, device
        )
        x_val, y_val = extract_features(
            model, tokenizer, val_t, "canonical", "canonical", 8101 + fold, device
        )
        direction, train_acc, train_auc = probe_direction(x_train, y_train)
        direction_t = torch.tensor(direction, dtype=torch.float32, device=device)
        rng = np.random.default_rng(7600 + fold)
        random_direction = torch.tensor(
            rng.permutation(direction), dtype=torch.float32, device=device
        )

        probe_mask = (y_val == 1) | (y_val == 2)
        probe_auc = float(roc_auc_score(
            (y_val[probe_mask] == 2).astype(int),
            x_val[probe_mask] @ direction,
        ))
        selected, val_grid = choose_alpha(
            model, tokenizer, val_t, direction_t, ids, device
        )
        selected_random, random_grid = choose_alpha(
            model, tokenizer, val_t, random_direction, ids, device
        )
        base, _ = candidate_scores(model, tokenizer, test_t, direction_t, 0.0, ids, device)
        steered, _ = candidate_scores(
            model, tokenizer, test_t, direction_t, selected["alpha"], ids, device
        )
        random_result, _ = candidate_scores(
            model, tokenizer, test_t, random_direction, selected_random["alpha"], ids, device
        )
        row = {
            "fold": fold,
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "n_test": int(len(test_t)),
            "probe_train_acc": train_acc,
            "probe_train_auc": train_auc,
            "probe_val_auc": probe_auc,
            "selected_alpha": selected["alpha"],
            "selected_random_alpha": selected_random["alpha"],
            "base": base,
            "steered": steered,
            "random_control": random_result,
            "validation_grid": val_grid,
            "random_validation_grid": random_grid,
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in (
            "fold", "probe_train_auc", "probe_val_auc", "selected_alpha",
            "base", "steered", "random_control",
        )}), flush=True)

    def mean_block(key):
        return {
            metric: float(np.mean([row[key][metric] for row in rows]))
            for metric in ("balanced", "true", "false", "unknown")
        }

    summary = {
        "base": mean_block("base"),
        "steered": mean_block("steered"),
        "random_control": mean_block("random_control"),
        "mean_selected_alpha": float(np.mean([row["selected_alpha"] for row in rows])),
        "mean_selected_random_alpha": float(np.mean([row["selected_random_alpha"] for row in rows])),
    }
    paired = {}
    for name, a, b in (
        ("steered-base", "steered", "base"),
        ("steered-random", "steered", "random_control"),
    ):
        paired[name] = {
            metric: paired_interval(rows, a, b, metric)
            for metric in ("balanced", "true", "false", "unknown")
        }
    base = summary["base"]
    steered = summary["steered"]
    random_control = summary["random_control"]
    status = {
        "E76-P1": bool(base["unknown"] <= 0.10 and base["false"] >= 0.50),
        "E76-P2": bool(
            steered["unknown"] - base["unknown"] >= 0.10
            and steered["balanced"] - base["balanced"] >= 0.05
        ),
        "E76-P3": bool(
            base["false"] - steered["false"] <= 0.10
            and base["true"] - steered["true"] <= 0.10
        ),
        "E76-P4": bool(
            steered["balanced"] - random_control["balanced"] >= 0.05
        ),
    }
    payload = {
        "scope": "frozen Qwen2.5-0.5B-Instruct; prompt-orbit 300/label; causal final-state steering",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "answer_token_ids": ids,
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
