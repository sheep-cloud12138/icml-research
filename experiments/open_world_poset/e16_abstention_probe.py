"""E16: can a post-hoc ambiguity probe repair the uniform-generator false bias?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .e1 import evaluate
from .e14_uniform_generator import build_examples
from .poset_data import FALSE, TRUE, UNKNOWN
from .tiny_model import TinyTransformer


def fit_ambiguity_probe(train_result, val_result):
    x_train = train_result["pooled_hidden"]
    y_train = (train_result["open_label"] == UNKNOWN).astype(int)
    x_val = val_result["pooled_hidden"]
    y_val = (val_result["open_label"] == UNKNOWN).astype(int)
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
        scaler = StandardScaler()
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        )
        probe.fit(scaler.fit_transform(x_train), y_train)
        score = probe.predict_proba(scaler.transform(x_val))[:, 1]
        auc = roc_auc_score(y_val, score)
        if best is None or auc > best[0]:
            best = (auc, c_value, scaler, probe)
    return best


def apply_abstention(result, scores, threshold):
    pred = result["pred"].copy()
    pred[scores >= threshold] = UNKNOWN
    label = result["label"]
    recalls = {name: float((pred[label == value] == value).mean()) for name, value in (("true", TRUE), ("false", FALSE), ("unknown", UNKNOWN))}
    wrong = (label == UNKNOWN) & (pred != UNKNOWN)
    return {
        **recalls,
        "balanced_acc": float(np.mean(list(recalls.values()))),
        "unknown_error_false_share": float((pred[wrong] == FALSE).mean()) if wrong.any() else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("research/results/e14_uniform"))
    ap.add_argument("--out", type=Path, default=Path("research/results/e16_probe"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports = []
    thresholds = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    for seed in args.seeds:
        train, val, test = build_examples(seed)
        model = TinyTransformer(
            vocab_size=16,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
            ff_width=args.ff_width,
            dropout=0.05,
        ).to(device)
        model.load_state_dict(torch.load(args.dir / f"model_seed{seed}.pt", map_location=device))
        model.eval()
        train_result = evaluate(model, train, device, collect_hidden=True)
        val_result = evaluate(model, val, device, collect_hidden=True)
        test_result = evaluate(model, test, device, collect_hidden=True)
        auc, c_value, scaler, probe = fit_ambiguity_probe(train_result, val_result)
        val_score = probe.predict_proba(scaler.transform(val_result["pooled_hidden"]))[:, 1]
        test_score = probe.predict_proba(scaler.transform(test_result["pooled_hidden"]))[:, 1]
        baseline = apply_abstention(test_result, np.zeros_like(test_score), 1.1)
        candidates = []
        for threshold in thresholds:
            val_metrics = apply_abstention(val_result, val_score, threshold)
            test_metrics = apply_abstention(test_result, test_score, threshold)
            candidates.append({"threshold": threshold, "val": val_metrics, "test": test_metrics})
        chosen = max(candidates, key=lambda item: item["val"]["balanced_acc"])
        report = {
            "seed": seed,
            "probe_auc": float(auc),
            "selected_C": c_value,
            "baseline": baseline,
            "chosen": chosen,
            "candidates": candidates,
        }
        reports.append(report)
        print(json.dumps(report, indent=2), flush=True)
    aggregate = {
        "n_seeds": len(reports),
        "mean_probe_auc": float(np.mean([r["probe_auc"] for r in reports])),
        "baseline_unknown": float(np.mean([r["baseline"]["unknown"] for r in reports])),
        "chosen_unknown": float(np.mean([r["chosen"]["test"]["unknown"] for r in reports])),
        "baseline_balanced": float(np.mean([r["baseline"]["balanced_acc"] for r in reports])),
        "chosen_balanced": float(np.mean([r["chosen"]["test"]["balanced_acc"] for r in reports])),
        "chosen_thresholds": [r["chosen"]["threshold"] for r in reports],
    }
    (args.out / "e16_stats.json").write_text(json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
