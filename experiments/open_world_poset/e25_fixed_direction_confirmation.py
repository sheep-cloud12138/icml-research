"""E25: confirm a fixed commitment-direction correction on fresh seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .e1 import evaluate
from .e8_analysis import build_examples as build_standard_examples
from .e14_uniform_generator import build_examples as build_balanced_examples, train_one
from .e22_commitment_margin import paired_test_examples
from .e23_commitment_prior import (
    adjusted_pred,
    ambiguous_metrics,
    mean_std,
    standard_metrics,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e25_fixed_direction"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    delta, theta = 1.0, -0.5
    train_args = SimpleNamespace(
        epochs=args.epochs,
        patience=args.patience,
        batch_size=128,
        lr=1e-3,
        weight_decay=0.01,
        width=128,
        layers=6,
        heads=4,
        ff_width=512,
        dropout=0.05,
        unknown_weight=1.0,
    )
    _, _, standard_test = build_standard_examples("prompt")
    paired = paired_test_examples(350)
    results = []
    for seed in args.seeds:
        train, val, _ = build_balanced_examples(seed)
        model, best_val, history = train_one(seed, train_args, train, val, device)
        paired_result = evaluate(model, paired, device)
        standard_result = evaluate(model, standard_test, device)
        baseline_paired = ambiguous_metrics(paired_result, paired_result["pred"])
        baseline_standard = standard_metrics(standard_result, standard_result["pred"])
        calibrated_paired = ambiguous_metrics(
            paired_result, adjusted_pred(paired_result, delta, theta)
        )
        calibrated_standard = standard_metrics(
            standard_result, adjusted_pred(standard_result, delta, theta)
        )
        results.append(
            {
                "seed": seed,
                "best_val_balanced_acc": best_val,
                "history": history,
                "baseline_paired": baseline_paired,
                "baseline_standard": baseline_standard,
                "calibrated_paired": calibrated_paired,
                "calibrated_standard": calibrated_standard,
            }
        )
        print(json.dumps(results[-1], indent=2), flush=True)

    aggregate = {}
    for name in ("baseline", "calibrated"):
        aggregate[name] = {
            "paired_false_share_committed": mean_std(results, f"{name}_paired.false_share_committed"),
            "paired_unknown_acc": mean_std(results, f"{name}_paired.unknown_acc"),
            "paired_commit_rate": mean_std(results, f"{name}_paired.commit_rate"),
            "paired_gap": mean_std(results, f"{name}_paired.delta"),
            "standard_gap": mean_std(results, f"{name}_standard.delta"),
            "standard_balanced_acc": mean_std(results, f"{name}_standard.balanced_acc"),
            "standard_unknown_acc": mean_std(results, f"{name}_standard.unknown_acc"),
            "forced_false_acc": mean_std(results, f"{name}_standard.forced_false_acc"),
        }
    base = aggregate["baseline"]
    calibrated = aggregate["calibrated"]
    checks = {
        "E25-P1_false_share_drop_ge_0.10": bool(
            base["paired_false_share_committed"]["mean"]
            - calibrated["paired_false_share_committed"]["mean"] >= 0.10
        ),
        "E25-P2_unknown_loss_le_0.05": bool(
            base["paired_unknown_acc"]["mean"] - calibrated["paired_unknown_acc"]["mean"] <= 0.05
        ),
        "E25-P3_standard_gap_positive": bool(calibrated["standard_gap"]["mean"] > 0),
        "E25-P4_standard_balanced_loss_le_0.05": bool(
            base["standard_balanced_acc"]["mean"] - calibrated["standard_balanced_acc"]["mean"] <= 0.05
        ),
        "E25-P5_paired_gap_zero": bool(
            np.allclose(calibrated["paired_gap"]["values"], 0.0)
        ),
        "stop_commit_ge_0.10": bool(calibrated["paired_commit_rate"]["mean"] >= 0.10),
        "stop_forced_false_loss_le_0.10": bool(
            base["forced_false_acc"]["mean"] - calibrated["forced_false_acc"]["mean"] <= 0.10
        ),
    }
    output = {
        "transform": {"delta": delta, "theta": theta},
        "aggregate": aggregate,
        "checks": checks,
        "seeds": results,
    }
    (args.out / "e25_fixed_direction.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps({"aggregate": aggregate, "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
