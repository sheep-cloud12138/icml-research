"""E23B: per-checkpoint validation calibration of the commitment direction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate
from .e8_analysis import build_examples as build_standard_examples
from .e14_uniform_generator import build_examples as build_balanced_examples
from .e23_commitment_prior import (
    adjusted_pred,
    ambiguous_metrics,
    load_tiny,
    mean_std,
    select_transform,
    standard_metrics,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e23b_per_checkpoint"))
    ap.add_argument("--base-dir", type=Path, default=Path("research/results/e17_uniform5_pat8"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .e22_commitment_margin import paired_test_examples

    _, _, standard_test = build_standard_examples("prompt")
    paired = paired_test_examples(350)
    grid = [
        (delta, theta)
        for delta in np.linspace(0.0, 3.0, 13)
        for theta in np.linspace(-2.0, 2.0, 17)
    ]
    results = []
    for seed in args.seeds:
        train, val, _ = build_balanced_examples(seed)
        model = load_tiny(args.base_dir, seed, device)
        val_result = evaluate(model, val, device)
        selected, candidates = select_transform(val_result, val_result["pred"], grid)
        paired_result = evaluate(model, paired, device)
        standard_result = evaluate(model, standard_test, device)
        baseline_paired = ambiguous_metrics(paired_result, paired_result["pred"])
        baseline_standard = standard_metrics(standard_result, standard_result["pred"])
        calibrated_paired = ambiguous_metrics(
            paired_result, adjusted_pred(paired_result, selected["delta"], selected["theta"])
        )
        calibrated_standard = standard_metrics(
            standard_result,
            adjusted_pred(standard_result, selected["delta"], selected["theta"]),
        )
        results.append(
            {
                "seed": seed,
                "selected": selected,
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
        }
    drop = aggregate["baseline"]["paired_false_share_committed"]["mean"] - aggregate["calibrated"]["paired_false_share_committed"]["mean"]
    loss = aggregate["baseline"]["paired_unknown_acc"]["mean"] - aggregate["calibrated"]["paired_unknown_acc"]["mean"]
    checks = {
        "E23B-P1_false_share_drop_ge_0.10": bool(drop >= 0.10),
        "E23B-P2_accuracy_loss_le_0.05": bool(loss <= 0.05),
        "E23B-P3_standard_gap_positive": bool(aggregate["calibrated"]["standard_gap"]["mean"] > 0),
        "E23B-P4_paired_gap_zero": bool(np.allclose(aggregate["calibrated"]["paired_gap"]["values"], 0.0)),
    }
    output = {"aggregate": aggregate, "checks": checks, "seeds": results}
    (args.out / "e23b_per_checkpoint.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps({"aggregate": aggregate, "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
