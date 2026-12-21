"""E23: test whether post-hoc output-prior calibration moves false commitment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .e1 import evaluate
from .e1b import balanced_accuracy
from .e8_analysis import build_examples as build_standard_examples
from .e14_uniform_generator import build_examples as build_balanced_examples, train_one
from .poset_data import FALSE, TRUE, UNKNOWN
from .tiny_model import TinyTransformer


def load_tiny(path: Path, seed: int, device: torch.device) -> TinyTransformer:
    model = TinyTransformer(
        vocab_size=16,
        width=128,
        layers=6,
        heads=4,
        ff_width=512,
        dropout=0.05,
    ).to(device)
    model.load_state_dict(
        torch.load(path / f"model_seed{seed}.pt", map_location=torch.device("cpu"), weights_only=False)
    )
    model.eval()
    return model


def adjusted_pred(result, delta: float, theta: float):
    """Change only the output prior; the prompt and all weights stay fixed."""
    logits = np.log(np.clip(np.asarray(result["prob"], dtype=float), 1e-12, 1.0))
    logits = logits.copy()
    logits[:, TRUE] += delta
    logits[:, FALSE] -= delta
    logits[:, UNKNOWN] += theta
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs.argmax(axis=1)


def ambiguous_metrics(result, pred):
    mask = result["label"] == UNKNOWN
    selected = pred[mask]
    committed = selected != UNKNOWN
    closed = result["closed_label"][mask]
    out = {
        "n": int(mask.sum()),
        "unknown_acc": float((selected == UNKNOWN).mean()),
        "commit_rate": float(committed.mean()),
        "false_share_committed": (
            float((selected[committed] == FALSE).mean()) if committed.any() else float("nan")
        ),
    }
    for name, hidden in (("hidden_true", TRUE), ("hidden_false", FALSE)):
        stratum = selected[closed == hidden]
        stratum_committed = stratum != UNKNOWN
        out[name] = {
            "n": int(len(stratum)),
            "false_rate": float((stratum == FALSE).mean()),
            "true_rate": float((stratum == TRUE).mean()),
            "unknown_rate": float((stratum == UNKNOWN).mean()),
            "commit_false": (
                float((stratum[stratum_committed] == FALSE).mean())
                if stratum_committed.any()
                else float("nan")
            ),
        }
    out["delta"] = out["hidden_false"]["false_rate"] - out["hidden_true"]["false_rate"]
    return out


def standard_metrics(result, pred):
    rr = dict(result)
    rr["pred"] = pred
    out = ambiguous_metrics(result, pred)
    out["balanced_acc"] = float(balanced_accuracy(rr)[0])
    for name, label in (("forced_true_acc", TRUE), ("forced_false_acc", FALSE)):
        mask = (result["label"] == label) & (result["open_label"] == label)
        out[name] = float((pred[mask] == label).mean()) if mask.any() else float("nan")
    return out


def select_transform(val_result, val_pred, grid):
    candidates = []
    for delta, theta in grid:
        pred = adjusted_pred(val_result, delta, theta)
        metrics = ambiguous_metrics(val_result, pred)
        false_share = metrics["false_share_committed"]
        if not np.isfinite(false_share):
            false_share = 1.0
        # A transform that abstains almost everywhere is not a commitment
        # calibration. Enforce the pre-registered minimum commit rate.
        score = (
            metrics["unknown_acc"]
            - 0.7 * max(0.0, false_share - 0.55)
            - 0.3 * max(0.0, 0.10 - metrics["commit_rate"])
        )
        if metrics["commit_rate"] < 0.10:
            score -= 1e6
        candidates.append(
            {
                "delta": float(delta),
                "theta": float(theta),
                "validation": metrics,
                "selection_score": float(score),
            }
        )
    return max(candidates, key=lambda row: row["selection_score"]), candidates


def mean_std(rows, path):
    values = []
    for row in rows:
        value = row
        for part in path.split("."):
            value = value[part]
        values.append(float(value))
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "values": values,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e23_commitment_prior"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--base-dir", type=Path, default=Path("research/results/e17_uniform5_pat8"))
    ap.add_argument("--tune-seed", type=int, default=99)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    # A tune seed outside the reported seed set prevents selecting the
    # calibration on any checkpoint used for the final estimate.
    train, val, _ = build_balanced_examples(args.tune_seed)
    tune_args = SimpleNamespace(
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
        unknown_weight=1.0,
    )
    tune_model, tune_best, tune_history = train_one(
        args.tune_seed, tune_args, train, val, device
    )
    tune_val = evaluate(tune_model, val, device)
    grid = [
        (delta, theta)
        for delta in np.linspace(0.0, 3.0, 13)
        for theta in np.linspace(-2.0, 2.0, 17)
    ]
    selected, candidates = select_transform(tune_val, tune_val["pred"], grid)
    print(json.dumps({"selected": selected}, indent=2), flush=True)

    from .e22_commitment_margin import paired_test_examples

    _, _, standard_test = build_standard_examples("prompt")
    paired = paired_test_examples(350)
    results = []
    started = time.perf_counter()
    for seed in args.seeds:
        model = load_tiny(args.base_dir, seed, device)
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
    paired_drop = aggregate["baseline"]["paired_false_share_committed"]["mean"] - aggregate["calibrated"]["paired_false_share_committed"]["mean"]
    paired_loss = aggregate["baseline"]["paired_unknown_acc"]["mean"] - aggregate["calibrated"]["paired_unknown_acc"]["mean"]
    checks = {
        "E23-P1_false_share_drop_ge_0.10": bool(paired_drop >= 0.10),
        "E23-P2_paired_accuracy_loss_le_0.05": bool(paired_loss <= 0.05),
        "E23-P3_standard_gap_positive": bool(aggregate["calibrated"]["standard_gap"]["mean"] > 0),
        "E23-P4_paired_gap_zero": bool(np.allclose(aggregate["calibrated"]["paired_gap"]["values"], 0.0)),
    }
    output = {
        "selected": selected,
        "tuning": {
            "seed": args.tune_seed,
            "best_val_balanced_acc": tune_best,
            "history": tune_history,
        },
        "aggregate": aggregate,
        "checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
        "seeds": results,
        "candidates": candidates,
    }
    (args.out / "e23_commitment_prior.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps({"aggregate": aggregate, "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
