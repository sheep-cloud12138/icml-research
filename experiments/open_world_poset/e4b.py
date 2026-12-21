"""E4b: matched causal negative-fact swaps on held-out larger queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate
from .e1e import split_query_bank
from .e4 import (
    ExampleView,
    build_triplets,
    make_triplet_examples,
    swap_stats,
)
from .poset_data import FALSE, TRUE
from .seq_data import build_negative_random_bank
from .tiny_model import TinyTransformer


def build_size_triplets(n: int, n_posets: int, cap: int):
    seed = 5100 if n == 5 else 6100
    bank, _ = build_negative_random_bank(
        np.random.default_rng(seed), n, n_posets, repeats=3
    )
    _, heldout, _ = split_query_bank(bank, n)
    return heldout, build_triplets(heldout, max_per_kind=cap, seed=7300 + n)


def collect_predictions(model, triplets, device, seed):
    rng = np.random.default_rng(9000 + seed)
    output = {}
    for kind, records in triplets.items():
        examples = []
        for triplet in records:
            tokens, labels, metadata = make_triplet_examples(
                triplet, rng, triplet[0].n
            )
            for token_list, label, meta in zip(tokens, labels, metadata):
                examples.append(
                    ExampleView(
                        token_list,
                        label,
                        meta["n"],
                        meta["iso_class"],
                        meta["false_kind"],
                    )
                )
        result = evaluate(model, examples, device)
        n = len(records)
        output[kind] = {
            "base_pred": result["pred"][0 : 3 * n : 3],
            "flip_pred": result["pred"][1 : 3 * n : 3],
            "control_pred": result["pred"][2 : 3 * n : 3],
            "base_label": result["label"][0 : 3 * n : 3],
            "flip_label": result["label"][1 : 3 * n : 3],
        }
    return output


def opposite_share(pred, target, base):
    errors = pred != target
    if not errors.any():
        return float("nan")
    return float(((pred != base) & errors)[errors].mean())


def summarized(raw, kind):
    base_pred = raw["base_pred"]
    flip_pred = raw["flip_pred"]
    control_pred = raw["control_pred"]
    base_label = raw["base_label"]
    flip_label = raw["flip_label"]
    stats = swap_stats(base_pred, flip_pred, control_pred, base_label, flip_label)
    stats["base_false_rate"] = float((base_pred == FALSE).mean())
    stats["flip_false_rate"] = float((flip_pred == FALSE).mean())
    stats["control_false_rate"] = float((control_pred == FALSE).mean())
    stats["base_true_rate"] = float((base_pred == TRUE).mean())
    stats["flip_true_rate"] = float((flip_pred == TRUE).mean())
    stats["control_true_rate"] = float((control_pred == TRUE).mean())
    stats["flip_error_opposite_share"] = opposite_share(
        flip_pred, flip_label, base_label
    )
    if kind == "unknown":
        stats["flip_false_share"] = float((flip_pred == FALSE).mean())
        stats["flip_true_share"] = float((flip_pred == TRUE).mean())
    return stats


def concatenate_raw(raw_by_size):
    output = {}
    for kind in ("blocker", "unknown"):
        output[kind] = {
            key: np.concatenate([raw[kind][key] for raw in raw_by_size.values()])
            for key in ("base_pred", "flip_pred", "control_pred", "base_label", "flip_label")
        }
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e4b"))
    ap.add_argument("--e1e-dir", type=Path, default=Path("research/results/e1e_pilot"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--cap-per-kind", type=int, default=500)
    ap.add_argument("--n5-posets", type=int, default=3000)
    ap.add_argument("--n6-posets", type=int, default=4000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    triplets = {
        5: build_size_triplets(5, args.n5_posets, args.cap_per_kind),
        6: build_size_triplets(6, args.n6_posets, args.cap_per_kind),
    }
    counts = {
        str(n): {
            "heldout_templates": len(heldout),
            "triplets": {kind: len(records) for kind, records in bank.items()},
        }
        for n, (heldout, bank) in triplets.items()
    }
    print(json.dumps({"counts": counts}, indent=2), flush=True)
    if any(
        len(records) < 50
        for _, bank in triplets.values()
        for records in bank.values()
    ):
        raise ValueError("E4b has fewer than 50 triplets for at least one cell")

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["e1e_dir"] = str(config["e1e_dir"])
    config["counts"] = counts
    (args.out / "e4b_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    seeds_report = []
    for seed in args.seeds:
        model = TinyTransformer(
            vocab_size=16,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
            ff_width=args.ff_width,
            dropout=args.dropout,
        ).to(device)
        model.load_state_dict(
            torch.load(args.e1e_dir / f"model_seed{seed}.pt", map_location=device)
        )
        model.eval()

        raw_by_size = {}
        per_size = {}
        for n, (_, bank) in triplets.items():
            raw = collect_predictions(model, bank, device, seed)
            raw_by_size[n] = raw
            per_size[str(n)] = {
                kind: summarized(raw[kind], kind) for kind in ("blocker", "unknown")
            }
            np.savez(
                args.out / f"e4b_raw_seed{seed}_n{n}.npz",
                **{
                    f"{kind}_{key}": value
                    for kind, record in raw.items()
                    for key, value in record.items()
                },
            )

        pooled_raw = concatenate_raw(raw_by_size)
        pooled = {
            kind: summarized(pooled_raw[kind], kind)
            for kind in ("blocker", "unknown")
        }
        checks = {
            "E4b-P2_blocker_flip_loss_ge_0.10": bool(
                pooled["blocker"]["base_accuracy"]
                - pooled["blocker"]["flip_accuracy"]
                >= 0.10
            ),
            "E4b-P3_unknown_flip_loss_ge_0.10": bool(
                pooled["unknown"]["base_accuracy"]
                - pooled["unknown"]["flip_accuracy"]
                >= 0.10
            ),
            "E4b-P4_change_gap_ge_0.10": bool(max(
                pooled["blocker"]["critical_minus_control_change"],
                pooled["unknown"]["critical_minus_control_change"],
            )
            >= 0.10),
            "E4b-P5_flip_errors_preserve_base": bool(
                np.nanmean(
                    [
                        pooled["blocker"]["flip_error_preserves_base"],
                        pooled["unknown"]["flip_error_preserves_base"],
                    ]
                )
                > 0.50
            ),
        }
        report = {
            "seed": seed,
            "per_size": per_size,
            "pooled": pooled,
            "prediction_checks": checks,
        }
        seeds_report.append(report)
        (args.out / "e4b_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks_by_seed = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    p1 = all(
        counts[str(n)]["triplets"][kind] >= 100
        for n in (5, 6)
        for kind in ("blocker", "unknown")
    )
    passed = (
        p1
        and (
            checks_by_seed["E4b-P2_blocker_flip_loss_ge_0.10"] >= 2
            or checks_by_seed["E4b-P3_unknown_flip_loss_ge_0.10"] >= 2
        )
        and checks_by_seed["E4b-P4_change_gap_ge_0.10"] >= 2
    )
    aggregate = {
        "counts": counts,
        "checks_passed_out_of_seeds": checks_by_seed,
        "n_seeds": len(seeds_report),
        "P1_minimum_100_per_cell": p1,
        "pass": bool(passed),
        "mean_pooled": {
            kind: {
                key: float(np.mean([seed["pooled"][kind][key] for seed in seeds_report]))
                for key in (
                    "base_accuracy",
                    "flip_accuracy",
                    "control_accuracy",
                    "flip_change_rate",
                    "control_change_rate",
                    "critical_minus_control_change",
                    "flip_error_preserves_base",
                )
            }
            for kind in ("blocker", "unknown")
        },
    }
    (args.out / "e4b_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
