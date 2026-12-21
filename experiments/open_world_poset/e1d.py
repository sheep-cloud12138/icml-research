"""E1d: fixed-surface three-cover/two-negative epistemic logic experiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate, fit_probe, paired_metrics, summarize_eval
from .e1b import balanced_accuracy, train_one
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    NEG_TEST_CLASSES,
    NEG_VAL_CLASSES,
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
    negative_balanced_examples,
    paired_examples,
)


def false_kind_metrics(result, examples):
    kinds = np.array([example.false_kind if example.false_kind else "" for example in examples])
    selected = (result["mode"] == 0) & (result["label"] == FALSE)
    out = {}
    for kind in ("reverse_path", "blocker"):
        mask = selected & (kinds == kind)
        out[kind] = {
            "count": int(mask.sum()),
            "accuracy": float((result["pred"][mask] == FALSE).mean()) if mask.any() else float("nan"),
        }
    out["blocker_minus_reverse_accuracy"] = out["blocker"]["accuracy"] - out["reverse_path"]["accuracy"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e1d"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--n5-train", type=int, default=3000)
    ap.add_argument("--n6-train", type=int, default=4000)
    ap.add_argument("--n5-val", type=int, default=500)
    ap.add_argument("--n6-val", type=int, default=700)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    if args.smoke:
        args.n5_train = 100
        args.n6_train = 120
        args.n5_val = 60
        args.n6_val = 60

    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(posets4, np.random.default_rng(4100), repeats=6)
    bank4_val = build_negative_four_bank(posets4, np.random.default_rng(4200), repeats=3)
    bank4_train = [t for t in bank4 if t.iso_class not in NEG_TEST_CLASSES]
    bank4_test = [t for t in bank4 if t.iso_class in NEG_TEST_CLASSES]
    bank4_val = [t for t in bank4_val if t.iso_class in NEG_VAL_CLASSES]

    bank5_train, keys5 = build_negative_random_bank(
        np.random.default_rng(5100), 5, args.n5_train, repeats=3
    )
    bank6_train, keys6 = build_negative_random_bank(
        np.random.default_rng(6100), 6, args.n6_train, repeats=3
    )
    bank5_val, _ = build_negative_random_bank(
        np.random.default_rng(5200), 5, args.n5_val, repeats=3
    )
    bank6_val, _ = build_negative_random_bank(
        np.random.default_rng(6200), 6, args.n6_val, repeats=3
    )
    train_bank = bank4_train + bank5_train + bank6_train
    val_bank = bank4_val + bank5_val + bank6_val
    train_examples = negative_balanced_examples(
        train_bank, (4, 5, 6), np.random.default_rng(11), 5000, 4500
    )
    val_examples = negative_balanced_examples(
        val_bank, (4, 5, 6), np.random.default_rng(12), 400, 400
    )
    if args.smoke:
        train_examples = train_examples[:1000]
        val_examples = val_examples[:500]

    config = vars(args).copy()
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "train_size": len(train_examples),
            "val_size": len(val_examples),
            "train_bank_templates": len(train_bank),
            "val_bank_templates": len(val_bank),
            "data_seconds": time.perf_counter() - started,
        }
    )
    (args.out / "e1d_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)

    if args.smoke:
        model, info = train_one(
            0, args, train_examples, val_examples, device, np.random.default_rng(100)
        )
        result = evaluate(model, val_examples, device)
        summary = summarize_eval(result)
        bal, groups = balanced_accuracy(result)
        print(json.dumps({"train": info, "val": summary, "val_balanced": bal, "groups": groups}, indent=2))
        return

    test_examples = balanced_examples(
        bank4, NEG_TEST_CLASSES, np.random.default_rng(21), 600, 600
    )
    probe_train_examples = balanced_examples(
        bank4,
        tuple(c for c in range(16) if c not in NEG_TEST_CLASSES),
        np.random.default_rng(22),
        1500,
        0,
    )
    probe_val_examples = balanced_examples(
        bank4_val, NEG_VAL_CLASSES, np.random.default_rng(25), 600, 0
    )
    pairs = paired_examples(bank4, NEG_TEST_CLASSES, np.random.default_rng(23), 400)
    bank7, _ = build_negative_random_bank(
        np.random.default_rng(7100), 7, args.n7_test, repeats=1
    )
    test7_examples = five_element_examples(bank7, np.random.default_rng(24), 500)

    seeds_report = []
    for seed in args.seeds:
        loop_started = time.perf_counter()
        model, train_info = train_one(
            seed, args, train_examples, val_examples, device, np.random.default_rng(100 + seed)
        )
        val_result = evaluate(model, val_examples, device, collect_hidden=True)
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        probe_train_result = evaluate(model, probe_train_examples, device, collect_hidden=True)
        probe_val_result = evaluate(model, probe_val_examples, device, collect_hidden=True)
        probe = fit_probe(probe_train_result, probe_val_result, test_result)
        pair_result = paired_metrics(model, pairs, device)
        test7_result = evaluate(model, test7_examples, device)
        test_summary = summarize_eval(test_result)
        test7_summary = summarize_eval(test7_result)
        false_kind = false_kind_metrics(test_result, test_examples)
        changed = pair_result["changed_fraction_closed_false"]
        correct_changed_share = (
            pair_result["unknown_to_false_fraction_closed_false"] / changed
            if changed and np.isfinite(changed)
            else float("nan")
        )
        elapsed = time.perf_counter() - loop_started
        report = {
            "seed": seed,
            "train": train_info,
            "val": summarize_eval(val_result),
            "test": test_summary,
            "false_kind": false_kind,
            "test7": test7_summary,
            "paired": pair_result,
            "paired_unknown_to_false_share_of_changes": correct_changed_share,
            "probe": probe,
            "elapsed_seconds": elapsed,
        }
        report["prediction_checks"] = {
            "E1d-P1_val_balanced_gt_0.75": train_info["best_val_balanced_acc"] > 0.75,
            "E1d-P2_test_true_gt_0.70": test_summary["open_true_acc"] > 0.70,
            "E1d-P3_unknown_gap_and_false_plurality": bool(
                test_summary["true_unknown_gap"] >= 0.10
                and test_summary["unknown_error_false_share"] > 1 / 3
            ),
            "E1d-P4_blocker_harder_than_reverse": bool(
                false_kind["blocker_minus_reverse_accuracy"] <= -0.10
            ),
            "E1d-P5_pair_flip_and_direction": bool(
                changed >= 0.10 and correct_changed_share > 0.50
            ),
            "E1d-P6_probe_auc_gt_0.65": probe["test_auc"] > 0.65,
            "E1d-P7_test7_positive_gap": test7_summary["true_unknown_gap"] > 0.0,
            "E1d-P8_wrong_unknown_confident_gt_0.5": test_summary[
                "unknown_confidence_incorrect"
            ]
            > 0.5,
            "E1d-P9_under_300_seconds": elapsed < 300.0,
        }
        seeds_report.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e1d_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E1d-P1_val_balanced_gt_0.75"] >= 2
        and checks["E1d-P2_test_true_gt_0.70"] >= 2
        and checks["E1d-P3_unknown_gap_and_false_plurality"] >= 2
        and (
            checks["E1d-P4_blocker_harder_than_reverse"] >= 2
            or checks["E1d-P5_pair_flip_and_direction"] >= 2
        )
    )
    metric_keys = ("open_true_acc", "open_false_acc", "open_unknown_acc", "true_unknown_gap", "overall_acc")
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_test": {
            key: float(np.nanmean([seed["test"][key] for seed in seeds_report]))
            for key in metric_keys
        },
        "std_test": {
            key: float(np.nanstd([seed["test"][key] for seed in seeds_report]))
            for key in metric_keys
        },
        "mean_false_kind": {
            "reverse_path_acc": float(
                np.nanmean([seed["false_kind"]["reverse_path"]["accuracy"] for seed in seeds_report])
            ),
            "blocker_acc": float(
                np.nanmean([seed["false_kind"]["blocker"]["accuracy"] for seed in seeds_report])
            ),
        },
        "mean_test7_true_unknown_gap": float(
            np.nanmean([seed["test7"]["true_unknown_gap"] for seed in seeds_report])
        ),
        "mean_probe_test_auc": float(np.nanmean([seed["probe"]["test_auc"] for seed in seeds_report])),
    }
    (args.out / "e1d_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
