"""E1e: held-out query split with fixed three-cover/two-negative surfaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate, fit_probe, paired_metrics, summarize_eval
from .e1b import balanced_accuracy, train_one
from .e1d import false_kind_metrics
from .poset_data import FALSE, LABEL_NAMES, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    Template,
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
    negative_balanced_examples,
    paired_examples,
)


def query_group(template: Template) -> int:
    """Bind a query and all its negative variants to one split."""
    key = json.dumps(
        [template.n, template.facts_pos, template.query],
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % 5


def split_query_bank(bank: list[Template], n: int):
    """4 elements: 60/20/20 train/val/test. 5/6 elements: 80/20 train/val."""
    train, val, test = [], [], []
    for template in bank:
        group = query_group(template)
        if group == 0:
            if n == 4:
                test.append(template)
            else:
                val.append(template)
        elif group == 1:
            if n == 4:
                val.append(template)
            else:
                train.append(template)
        else:
            train.append(template)
    return train, val, test


def split_audit(bank: list[Template], name: str):
    group_keys = {}
    for template in bank:
        group = query_group(template)
        key = (template.n, template.facts_pos, template.query)
        group_keys.setdefault(key, set()).add(group)
    leaked = sum(len(groups) > 1 for groups in group_keys.values())
    return {
        "name": name,
        "templates": len(bank),
        "query_units": len(group_keys),
        "query_units_spanning_splits": int(leaked),
        "iso_classes": len({template.iso_class for template in bank}),
        "labels": dict(
            Counter(LABEL_NAMES[template.open_label] for template in bank)
        ),
        "false_kinds": dict(
            Counter(
                template.false_kind
                for template in bank
                if template.false_kind is not None
            )
        ),
    }


def dataset_audit(
    bank4_train,
    bank4_val,
    bank4_test,
    bank5_train,
    bank5_val,
    bank6_train,
    bank6_val,
    test_examples,
    pairs,
):
    lengths = Counter(len(example.tokens) for example in test_examples)
    fact_counts = Counter((len(example.tokens) - 7) // 4 for example in test_examples)
    test_groups = {query_group(template) for template in bank4_test}
    train_groups = {query_group(template) for template in bank4_train}
    val_groups = {query_group(template) for template in bank4_val}
    pair_unique = {
        (pair[0].n, pair[0].template_id, pair[0].posterior_true)
        for pair in pairs
    }
    return {
        "bank4_train": split_audit(bank4_train, "bank4_train"),
        "bank4_val": split_audit(bank4_val, "bank4_val"),
        "bank4_test": split_audit(bank4_test, "bank4_test"),
        "bank5_train": split_audit(bank5_train, "bank5_train"),
        "bank5_val": split_audit(bank5_val, "bank5_val"),
        "bank6_train": split_audit(bank6_train, "bank6_train"),
        "bank6_val": split_audit(bank6_val, "bank6_val"),
        "bank4_groups": {
            "train": sorted(train_groups),
            "val": sorted(val_groups),
            "test": sorted(test_groups),
        },
        "test_iso_classes": sorted({example.iso_class for example in test_examples}),
        "test_token_lengths": {str(key): value for key, value in sorted(lengths.items())},
        "test_fact_counts": {str(key): value for key, value in sorted(fact_counts.items())},
        "pair_count": len(pairs),
        "pair_unique_templates": len(pair_unique),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e1e"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--n5-posets", type=int, default=3000)
    ap.add_argument("--n6-posets", type=int, default=4000)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--train-open", type=int, default=5000)
    ap.add_argument("--train-closed", type=int, default=4500)
    ap.add_argument("--val-open", type=int, default=400)
    ap.add_argument("--val-closed", type=int, default=400)
    ap.add_argument("--test-per-label", type=int, default=700)
    ap.add_argument("--probe-train-per-label", type=int, default=1500)
    ap.add_argument("--probe-val-per-label", type=int, default=600)
    ap.add_argument("--paired-per-label", type=int, default=400)
    ap.add_argument("--n7-per-label", type=int, default=500)
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    if args.smoke:
        args.n5_posets = 120
        args.n6_posets = 160
        args.n7_test = 120
        args.train_open = 600
        args.train_closed = 540
        args.val_open = 120
        args.val_closed = 120
        args.test_per_label = 120
        args.probe_train_per_label = 240
        args.probe_val_per_label = 120
        args.paired_per_label = 60
        args.n7_per_label = 60
        args.epochs = min(args.epochs, 2)

    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    bank5, _ = build_negative_random_bank(
        np.random.default_rng(5100), 5, args.n5_posets, repeats=3
    )
    bank6, _ = build_negative_random_bank(
        np.random.default_rng(6100), 6, args.n6_posets, repeats=3
    )
    bank4_train, bank4_val, bank4_test = split_query_bank(bank4, 4)
    bank5_train, bank5_val, _ = split_query_bank(bank5, 5)
    bank6_train, bank6_val, _ = split_query_bank(bank6, 6)
    train_bank = bank4_train + bank5_train + bank6_train
    val_bank = bank4_val + bank5_val + bank6_val

    data_rng = np.random.default_rng(11)
    train_examples = negative_balanced_examples(
        train_bank, (4, 5, 6), data_rng, args.train_open, args.train_closed
    )
    val_examples = negative_balanced_examples(
        val_bank, (4, 5, 6), data_rng, args.val_open, args.val_closed
    )
    all_classes = tuple(range(16))
    test_examples = balanced_examples(
        bank4_test,
        all_classes,
        np.random.default_rng(21),
        args.test_per_label,
        args.test_per_label,
    )
    probe_train_examples = balanced_examples(
        bank4_train,
        all_classes,
        np.random.default_rng(22),
        args.probe_train_per_label,
        0,
    )
    probe_val_examples = balanced_examples(
        bank4_val,
        all_classes,
        np.random.default_rng(25),
        args.probe_val_per_label,
        0,
    )
    pairs = paired_examples(
        bank4_test,
        all_classes,
        np.random.default_rng(23),
        args.paired_per_label,
    )
    bank7, _ = build_negative_random_bank(
        np.random.default_rng(7100), 7, args.n7_test, repeats=1
    )
    test7_examples = five_element_examples(
        bank7, np.random.default_rng(24), args.n7_per_label
    )

    audit = dataset_audit(
        bank4_train,
        bank4_val,
        bank4_test,
        bank5_train,
        bank5_val,
        bank6_train,
        bank6_val,
        test_examples,
        pairs,
    )
    config = vars(args).copy()
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "train_size": len(train_examples),
            "val_size": len(val_examples),
            "test_size": len(test_examples),
            "probe_train_size": len(probe_train_examples),
            "probe_val_size": len(probe_val_examples),
            "pair_count": len(pairs),
            "test7_size": len(test7_examples),
            "data_seconds": time.perf_counter() - started,
            "split_rule": (
                "4 elements: hash(n, covers, query) mod 5 -> 0 test, 1 val, "
                "2/3/4 train; 5/6 elements: 0 val, 1/2/3/4 train"
            ),
            "audit": audit,
        }
    )
    (args.out / "e1e_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, indent=2), flush=True)
    if args.data_only:
        return

    if args.smoke:
        model, info = train_one(
            0, args, train_examples, val_examples, device, np.random.default_rng(100)
        )
        result = evaluate(model, val_examples, device, collect_hidden=True)
        print(
            json.dumps(
                {
                    "train": info,
                    "val": summarize_eval(result),
                    "val_balanced": balanced_accuracy(result),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    seeds_report = []
    for seed in args.seeds:
        loop_started = time.perf_counter()
        model, train_info = train_one(
            seed,
            args,
            train_examples,
            val_examples,
            device,
            np.random.default_rng(100 + seed),
        )
        val_result = evaluate(model, val_examples, device, collect_hidden=True)
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        probe_train_result = evaluate(
            model, probe_train_examples, device, collect_hidden=True
        )
        probe_val_result = evaluate(
            model, probe_val_examples, device, collect_hidden=True
        )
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
            "E1e-P1_val_balanced_gt_0.75": train_info["best_val_balanced_acc"]
            > 0.75,
            "E1e-P2_test_true_gt_0.80": test_summary["open_true_acc"] > 0.80,
            "E1e-P3_unknown_gap_ge_0.20": test_summary["true_unknown_gap"] >= 0.20,
            "E1e-P4_unknown_false_plurality": test_summary["unknown_error_false_share"]
            > 1 / 3,
            "E1e-P5_blocker_harder_than_reverse": false_kind[
                "blocker_minus_reverse_accuracy"
            ]
            <= -0.10,
            "E1e-P6_pair_flip_and_direction": bool(
                changed >= 0.20 and correct_changed_share > 0.50
            ),
            "E1e-P7_probe_auc_gt_0.70": probe["test_auc"] > 0.70,
            "E1e-P8_test7_positive_gap": test7_summary["true_unknown_gap"] > 0.0,
            "E1e-P9_wrong_unknown_confident_gt_0.5": test_summary[
                "unknown_confidence_incorrect"
            ]
            > 0.5,
        }
        seeds_report.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e1e_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E1e-P1_val_balanced_gt_0.75"] >= 2
        and checks["E1e-P2_test_true_gt_0.80"] >= 2
        and checks["E1e-P3_unknown_gap_ge_0.20"] >= 2
        and checks["E1e-P4_unknown_false_plurality"] >= 2
        and (
            checks["E1e-P5_blocker_harder_than_reverse"] >= 2
            or checks["E1e-P6_pair_flip_and_direction"] >= 2
        )
        and checks["E1e-P7_probe_auc_gt_0.70"] >= 2
    )
    metric_keys = (
        "open_true_acc",
        "open_false_acc",
        "open_unknown_acc",
        "true_unknown_gap",
        "overall_acc",
    )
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
                np.nanmean(
                    [
                        seed["false_kind"]["reverse_path"]["accuracy"]
                        for seed in seeds_report
                    ]
                )
            ),
            "blocker_acc": float(
                np.nanmean(
                    [seed["false_kind"]["blocker"]["accuracy"] for seed in seeds_report]
                )
            ),
        },
        "mean_test7_true_unknown_gap": float(
            np.nanmean([seed["test7"]["true_unknown_gap"] for seed in seeds_report])
        ),
        "mean_probe_test_auc": float(
            np.nanmean([seed["probe"]["test_auc"] for seed in seeds_report])
        ),
    }
    (args.out / "e1e_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
