"""E1b: multiscale training with completely held-out 4-element classes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .e1 import collate, evaluate, fit_probe, paired_metrics, summarize_eval
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    TEST_CLASSES,
    TRAIN_CLASSES,
    VAL_CLASSES,
    balanced_examples,
    build_five_element_bank,
    build_four_element_bank,
    build_random_size_bank,
    five_element_examples,
    multiscale_balanced_examples,
    paired_examples,
    templates_from_poset,
)
from .tiny_model import TinyTransformer


def balanced_accuracy(result):
    groups = [
        (0, TRUE),
        (0, FALSE),
        (0, UNKNOWN),
        (1, TRUE),
        (1, FALSE),
    ]
    values = []
    for mode, label in groups:
        mask = (result["mode"] == mode) & (result["label"] == label)
        values.append(float((result["pred"][mask] == label).mean()) if mask.any() else float("nan"))
    return float(np.nanmean(values)), values


def train_one(seed, args, train_examples, val_examples, device, rng):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=16,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    best_state = None
    best_key = None
    stale = 0
    history = []
    started = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_examples))
        total_loss = 0.0
        seen = 0
        for offset in range(0, len(order), args.batch_size):
            batch = [train_examples[int(i)] for i in order[offset : offset + args.batch_size]]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            seen += len(batch)
        scheduler.step()
        val_result = evaluate(model, val_examples, device)
        val_bal, val_groups = balanced_accuracy(val_result)
        val_loss = float(
            -np.log(
                np.clip(
                    val_result["prob"][np.arange(len(val_examples)), val_result["label"]],
                    1e-9,
                    1.0,
                )
            ).mean()
        )
        val_acc = float((val_result["pred"] == val_result["label"]).mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, seen),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_balanced_acc": val_bal,
                "val_group_acc": val_groups,
            }
        )
        print(
            f"seed={seed} epoch={epoch} train_loss={total_loss / max(1, seen):.4f} "
            f"val_loss={val_loss:.4f} val_bal={val_bal:.4f}",
            flush=True,
        )
        key = (val_bal, -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, {
        "history": history,
        "best_val_balanced_acc": float(best_key[0]),
        "best_val_loss": float(-best_key[1]),
        "train_seconds": time.perf_counter() - started,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e1b"))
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
    ap.add_argument("--n5-train", type=int, default=2500)
    ap.add_argument("--n6-train", type=int, default=4000)
    ap.add_argument("--n5-val", type=int, default=400)
    ap.add_argument("--n6-val", type=int, default=600)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_started = time.perf_counter()

    if args.smoke:
        args.n5_train = 120
        args.n6_train = 150
        args.n5_val = 100
        args.n6_val = 120

    posets4 = enumerate_posets(4)
    bank4 = build_four_element_bank(posets4)
    bank4_train = [t for t in bank4 if t.iso_class not in TEST_CLASSES]
    bank4_val = [t for t in bank4 if t.iso_class in VAL_CLASSES]

    bank3 = []
    for p in enumerate_posets(3):
        bank3.extend(templates_from_poset(p))
    bank5_train, keys5_train = build_random_size_bank(
        np.random.default_rng(5100), 5, args.n5_train
    )
    bank6_train, keys6_train = build_random_size_bank(
        np.random.default_rng(6100), 6, args.n6_train
    )
    bank5_val, _ = build_random_size_bank(
        np.random.default_rng(5200), 5, args.n5_val, excluded_keys=keys5_train
    )
    bank6_val, _ = build_random_size_bank(
        np.random.default_rng(6200), 6, args.n6_val, excluded_keys=keys6_train
    )
    train_bank = bank3 + bank4_train + bank5_train + bank6_train
    val_bank = bank3 + bank4_val + bank5_val + bank6_val

    train_examples = multiscale_balanced_examples(
        train_bank, (3, 4, 5, 6), np.random.default_rng(11), 5000, 4500
    )
    val_examples = multiscale_balanced_examples(
        val_bank, (3, 4, 5, 6), np.random.default_rng(12), 400, 400
    )
    if args.smoke:
        train_examples = train_examples[:1000]
        val_examples = val_examples[:500]

    data_seconds = time.perf_counter() - data_started
    config = vars(args).copy()
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "train_size": len(train_examples),
            "val_size": len(val_examples),
            "train_bank_templates": len(train_bank),
            "val_bank_templates": len(val_bank),
            "data_seconds": data_seconds,
        }
    )
    (args.out / "e1b_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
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
        bank4, TEST_CLASSES, np.random.default_rng(21), 800, 800
    )
    probe_train_examples = balanced_examples(
        bank4, TRAIN_CLASSES, np.random.default_rng(22), 1500, 0
    )
    pairs = paired_examples(bank4, TEST_CLASSES, np.random.default_rng(23), 400)
    bank7, _ = build_random_size_bank(np.random.default_rng(7100), 7, args.n7_test)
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
        probe = fit_probe(probe_train_result, val_result, test_result)
        pair_result = paired_metrics(model, pairs, device)
        test7_result = evaluate(model, test7_examples, device)
        test_summary = summarize_eval(test_result)
        test7_summary = summarize_eval(test7_result)
        val_summary = summarize_eval(val_result)
        elapsed = time.perf_counter() - loop_started
        changed = pair_result["changed_fraction_closed_false"]
        correct_changed_share = (
            pair_result["unknown_to_false_fraction_closed_false"] / changed
            if changed and np.isfinite(changed)
            else float("nan")
        )
        report = {
            "seed": seed,
            "train": train_info,
            "val": val_summary,
            "test": test_summary,
            "test7": test7_summary,
            "paired": pair_result,
            "paired_unknown_to_false_share_of_changes": correct_changed_share,
            "probe": probe,
            "elapsed_seconds": elapsed,
        }
        report["prediction_checks"] = {
            "E1b-P1_val_balanced_gt_0.75": train_info["best_val_balanced_acc"] > 0.75,
            "E1b-P2_test_true_gt_0.60": test_summary["open_true_acc"] > 0.60,
            "E1b-P3_unknown_gap_and_false_plurality": bool(
                test_summary["true_unknown_gap"] >= 0.10
                and test_summary["unknown_error_false_share"] > 1 / 3
            ),
            "E1b-P4_pair_flip_and_direction": bool(
                changed >= 0.10 and correct_changed_share > 0.50
            ),
            "E1b-P5_probe_auc_gt_0.65": probe["test_auc"] > 0.65,
            "E1b-P6_test7_positive_gap": test7_summary["true_unknown_gap"] > 0.0,
            "E1b-P7_wrong_unknown_confident_gt_0.5": test_summary[
                "unknown_confidence_incorrect"
            ]
            > 0.5,
            "E1b-P8_under_300_seconds": elapsed < 300.0,
        }
        seeds_report.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e1b_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E1b-P1_val_balanced_gt_0.75"] >= 2
        and checks["E1b-P2_test_true_gt_0.60"] >= 2
        and checks["E1b-P3_unknown_gap_and_false_plurality"] >= 2
        and (checks["E1b-P4_pair_flip_and_direction"] >= 2 or checks["E1b-P5_probe_auc_gt_0.65"] >= 2)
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
        "mean_test7_true_unknown_gap": float(
            np.nanmean([seed["test7"]["true_unknown_gap"] for seed in seeds_report])
        ),
        "mean_probe_test_auc": float(np.nanmean([seed["probe"]["test_auc"] for seed in seeds_report])),
    }
    (args.out / "e1b_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
