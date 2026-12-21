"""E3: route-supervised auxiliary training for blocker-only false."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .e1 import collate, evaluate, summarize_eval
from .e1b import balanced_accuracy
from .e1d import false_kind_metrics
from .e1e import split_query_bank
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
    negative_balanced_examples,
)
from .tiny_model import TinyTransformer


class TinyTransformerAux(TinyTransformer):
    def __init__(self, *args, aux_classes: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_classifier = nn.Linear(kwargs.get("width", 128), aux_classes)

    def forward_with_aux(self, tokens, padding_mask):
        logits, hidden, pooled = super().forward(
            tokens, padding_mask, return_hidden=True
        )
        return logits, self.aux_classifier(pooled), hidden, pooled


def route_target(example):
    if example.mode != 0:
        return -100
    if example.open_label == TRUE:
        return 0
    if example.open_label == UNKNOWN:
        return 3
    if example.open_label == FALSE:
        return 1 if example.false_kind == "reverse_path" else 2
    raise ValueError(f"unexpected label {example.open_label}")


def random_route_targets(examples, seed):
    targets = [route_target(example) for example in examples]
    false_positions = [
        index
        for index, example in enumerate(examples)
        if example.mode == 0 and example.open_label == FALSE
    ]
    actual = [targets[index] for index in false_positions]
    split_probability = float(np.mean(np.array(actual) == 1))
    rng = np.random.default_rng(seed)
    for index in false_positions:
        targets[index] = 1 if rng.random() < split_probability else 2
    return targets


def collate_with_aux(examples, aux_targets, device):
    tokens, mask, labels = collate(examples, device)
    aux = torch.tensor(
        [aux_targets[index] for index in range(len(examples))],
        dtype=torch.long,
        device=device,
    )
    return tokens, mask, labels, aux


def train_one_aux(
    seed, args, train_examples, train_targets, val_examples, device, rng
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformerAux(
        vocab_size=16,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
        aux_classes=4,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    main_loss_fn = nn.CrossEntropyLoss()
    aux_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    best_state = None
    best_key = None
    stale = 0
    history = []
    started = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_examples))
        total_loss = 0.0
        total_main_loss = 0.0
        total_aux_loss = 0.0
        seen = 0
        for offset in range(0, len(order), args.batch_size):
            indices = [int(i) for i in order[offset : offset + args.batch_size]]
            batch = [train_examples[index] for index in indices]
            batch_targets = [train_targets[index] for index in indices]
            tokens, mask, labels, aux = collate_with_aux(batch, batch_targets, device)
            logits, aux_logits, _, _ = model.forward_with_aux(tokens, mask)
            main_loss = main_loss_fn(logits, labels)
            aux_loss = aux_loss_fn(aux_logits, aux)
            loss = main_loss + args.aux_weight * aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            total_main_loss += float(main_loss.detach()) * len(batch)
            total_aux_loss += float(aux_loss.detach()) * len(batch)
            seen += len(batch)
        scheduler.step()
        val_result = evaluate(model, val_examples, device)
        val_bal, val_groups = balanced_accuracy(val_result)
        val_loss = float(
            -np.log(
                np.clip(
                    val_result["prob"][
                        np.arange(len(val_examples)), val_result["label"]
                    ],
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
                "main_loss": total_main_loss / max(1, seen),
                "aux_loss": total_aux_loss / max(1, seen),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_balanced_acc": val_bal,
                "val_group_acc": val_groups,
            }
        )
        print(
            f"seed={seed} epoch={epoch} loss={total_loss / max(1, seen):.4f} "
            f"aux={total_aux_loss / max(1, seen):.4f} val_bal={val_bal:.4f}",
            flush=True,
        )
        key = (val_bal, -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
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


def evaluate_condition(model, test_examples, test7_examples, device):
    test_result = evaluate(model, test_examples, device)
    test7_result = evaluate(model, test7_examples, device)
    return {
        "test": summarize_eval(test_result),
        "test7": summarize_eval(test7_result),
        "false_kind": false_kind_metrics(test_result, test_examples),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e3"))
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
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--n5-posets", type=int, default=3000)
    ap.add_argument("--n6-posets", type=int, default=4000)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--train-open", type=int, default=5000)
    ap.add_argument("--train-closed", type=int, default=4500)
    ap.add_argument("--val-open", type=int, default=400)
    ap.add_argument("--val-closed", type=int, default=400)
    ap.add_argument("--test-per-label", type=int, default=700)
    ap.add_argument("--n7-per-label", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke:
        args.n5_posets = 120
        args.n6_posets = 160
        args.n7_test = 120
        args.train_open = 600
        args.train_closed = 540
        args.val_open = 120
        args.val_closed = 120
        args.test_per_label = 120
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
    bank7, _ = build_negative_random_bank(
        np.random.default_rng(7100), 7, args.n7_test, repeats=1
    )
    test7_examples = five_element_examples(
        bank7, np.random.default_rng(24), args.n7_per_label
    )

    treatment_targets = [route_target(example) for example in train_examples]
    treatment_counts = np.bincount(
        [target for target in treatment_targets if target >= 0], minlength=4
    ).tolist()
    config = vars(args).copy()
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "train_size": len(train_examples),
            "val_size": len(val_examples),
            "test_size": len(test_examples),
            "test7_size": len(test7_examples),
            "treatment_aux_counts": treatment_counts,
        }
    )
    (args.out / "e3_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, indent=2), flush=True)

    seeds_report = []
    for seed in args.seeds:
        control_targets = random_route_targets(
            train_examples, seed=10_000 + seed
        )
        conditions = {}
        for condition, targets in (
            ("treatment", treatment_targets),
            ("control", control_targets),
        ):
            started = time.perf_counter()
            model, train_info = train_one_aux(
                seed,
                args,
                train_examples,
                targets,
                val_examples,
                device,
                np.random.default_rng(100 + seed),
            )
            metrics = evaluate_condition(
                model, test_examples, test7_examples, device
            )
            metrics["train"] = train_info
            metrics["elapsed_seconds"] = time.perf_counter() - started
            conditions[condition] = metrics
            torch.save(
                model.state_dict(), args.out / f"model_{condition}_seed{seed}.pt"
            )
            print(json.dumps({condition: metrics}, indent=2), flush=True)

        treatment = conditions["treatment"]
        control = conditions["control"]
        deltas = {
            "blocker_false_acc": treatment["false_kind"]["blocker"]["accuracy"]
            - control["false_kind"]["blocker"]["accuracy"],
            "unknown_acc": treatment["test"]["open_unknown_acc"]
            - control["test"]["open_unknown_acc"],
            "unknown_false_error_share": control["test"][
                "unknown_error_false_share"
            ]
            - treatment["test"]["unknown_error_false_share"],
            "true_acc": treatment["test"]["open_true_acc"]
            - control["test"]["open_true_acc"],
            "reverse_false_acc": treatment["false_kind"]["reverse_path"]["accuracy"]
            - control["false_kind"]["reverse_path"]["accuracy"],
            "test7_unknown_acc": treatment["test7"]["open_unknown_acc"]
            - control["test7"]["open_unknown_acc"],
            "blocker_minus_reverse_gap_improvement": (
                treatment["false_kind"]["blocker_minus_reverse_accuracy"]
                - control["false_kind"]["blocker_minus_reverse_accuracy"]
            ),
        }
        report = {
            "seed": seed,
            "treatment": treatment,
            "control": control,
            "deltas": deltas,
            "prediction_checks": {
                "E3-P1_blocker_gain_ge_0.08": deltas["blocker_false_acc"]
                >= 0.08,
                "E3-P2_unknown_gain_ge_0.05": deltas["unknown_acc"] >= 0.05,
                "E3-P3_false_error_share_reduction_ge_0.08": deltas[
                    "unknown_false_error_share"
                ]
                >= 0.08,
                "E3-P4_true_and_reverse_retention": bool(
                    deltas["true_acc"] >= -0.02
                    and deltas["reverse_false_acc"] >= -0.03
                ),
                "E3-P5_test7_unknown_gain_ge_0.05": deltas[
                    "test7_unknown_acc"
                ]
                >= 0.05,
                "E3-P6_blocker_gap_improvement_ge_0.05": deltas[
                    "blocker_minus_reverse_gap_improvement"
                ]
                >= 0.05,
                "E3-P7_under_600_seconds": max(
                    treatment["elapsed_seconds"], control["elapsed_seconds"]
                )
                < 600.0,
            },
        }
        seeds_report.append(report)
        (args.out / "e3_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E3-P1_blocker_gain_ge_0.08"] >= 2
        and checks["E3-P4_true_and_reverse_retention"] >= 2
        and (
            checks["E3-P2_unknown_gain_ge_0.05"] >= 2
            or checks["E3-P3_false_error_share_reduction_ge_0.08"] >= 2
        )
        and checks["E3-P6_blocker_gap_improvement_ge_0.05"] >= 2
    )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_deltas": {
            key: float(np.mean([seed["deltas"][key] for seed in seeds_report]))
            for key in seeds_report[0]["deltas"]
        },
        "mean_treatment_test": {
            key: float(
                np.mean([seed["treatment"]["test"][key] for seed in seeds_report])
            )
            for key in (
                "open_true_acc",
                "open_false_acc",
                "open_unknown_acc",
                "true_unknown_gap",
            )
        },
        "mean_control_test": {
            key: float(
                np.mean([seed["control"]["test"][key] for seed in seeds_report])
            )
            for key in (
                "open_true_acc",
                "open_false_acc",
                "open_unknown_acc",
                "true_unknown_gap",
            )
        },
    }
    (args.out / "e3_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
