"""E7: held-out probe-logit calibration for open-world ambiguity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1 import collate, evaluate, summarize_eval
from .e1e import split_query_bank
from .e2 import fit_ambiguity_direction
from .poset_data import FALSE, LABEL_NAMES, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
)
from .tiny_model import TinyTransformer


@torch.no_grad()
def collect_logits(model, examples, device):
    logits_out = []
    for start in range(0, len(examples), 512):
        batch = examples[start : start + 512]
        tokens, mask, _ = collate(batch, device)
        logits = model(tokens, mask)
        logits_out.append(logits.cpu())
    return torch.cat(logits_out).numpy()


def open_logits(result, logits):
    return logits[result["mode"] == 0]


def adjusted_probabilities(logits, delta):
    shifted = logits.copy()
    shifted[:, UNKNOWN] += delta
    shifted = shifted - shifted.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def accuracy(pred, label):
    return float((pred == label).mean()) if len(label) else float("nan")


def class_recall(pred, label, cls):
    selected = label == cls
    return float((pred[selected] == cls).mean()) if selected.any() else float("nan")


def brier(prob, label):
    onehot = np.eye(3)[label]
    return float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))


def ece(prob, label, n_bins=15):
    confidence = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    correct = (pred == label).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            total += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(total)


def transition_table(base_pred, corrected_pred, label):
    output = {}
    for source in (TRUE, FALSE, UNKNOWN):
        selected = label == source
        for target in (TRUE, FALSE, UNKNOWN):
            output[f"{LABEL_NAMES[source]}->{LABEL_NAMES[target]}"] = (
                float((corrected_pred[selected] == target).mean())
                if selected.any()
                else float("nan")
            )
    return output


def condition_report(logits, result, delta):
    prob = adjusted_probabilities(logits, delta)
    pred = prob.argmax(axis=1)
    label = result["label"]
    summary = summarize_eval(
        {
            "pred": pred,
            "prob": prob,
            "label": label,
            "mode": result["mode"],
            "open_label": result["open_label"],
            "closed_label": result["closed_label"],
            "posterior": result["posterior"],
            "iso_class": result["iso_class"],
        }
    )
    summary["brier"] = brier(prob, label)
    summary["ece"] = ece(prob, label)
    summary["pred"] = pred
    return summary


def tune_unknown_shift(logits, label):
    grid = np.linspace(-4.0, 4.0, 161)
    scored = []
    for delta in grid:
        prob = adjusted_probabilities(logits, delta)
        pred = prob.argmax(axis=1)
        scored.append((accuracy(pred, label), -abs(float(delta)), float(delta)))
    return max(scored)[2]


def tune_constrained_shift(logits, direction_scores, label, true_budget):
    base_true = class_recall(logits.argmax(axis=1), label, TRUE)
    grid = np.linspace(0.0, 4.0, 161)
    candidates = []
    for coefficient in grid:
        adjusted = logits.copy()
        adjusted[:, UNKNOWN] += coefficient * direction_scores
        pred = adjusted.argmax(axis=1)
        true_recall = class_recall(pred, label, TRUE)
        if true_recall >= base_true - true_budget:
            candidates.append(
                (
                    class_recall(pred, label, UNKNOWN),
                    -float(coefficient),
                    float(coefficient),
                )
            )
    return max(candidates)[2] if candidates else 0.0


def tune_temperature(logits, label):
    grid = np.linspace(0.25, 5.0, 191)
    best = None
    for temperature in grid:
        scaled = logits / temperature
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        prob = np.exp(shifted)
        prob = prob / prob.sum(axis=1, keepdims=True)
        nll = float(-np.log(np.clip(prob[np.arange(len(label)), label], 1e-12, 1.0)).mean())
        if best is None or nll < best[0]:
            best = (nll, float(temperature))
    return best[1]


def true_matched_prior_shift(prior_logits, probe_logits, label):
    target_true = class_recall(
        (probe_logits.argmax(axis=1)), label, TRUE
    )
    grid = np.linspace(-4.0, 4.0, 161)
    candidates = []
    for delta in grid:
        pred = adjusted_probabilities(prior_logits, delta).argmax(axis=1)
        candidates.append(
            (
                abs(class_recall(pred, label, TRUE) - target_true),
                accuracy(pred, label),
                float(delta),
            )
        )
    return min(candidates)[2]


def false_kind_conversion(base_pred, corrected_pred, examples, kind):
    selected = np.array(
        [
            example.false_kind == kind and example.mode == 0 and example.open_label == FALSE
            for example in examples
        ]
    )
    selected &= base_pred == FALSE
    return float((corrected_pred[selected] == UNKNOWN).mean()) if selected.any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e7"))
    ap.add_argument("--e1e-dir", type=Path, default=Path("research/results/e1e_pilot"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--test-per-label", type=int, default=700)
    ap.add_argument("--probe-train-per-label", type=int, default=1500)
    ap.add_argument("--probe-val-per-label", type=int, default=600)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--n7-per-label", type=int, default=500)
    ap.add_argument("--selection", choices=("accuracy", "constrained"), default="accuracy")
    ap.add_argument("--true-budget", type=float, default=0.03)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    bank4_train, bank4_val, bank4_test = split_query_bank(bank4, 4)
    all_classes = tuple(range(16))
    probe_train_examples = balanced_examples(
        bank4_train, all_classes, np.random.default_rng(22), args.probe_train_per_label, 0
    )
    probe_val_examples = balanced_examples(
        bank4_val, all_classes, np.random.default_rng(25), args.probe_val_per_label, 0
    )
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

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["e1e_dir"] = str(config["e1e_dir"])
    config.update(
        {
            "device": str(device),
            "probe_train_size": len(probe_train_examples),
            "probe_val_size": len(probe_val_examples),
            "test_size": len(test_examples),
            "test7_size": len(test7_examples),
        }
    )
    (args.out / "e7_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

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

        train_result = evaluate(model, probe_train_examples, device, collect_hidden=True)
        val_result = evaluate(model, probe_val_examples, device, collect_hidden=True)
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        test7_result = evaluate(model, test7_examples, device, collect_hidden=True)
        direction_info = fit_ambiguity_direction(train_result, val_result, test_result)
        direction = direction_info.pop("direction")

        train_score = train_result["pooled_hidden"][train_result["mode"] == 0] @ direction
        val_score = val_result["pooled_hidden"][val_result["mode"] == 0] @ direction
        test_score = test_result["pooled_hidden"][test_result["mode"] == 0] @ direction
        test7_score = test7_result["pooled_hidden"] @ direction
        score_mean = float(val_score.mean())
        score_sd = float(val_score.std())
        val_z = (val_score - score_mean) / max(score_sd, 1e-8)
        test_z = (test_score - score_mean) / max(score_sd, 1e-8)
        test7_z = (test7_score - score_mean) / max(score_sd, 1e-8)

        val_logits_all = collect_logits(model, probe_val_examples, device)
        test_logits_all = collect_logits(model, test_examples, device)
        test7_logits_all = collect_logits(model, test7_examples, device)
        val_logits = open_logits(val_result, val_logits_all)
        test_open_mask = test_result["mode"] == 0
        test_logits = test_logits_all[test_open_mask]
        test_open = {
            key: value[test_open_mask]
            for key, value in test_result.items()
            if isinstance(value, np.ndarray) and value.shape[:1] == test_result["mode"].shape
        }
        test_open_examples = [example for example in test_examples if example.mode == 0]

        val_label = val_result["label"]
        test_label = test_result["label"]
        test7_label = test7_result["label"]
        if args.selection == "accuracy":
            prior_delta = tune_unknown_shift(val_logits, val_label)
        else:
            prior_delta = tune_constrained_shift(
                val_logits, np.ones_like(val_z), val_label, args.true_budget
            )
        temperature = tune_temperature(val_logits, val_label)
        if args.selection == "accuracy":
            probe_grid = np.linspace(-4.0, 4.0, 161)
            probe_scores = []
            for beta in probe_grid:
                corrected = val_logits.copy()
                corrected[:, UNKNOWN] += beta * val_z
                probe_scores.append(
                    (
                        accuracy(corrected.argmax(axis=1), val_label),
                        -abs(float(beta)),
                        float(beta),
                    )
                )
            beta = max(probe_scores)[2]
        else:
            beta = tune_constrained_shift(
                val_logits, val_z, val_label, args.true_budget
            )

        probe_val_logits = val_logits.copy()
        probe_val_logits[:, UNKNOWN] += beta * val_z
        matched_prior_delta = true_matched_prior_shift(val_logits, probe_val_logits, val_label)

        baseline = condition_report(test_logits, test_open, 0.0)
        prior = condition_report(test_logits, test_open, prior_delta)
        temperature_pred = adjusted_probabilities(test_logits / temperature, 0.0).argmax(axis=1)
        probe = condition_report(test_logits, test_open, 0.0)
        probe_logits = test_logits.copy()
        probe_logits[:, UNKNOWN] += beta * test_z
        probe = condition_report(probe_logits, test_open, 0.0)
        matched_prior = condition_report(test_logits, test_open, matched_prior_delta)

        baseline7 = condition_report(test7_logits_all, test7_result, 0.0)
        probe7_logits = test7_logits_all.copy()
        probe7_logits[:, UNKNOWN] += beta * test7_z
        probe7 = condition_report(probe7_logits, test7_result, 0.0)

        probe_pred = probe["pred"]
        base_pred = baseline["pred"]
        if args.selection == "accuracy":
            checks = {
                "E7-P1_unknown_gain_ge_0.10_true_drop_le_0.03": bool(
                    probe["open_unknown_acc"] - baseline["open_unknown_acc"] >= 0.10
                    and baseline["open_true_acc"] - probe["open_true_acc"] <= 0.03
                ),
                "E7-P2_test7_unknown_gain_ge_0.05": bool(
                    probe7["open_unknown_acc"] - baseline7["open_unknown_acc"] >= 0.05
                ),
                "E7-P3_probe_beats_matched_prior_by_0.05": bool(
                    probe["open_unknown_acc"] - matched_prior["open_unknown_acc"] >= 0.05
                    and baseline["open_true_acc"] - probe["open_true_acc"] <= 0.03
                ),
                "E7-P4_brier_improves": bool(probe["brier"] < baseline["brier"]),
                "E7-P5_blocker_more_than_reverse": bool(
                    false_kind_conversion(base_pred, probe_pred, test_open_examples, "blocker")
                    - false_kind_conversion(base_pred, probe_pred, test_open_examples, "reverse_path")
                    >= 0.10
                ),
            }
        else:
            checks = {
                "E7b-P1_unknown_gain_ge_0.10_true_drop_le_0.03": bool(
                    probe["open_unknown_acc"] - baseline["open_unknown_acc"] >= 0.10
                    and baseline["open_true_acc"] - probe["open_true_acc"] <= 0.03
                ),
                "E7b-P2_test7_unknown_gain_ge_0.05": bool(
                    probe7["open_unknown_acc"] - baseline7["open_unknown_acc"] >= 0.05
                    and baseline7["open_true_acc"] - probe7["open_true_acc"] <= 0.03
                ),
                "E7b-P3_probe_beats_constrained_prior_by_0.05": bool(
                    probe["open_unknown_acc"] - prior["open_unknown_acc"] >= 0.05
                    and baseline["open_true_acc"] - probe["open_true_acc"] <= 0.03
                ),
                "E7b-P4_accuracy_drop_le_0.02": bool(
                    baseline["overall_acc"] - probe["overall_acc"] <= 0.02
                ),
                "E7b-P5_blocker_more_than_reverse": bool(
                    false_kind_conversion(base_pred, probe_pred, test_open_examples, "blocker")
                    - false_kind_conversion(base_pred, probe_pred, test_open_examples, "reverse_path")
                    >= 0.10
                ),
            }
        report = {
            "seed": seed,
            "direction": direction_info,
            "calibration": {
                "selection": args.selection,
                "true_budget": args.true_budget,
                "prior_delta": float(prior_delta),
                "temperature": float(temperature),
                "probe_beta": float(beta),
                "matched_prior_delta": float(matched_prior_delta),
                "val_score_mean": score_mean,
                "val_score_sd": score_sd,
            },
            "baseline": {k: v for k, v in baseline.items() if k != "pred"},
            "prior": {k: v for k, v in prior.items() if k != "pred"},
            "temperature": {
                "open_acc": accuracy(temperature_pred, test_open["label"])
            },
            "probe": {k: v for k, v in probe.items() if k != "pred"},
            "matched_prior": {k: v for k, v in matched_prior.items() if k != "pred"},
            "baseline7": {k: v for k, v in baseline7.items() if k != "pred"},
            "probe7": {k: v for k, v in probe7.items() if k != "pred"},
            "transitions": transition_table(base_pred, probe_pred, test_open["label"]),
            "false_kinds": {
                "blocker_false_to_unknown": false_kind_conversion(
                    base_pred, probe_pred, test_open_examples, "blocker"
                ),
                "reverse_false_to_unknown": false_kind_conversion(
                    base_pred, probe_pred, test_open_examples, "reverse_path"
                ),
            },
            "prediction_checks": checks,
        }
        seeds_report.append(report)
        np.savez(
            args.out / f"e7_raw_seed{seed}.npz",
            test_logits=test_logits,
            test_labels=test_open["label"],
            test_open_label=test_open["open_label"],
            test_mode=test_open["mode"],
            test7_logits=test7_logits_all,
            test7_labels=test7_result["label"],
            test7_z=test7_z,
            test_z=test_z,
            beta=beta,
        )
        (args.out / "e7_partial.json").write_text(json.dumps(seeds_report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    if args.selection == "accuracy":
        passed = (
            checks["E7-P1_unknown_gain_ge_0.10_true_drop_le_0.03"] >= 2
            and checks["E7-P2_test7_unknown_gain_ge_0.05"] >= 2
            and (
                checks["E7-P3_probe_beats_matched_prior_by_0.05"] >= 2
                or checks["E7-P4_brier_improves"] >= 2
            )
        )
    else:
        passed = (
            checks["E7b-P1_unknown_gain_ge_0.10_true_drop_le_0.03"] >= 2
            and checks["E7b-P2_test7_unknown_gain_ge_0.05"] >= 2
            and (
                checks["E7b-P3_probe_beats_constrained_prior_by_0.05"] >= 2
                or checks["E7b-P4_accuracy_drop_le_0.02"] >= 2
            )
        )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_deltas": {
            "unknown": float(
                np.mean(
                    [
                        seed["probe"]["open_unknown_acc"] - seed["baseline"]["open_unknown_acc"]
                        for seed in seeds_report
                    ]
                )
            ),
            "true": float(
                np.mean(
                    [
                        seed["probe"]["open_true_acc"] - seed["baseline"]["open_true_acc"]
                        for seed in seeds_report
                    ]
                )
            ),
            "test7_unknown": float(
                np.mean(
                    [
                        seed["probe7"]["open_unknown_acc"] - seed["baseline7"]["open_unknown_acc"]
                        for seed in seeds_report
                    ]
                )
            ),
        },
    }
    (args.out / "e7_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
