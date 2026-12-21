"""E2: causal steering and mode-token path patching for ambiguity."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .e1 import collate, evaluate, summarize_eval
from .e1e import split_query_bank
from .poset_data import FALSE, LABEL_NAMES, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    balanced_examples,
    build_negative_four_bank,
    build_negative_random_bank,
    five_element_examples,
    paired_examples,
)
from .tiny_model import TinyTransformer


def make_model(args, state_path: Path, device):
    model = TinyTransformer(
        vocab_size=16,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
    ).to(device)
    state = torch.load(state_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def open_mask(result):
    return result["mode"] == 0


def transition_rate(base, steered, source, target):
    mask = open_mask(base) & (base["pred"] == source)
    return float((steered["pred"][mask] == target).mean()) if mask.any() else float("nan")


def transition_table(base, steered):
    out = {}
    for source in (TRUE, FALSE, UNKNOWN):
        for target in (TRUE, FALSE, UNKNOWN):
            out[f"{LABEL_NAMES[source]}->{LABEL_NAMES[target]}"] = transition_rate(
                base, steered, source, target
            )
    return out


def fit_ambiguity_direction(train_result, val_result, test_result):
    train_x = train_result["pooled_hidden"][open_mask(train_result)]
    val_x = val_result["pooled_hidden"][open_mask(val_result)]
    test_x = test_result["pooled_hidden"][open_mask(test_result)]
    train_y = (train_result["open_label"][open_mask(train_result)] == UNKNOWN).astype(int)
    val_y = (val_result["open_label"][open_mask(val_result)] == UNKNOWN).astype(int)
    test_y = (test_result["open_label"][open_mask(test_result)] == UNKNOWN).astype(int)

    trials = []
    for c_value in (0.01, 0.1, 1.0, 10.0):
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_x)
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        )
        probe.fit(train_scaled, train_y)
        val_auc = roc_auc_score(
            val_y, probe.predict_proba(scaler.transform(val_x))[:, 1]
        )
        trials.append((float(val_auc), c_value, scaler, probe))

    _, best_c, scaler, probe = max(trials, key=lambda item: item[0])
    scale = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0)
    direction = probe.coef_[0] / scale
    direction = direction / np.linalg.norm(direction)
    projection_sd = float(np.std(train_x @ direction))
    val_auc = float(
        roc_auc_score(val_y, val_x @ direction)
    )
    test_auc = float(roc_auc_score(test_y, test_x @ direction))
    return {
        "direction": direction,
        "projection_sd": projection_sd,
        "selected_C": best_c,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "train_projection_mean_true": float(
            (train_x[train_y == 0] @ direction).mean()
        ),
        "train_projection_mean_unknown": float(
            (train_x[train_y == 1] @ direction).mean()
        ),
        "trials": [
            {"C": trial[1], "val_auc": trial[0]}
            for trial in trials
        ],
    }


@contextlib.contextmanager
def steer_classifier(model, delta, device):
    tensor = torch.tensor(delta, dtype=torch.float32, device=device)

    def pre_hook(module, inputs):
        return (inputs[0] + tensor[None, :],)

    handle = model.classifier.register_forward_pre_hook(pre_hook)
    try:
        yield
    finally:
        handle.remove()


def evaluate_with_steering(model, examples, delta, device):
    with steer_classifier(model, delta, device):
        return evaluate(model, examples, device)


def false_kind_steering(base, steered, examples, kind):
    kinds = np.array([example.false_kind for example in examples])
    selected = (
        (base["mode"] == 0)
        & (base["label"] == FALSE)
        & (kinds == kind)
        & (base["pred"] == FALSE)
    )
    return {
        "count": int(selected.sum()),
        "false_to_unknown": float(
            (steered["pred"][selected] == UNKNOWN).mean()
        )
        if selected.any()
        else float("nan"),
        "false_retention": float((steered["pred"][selected] == FALSE).mean())
        if selected.any()
        else float("nan"),
    }


@torch.no_grad()
def mode_patch_metrics(model, pairs, device, max_pairs=400):
    unknown_pairs = [pair for pair in pairs if pair[0].open_label == UNKNOWN][
        :max_pairs
    ]
    open_examples = [pair[0] for pair in unknown_pairs]
    closed_examples = [pair[1] for pair in unknown_pairs]
    open_tokens, open_mask_t, open_labels = collate(open_examples, device)
    closed_tokens, closed_mask_t, closed_labels = collate(closed_examples, device)

    source_outputs = []
    source_handles = []
    for layer in model.layers:
        source_handles.append(
            layer.register_forward_hook(
                lambda module, inputs, output: source_outputs.append(output.detach().clone())
            )
        )
    open_logits, _, _ = model(open_tokens, open_mask_t, return_hidden=True)
    for handle in source_handles:
        handle.remove()

    closed_logits, _, _ = model(closed_tokens, closed_mask_t, return_hidden=True)
    baseline_pred = closed_logits.argmax(dim=-1)
    open_pred = open_logits.argmax(dim=-1)
    layer_results = []
    mode_position = 1
    for layer_index in range(len(model.layers)):
        target = source_outputs[layer_index]

        def patch_hook(module, inputs, output, target=target):
            patched = output.clone()
            patched[:, mode_position, :] = target[:, mode_position, :]
            return patched

        handle = model.layers[layer_index].register_forward_hook(patch_hook)
        patched_logits, _, _ = model(closed_tokens, closed_mask_t, return_hidden=True)
        handle.remove()
        patched_pred = patched_logits.argmax(dim=-1)
        layer_results.append(
            {
                "layer": layer_index + 1,
                "closed_unknown_rate": float(
                    (patched_pred == UNKNOWN).float().mean().cpu()
                ),
                "closed_false_rate": float(
                    (patched_pred == FALSE).float().mean().cpu()
                ),
                "closed_changed_fraction": float(
                    (patched_pred != baseline_pred).float().mean().cpu()
                ),
            }
        )

    return {
        "n_pairs": len(unknown_pairs),
        "open_unknown_rate": float((open_pred == UNKNOWN).float().mean().cpu()),
        "closed_baseline_unknown_rate": float(
            (baseline_pred == UNKNOWN).float().mean().cpu()
        ),
        "closed_baseline_false_rate": float(
            (baseline_pred == FALSE).float().mean().cpu()
        ),
        "closed_label_false_rate": float(
            (closed_labels == FALSE).float().mean().cpu()
        ),
        "layers": layer_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e2"))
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
    ap.add_argument("--paired-per-label", type=int, default=400)
    ap.add_argument("--n7-test", type=int, default=1500)
    ap.add_argument("--n7-per-label", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=2.0)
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
    test_examples = balanced_examples(
        bank4_test,
        all_classes,
        np.random.default_rng(21),
        args.test_per_label,
        args.test_per_label,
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

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["e1e_dir"] = str(config["e1e_dir"])
    config.update(
        {
            "device": str(device),
            "probe_train_size": len(probe_train_examples),
            "probe_val_size": len(probe_val_examples),
            "test_size": len(test_examples),
            "pair_count": len(pairs),
            "test7_size": len(test7_examples),
        }
    )
    (args.out / "e2_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(json.dumps(config, indent=2), flush=True)

    seeds_report = []
    for seed in args.seeds:
        state_path = args.e1e_dir / f"model_seed{seed}.pt"
        model = make_model(args, state_path, device)
        train_result = evaluate(
            model, probe_train_examples, device, collect_hidden=True
        )
        val_result = evaluate(
            model, probe_val_examples, device, collect_hidden=True
        )
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        test7_result = evaluate(model, test7_examples, device)
        direction_info = fit_ambiguity_direction(
            train_result, val_result, test_result
        )
        direction = direction_info.pop("direction")
        delta = args.alpha * direction_info["projection_sd"] * direction

        test_pos = evaluate_with_steering(model, test_examples, delta, device)
        test_neg = evaluate_with_steering(model, test_examples, -delta, device)
        test7_pos = evaluate_with_steering(model, test7_examples, delta, device)
        base_summary = summarize_eval(test_result)
        pos_summary = summarize_eval(test_pos)
        neg_summary = summarize_eval(test_neg)
        base7_summary = summarize_eval(test7_result)
        pos7_summary = summarize_eval(test7_pos)
        pos_transitions = transition_table(test_result, test_pos)
        neg_transitions = transition_table(test_result, test_neg)
        false_kinds = {
            "reverse_path": false_kind_steering(
                test_result, test_pos, test_examples, "reverse_path"
            ),
            "blocker": false_kind_steering(
                test_result, test_pos, test_examples, "blocker"
            ),
        }
        patch = mode_patch_metrics(model, pairs, device)
        best_patch = max(patch["layers"], key=lambda item: item["closed_unknown_rate"])
        patch_gain = (
            best_patch["closed_unknown_rate"]
            - patch["closed_baseline_unknown_rate"]
        )
        report = {
            "seed": seed,
            "probe": direction_info,
            "baseline": base_summary,
            "positive": pos_summary,
            "negative": neg_summary,
            "positive_transitions": pos_transitions,
            "negative_transitions": neg_transitions,
            "positive_false_kinds": false_kinds,
            "baseline_test7": base7_summary,
            "positive_test7": pos7_summary,
            "mode_patch": patch,
            "best_patch": best_patch,
            "best_patch_gain": patch_gain,
        }
        report["prediction_checks"] = {
            "E2-P1_final_probe_auc_gt_0.75": direction_info["test_auc"] > 0.75,
            "E2-P2_positive_unknown_gain_ge_0.10": (
                pos_summary["open_unknown_acc"] - base_summary["open_unknown_acc"]
            )
            >= 0.10,
            "E2-P3_false_to_unknown_gain": bool(
                pos_transitions["false->unknown"] >= 0.10
                and pos_transitions["false->unknown"]
                - pos_transitions["true->unknown"]
                >= 0.08
            ),
            "E2-P4_negative_unknown_to_false": bool(
                neg_transitions["unknown->false"] >= 0.15
                and base_summary["open_true_acc"] - neg_summary["open_true_acc"]
                <= 0.03
            ),
            "E2-P5_blocker_more_ambiguous_than_reverse": (
                false_kinds["blocker"]["false_to_unknown"]
                - false_kinds["reverse_path"]["false_to_unknown"]
            )
            >= 0.10,
            "E2-P6_test7_unknown_gain_ge_0.10": (
                pos7_summary["open_unknown_acc"] - base7_summary["open_unknown_acc"]
            )
            >= 0.10,
            "E2-P7_mode_patch_gain_ge_0.10": patch_gain >= 0.10,
            "E2-P8_positive_true_drop_le_0.03": (
                base_summary["open_true_acc"] - pos_summary["open_true_acc"]
            )
            <= 0.03,
        }
        seeds_report.append(report)
        (args.out / "e2_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E2-P1_final_probe_auc_gt_0.75"] >= 2
        and (
            checks["E2-P2_positive_unknown_gain_ge_0.10"] >= 2
            or checks["E2-P3_false_to_unknown_gain"] >= 2
        )
        and checks["E2-P4_negative_unknown_to_false"] >= 2
        and checks["E2-P6_test7_unknown_gain_ge_0.10"] >= 2
        and checks["E2-P7_mode_patch_gain_ge_0.10"] >= 2
    )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_probe_test_auc": float(
            np.mean([seed["probe"]["test_auc"] for seed in seeds_report])
        ),
        "mean_positive_gain": float(
            np.mean(
                [
                    seed["positive"]["open_unknown_acc"]
                    - seed["baseline"]["open_unknown_acc"]
                    for seed in seeds_report
                ]
            )
        ),
        "mean_negative_unknown_to_false": float(
            np.mean(
                [seed["negative_transitions"]["unknown->false"] for seed in seeds_report]
            )
        ),
        "mean_test7_gain": float(
            np.mean(
                [
                    seed["positive_test7"]["open_unknown_acc"]
                    - seed["baseline_test7"]["open_unknown_acc"]
                    for seed in seeds_report
                ]
            )
        ),
        "mean_best_patch_gain": float(
            np.mean([seed["best_patch_gain"] for seed in seeds_report])
        ),
    }
    (args.out / "e2_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
