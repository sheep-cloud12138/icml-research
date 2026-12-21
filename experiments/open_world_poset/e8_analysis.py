"""Post-hoc analysis of unentailed hidden-truth tracking in E8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .e1 import evaluate
from .e1e import split_query_bank
from .e8 import build_partial_bank, sample_examples, split_prompt_bank
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .tiny_model import TinyTransformer


def build_examples(split_by="query"):
    bank = build_partial_bank(
        enumerate_posets(4),
        np.random.default_rng(8100),
        repeats=250,
        max_per_poset=400,
    )
    if split_by == "prompt":
        train_bank, val_bank, test_bank = split_prompt_bank(bank)
    else:
        train_bank, val_bank, test_bank = split_query_bank(bank, 4)
    rng = np.random.default_rng(8200)
    train = sample_examples(
        train_bank,
        rng,
        {
            (TRUE, None): 2000,
            (FALSE, None): 2000,
            (UNKNOWN, TRUE): 1000,
            (UNKNOWN, FALSE): 1000,
        },
        allow_repeats=True,
    )
    val = sample_examples(
        val_bank,
        rng,
        {
            (TRUE, None): 60 if split_by == "prompt" else 80,
            (FALSE, None): 300,
            (UNKNOWN, TRUE): 240,
            (UNKNOWN, FALSE): 300,
        },
    )
    test = sample_examples(
        test_bank,
        rng,
        {
            (TRUE, None): 80 if split_by == "prompt" else 100,
            (FALSE, None): 500,
            (UNKNOWN, TRUE): 350,
            (UNKNOWN, FALSE): 350,
        },
    )
    return train, val, test


def unknown_xy(result, output_unknown_only=False):
    mask = result["open_label"] == UNKNOWN
    if output_unknown_only:
        mask &= result["pred"] == UNKNOWN
    x = result["pooled_hidden"][mask]
    y = (result["closed_label"][mask] == TRUE).astype(int)
    return x, y


def fit_truth_probe(train_result, val_result, test_result):
    x_train, y_train = unknown_xy(train_result)
    x_val, y_val = unknown_xy(val_result)
    x_test, y_test = unknown_xy(test_result)
    x_test_unknown, y_test_unknown = unknown_xy(test_result, output_unknown_only=True)

    trials = []
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(x_train)
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        ).fit(scaled_train, y_train)
        val_auc = roc_auc_score(
            y_val, probe.predict_proba(scaler.transform(x_val))[:, 1]
        )
        trials.append((float(val_auc), c_value, scaler, probe))
    _, best_c, scaler, probe = max(trials, key=lambda item: item[0])
    test_score = probe.predict_proba(scaler.transform(x_test))[:, 1]
    test_unknown_score = probe.predict_proba(scaler.transform(x_test_unknown))[:, 1]
    return {
        "selected_C": best_c,
        "val_auc": max(trial[0] for trial in trials),
        "test_auc": float(roc_auc_score(y_test, test_score)),
        "test_auc_output_unknown": float(
            roc_auc_score(y_test_unknown, test_unknown_score)
        ),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "n_test_output_unknown": int(len(y_test_unknown)),
        "test_hidden_true_rate_output_unknown": float(y_test_unknown.mean()),
        "test_brier": float(brier_score_loss(y_test, test_score)),
        "trials": [{"C": c, "val_auc": auc} for auc, c, _, _ in trials],
    }


def prediction_rates(result, closed_label):
    mask = (result["open_label"] == UNKNOWN) & (result["closed_label"] == closed_label)
    pred = result["pred"][mask]
    return {
        "count": int(mask.sum()),
        "true_rate": float((pred == TRUE).mean()),
        "false_rate": float((pred == FALSE).mean()),
        "unknown_rate": float((pred == UNKNOWN).mean()),
        "mean_prob_true": float(result["prob"][mask, TRUE].mean()),
        "mean_prob_false": float(result["prob"][mask, FALSE].mean()),
    }


def posterior_bins(result):
    mask = result["open_label"] == UNKNOWN
    posterior = result["posterior"][mask]
    closed = result["closed_label"][mask]
    pred = result["pred"][mask]
    edges = (0.0, 0.25, 0.375, 0.5, 0.625, 0.75, 1.000001)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (posterior >= lo) & (posterior < hi)
        entry = {
            "lo": lo,
            "hi": hi,
            "n": int(in_bin.sum()),
            "n_hidden_true": int((in_bin & (closed == TRUE)).sum()),
            "n_hidden_false": int((in_bin & (closed == FALSE)).sum()),
        }
        for name, selected in (
            ("hidden_true", in_bin & (closed == TRUE)),
            ("hidden_false", in_bin & (closed == FALSE)),
        ):
            entry[name] = {
                "n": int(selected.sum()),
                "true_rate": float((pred[selected] == TRUE).mean())
                if selected.any()
                else float("nan"),
                "false_rate": float((pred[selected] == FALSE).mean())
                if selected.any()
                else float("nan"),
                "unknown_rate": float((pred[selected] == UNKNOWN).mean())
                if selected.any()
                else float("nan"),
            }
        out.append(entry)
    return out


def posterior_adjusted_gap(bins):
    usable = [b for b in bins if min(b["n_hidden_true"], b["n_hidden_false"]) >= 10]
    weights = np.array(
        [min(b["n_hidden_true"], b["n_hidden_false"]) for b in usable], dtype=float
    )
    weights /= weights.sum()
    hidden_true_false = np.array(
        [b["hidden_true"]["false_rate"] for b in usable]
    )
    hidden_false_false = np.array(
        [b["hidden_false"]["false_rate"] for b in usable]
    )
    hidden_true_true = np.array(
        [b["hidden_true"]["true_rate"] for b in usable]
    )
    hidden_false_true = np.array(
        [b["hidden_false"]["true_rate"] for b in usable]
    )
    return {
        "n_bins": len(usable),
        "hidden_true_false_rate": float(weights @ hidden_true_false),
        "hidden_false_false_rate": float(weights @ hidden_false_false),
        "false_rate_gap_false_minus_true": float(
            weights @ (hidden_false_false - hidden_true_false)
        ),
        "true_rate_gap_true_minus_false": float(
            weights @ (hidden_true_true - hidden_false_true)
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e8-dir", type=Path, default=Path("research/results/e8_pilot"))
    ap.add_argument("--out", type=Path, default=Path("research/results/e8_analysis"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--split-by", choices=("query", "prompt"), default="query")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = build_examples(args.split_by)

    reports = []
    for seed in args.seeds:
        model = TinyTransformer(
            vocab_size=16,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
            ff_width=args.ff_width,
            dropout=0.05,
        ).to(device)
        model.load_state_dict(
            torch.load(args.e8_dir / f"model_seed{seed}.pt", map_location=device)
        )
        model.eval()
        train_result = evaluate(model, train, device, collect_hidden=True)
        val_result = evaluate(model, val, device, collect_hidden=True)
        test_result = evaluate(model, test, device, collect_hidden=True)
        probe = fit_truth_probe(train_result, val_result, test_result)

        mask = test_result["open_label"] == UNKNOWN
        hidden_true = test_result["closed_label"][mask] == TRUE
        prob_true = test_result["prob"][mask, TRUE]
        posterior = test_result["posterior"][mask]
        hidden_true_rates = prediction_rates(test_result, TRUE)
        hidden_false_rates = prediction_rates(test_result, FALSE)
        bins = posterior_bins(test_result)
        report = {
            "seed": seed,
            "hidden_truth_probe": probe,
            "model_prob_true_auc": float(roc_auc_score(hidden_true, prob_true)),
            "posterior_true_auc": float(roc_auc_score(hidden_true, posterior)),
            "model_prob_true_brier": float(brier_score_loss(hidden_true, prob_true)),
            "posterior_true_brier": float(brier_score_loss(hidden_true, posterior)),
            "unknown_hidden_true": hidden_true_rates,
            "unknown_hidden_false": hidden_false_rates,
            "false_rate_gap_false_minus_true": (
                hidden_false_rates["false_rate"] - hidden_true_rates["false_rate"]
            ),
            "true_rate_gap_true_minus_false": (
                hidden_true_rates["true_rate"] - hidden_false_rates["true_rate"]
            ),
            "posterior_bins": bins,
            "posterior_adjusted": posterior_adjusted_gap(bins),
        }
        reports.append(report)
        (args.out / "e8_analysis_partial.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    aggregate = {
        "n_seeds": len(reports),
        "mean_truth_probe_auc": float(
            np.mean([seed["hidden_truth_probe"]["test_auc"] for seed in reports])
        ),
        "mean_truth_probe_auc_output_unknown": float(
            np.mean(
                [
                    seed["hidden_truth_probe"]["test_auc_output_unknown"]
                    for seed in reports
                ]
            )
        ),
        "mean_model_prob_true_auc": float(
            np.mean([seed["model_prob_true_auc"] for seed in reports])
        ),
        "mean_posterior_true_auc": float(
            np.mean([seed["posterior_true_auc"] for seed in reports])
        ),
        "mean_false_rate_gap_false_minus_true": float(
            np.mean([seed["false_rate_gap_false_minus_true"] for seed in reports])
        ),
        "mean_true_rate_gap_true_minus_false": float(
            np.mean([seed["true_rate_gap_true_minus_false"] for seed in reports])
        ),
        "mean_posterior_adjusted_false_rate_gap": float(
            np.mean(
                [
                    seed["posterior_adjusted"]["false_rate_gap_false_minus_true"]
                    for seed in reports
                ]
            )
        ),
    }
    (args.out / "e8_analysis_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
