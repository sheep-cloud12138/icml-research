"""Compute the final, paper-facing metrics from the frozen result files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e8_analysis import build_examples as build_standard_examples
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.e14_uniform_generator import build_examples as build_uniform_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from experiments.open_world_poset.tiny_model import TinyTransformer


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
SEEDS = tuple(range(5))


def load(path: str):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def save(path: str, payload):
    (RESULTS / path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def mean_ci(values, rng, n_boot=10000):
    values = np.asarray(values, dtype=float)
    boot = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "lo": float(np.quantile(boot, 0.025)),
        "hi": float(np.quantile(boot, 0.975)),
        "values": [float(x) for x in values],
    }


def false_commit_share(row):
    denom = row["true_rate"] + row["false_rate"]
    return float(row["false_rate"] / denom) if denom else float("nan")


def unknown_error_false_share(true_row, false_row):
    # Both strata are sampled with 350 items each.
    false_errors = true_row["false_rate"] + false_row["false_rate"]
    all_committed = (
        true_row["true_rate"]
        + true_row["false_rate"]
        + false_row["true_rate"]
        + false_row["false_rate"]
    )
    return float(false_errors / all_committed) if all_committed else float("nan")


def tiny_model(seed, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTransformer(
        vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    model.load_state_dict(
        torch.load(RESULTS / out_dir / f"model_seed{seed}.pt", map_location=device)
    )
    model.eval()
    return model, device


def uniform_metrics():
    probe_rows = load("e17_uniform5_pat8/e14_stats.json")["seeds"]
    prompt_aucs = []
    model_aucs = []
    posterior_aucs = []
    rows = []
    for seed in SEEDS:
        train, val, test = build_uniform_examples(seed)
        model, device = tiny_model(seed, "e17_uniform5_pat8")
        result = evaluate(model, test, device, collect_hidden=True)
        mask = result["open_label"] == UNKNOWN
        y = (result["closed_label"][mask] == TRUE).astype(int)
        model_aucs.append(float(roc_auc_score(y, result["prob"][mask, TRUE])))
        posterior_mask = result["open_label"] == UNKNOWN
        posterior_aucs.append(
            float(roc_auc_score(
                (result["closed_label"][posterior_mask] == TRUE).astype(int),
                result["posterior"][posterior_mask],
            ))
        )

        def features(items):
            selected = [x for x in items if int(x.open_label) == UNKNOWN]
            return (
                np.stack([canonical_features(x) for x in selected]),
                np.array([int(x.closed_label) == TRUE for x in selected]).astype(int),
            )

        x_train, y_train = features(train)
        x_val, y_val = features(val)
        x_test, y_test = features(test)
        prompt = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=0,
        ).fit(x_train, y_train)
        prompt_aucs.append(float(roc_auc_score(y_test, prompt.predict_proba(x_test)[:, 1])))

        probe = probe_rows[seed]
        true_row = probe["unknown_true"]
        false_row = probe["unknown_false"]
        rows.append(
            {
                "seed": seed,
                "model_prob_true_auc": model_aucs[-1],
                "posterior_true_auc": posterior_aucs[-1],
                "prompt_only_auc": prompt_aucs[-1],
                "truth_probe_auc": float(probe["probe"]["test_auc"]),
                "hidden_true_false_rate": float(true_row["false_rate"]),
                "hidden_false_false_rate": float(false_row["false_rate"]),
                "hidden_gap": float(false_row["false_rate"] - true_row["false_rate"]),
                "hidden_true_commit_false": false_commit_share(true_row),
                "hidden_false_commit_false": false_commit_share(false_row),
                "unknown_error_false_share": unknown_error_false_share(true_row, false_row),
                "true_acc": float(probe["test"]["open_true_acc"]),
                "false_acc": float(probe["test"]["open_false_acc"]),
                "unknown_acc": float(probe["test"]["open_unknown_acc"]),
            }
        )
    rng = np.random.default_rng(1701)
    aggregate = {
        "n_seeds": len(rows),
        "true_acc": mean_ci([r["true_acc"] for r in rows], rng),
        "false_acc": mean_ci([r["false_acc"] for r in rows], rng),
        "unknown_acc": mean_ci([r["unknown_acc"] for r in rows], rng),
        "hidden_true_false_rate": mean_ci([r["hidden_true_false_rate"] for r in rows], rng),
        "hidden_false_false_rate": mean_ci([r["hidden_false_false_rate"] for r in rows], rng),
        "hidden_gap": mean_ci([r["hidden_gap"] for r in rows], rng),
        "hidden_true_commit_false": mean_ci([r["hidden_true_commit_false"] for r in rows], rng),
        "hidden_false_commit_false": mean_ci([r["hidden_false_commit_false"] for r in rows], rng),
        "commit_gap": mean_ci(
            [r["hidden_false_commit_false"] - r["hidden_true_commit_false"] for r in rows], rng
        ),
        "unknown_error_false_share": mean_ci(
            [r["unknown_error_false_share"] for r in rows], rng
        ),
        "model_prob_true_auc": mean_ci(model_aucs, rng),
        "posterior_true_auc": mean_ci(posterior_aucs, rng),
        "prompt_only_auc": mean_ci(prompt_aucs, rng),
        "truth_probe_auc": mean_ci([r["truth_probe_auc"] for r in rows], rng),
    }
    return {"aggregate": aggregate, "seeds": rows}


def standard_metrics():
    analysis = load("e17_analysis5/e8_analysis_stats.json")["seeds"]
    rows = []
    for seed, item in enumerate(analysis):
        true_row = item["unknown_hidden_true"]
        false_row = item["unknown_hidden_false"]
        rows.append(
            {
                "seed": seed,
                "posterior_adjusted_gap": float(
                    item["posterior_adjusted"]["false_rate_gap_false_minus_true"]
                ),
                "model_prob_true_auc": float(item["model_prob_true_auc"]),
                "posterior_true_auc": float(item["posterior_true_auc"]),
                "truth_probe_auc": float(item["hidden_truth_probe"]["test_auc"]),
                "hidden_true_false_rate": float(true_row["false_rate"]),
                "hidden_false_false_rate": float(false_row["false_rate"]),
                "hidden_gap": float(false_row["false_rate"] - true_row["false_rate"]),
                "hidden_true_commit_false": false_commit_share(true_row),
                "hidden_false_commit_false": false_commit_share(false_row),
                "unknown_error_false_share": unknown_error_false_share(true_row, false_row),
            }
        )
    # Behavioral accuracies are in the e8 stats file; use the same seeds.
    behavior = load("e17_standard5_pat8/e8_stats.json")["seeds"]
    for row, item in zip(rows, behavior):
        row["true_acc"] = float(item["test"]["open_true_acc"])
        row["false_acc"] = float(item["test"]["open_false_acc"])
        row["unknown_acc"] = float(item["test"]["open_unknown_acc"])
        row["unknown_error_false_share"] = float(item["test"]["unknown_error_false_share"])
    controls = load("e17_controls5/e8_controls_stats.json")
    rng = np.random.default_rng(1702)
    aggregate = {
        "n_seeds": len(rows),
        "true_acc": mean_ci([r["true_acc"] for r in rows], rng),
        "false_acc": mean_ci([r["false_acc"] for r in rows], rng),
        "unknown_acc": mean_ci([r["unknown_acc"] for r in rows], rng),
        "hidden_true_false_rate": mean_ci([r["hidden_true_false_rate"] for r in rows], rng),
        "hidden_false_false_rate": mean_ci([r["hidden_false_false_rate"] for r in rows], rng),
        "hidden_gap": mean_ci([r["hidden_gap"] for r in rows], rng),
        "hidden_true_commit_false": mean_ci([r["hidden_true_commit_false"] for r in rows], rng),
        "hidden_false_commit_false": mean_ci([r["hidden_false_commit_false"] for r in rows], rng),
        "commit_gap": mean_ci(
            [r["hidden_false_commit_false"] - r["hidden_true_commit_false"] for r in rows], rng
        ),
        "unknown_error_false_share": mean_ci(
            [r["unknown_error_false_share"] for r in rows], rng
        ),
        "posterior_adjusted_gap": mean_ci(
            [r["posterior_adjusted_gap"] for r in rows], rng
        ),
        "model_prob_true_auc": mean_ci([r["model_prob_true_auc"] for r in rows], rng),
        "posterior_true_auc": mean_ci([r["posterior_true_auc"] for r in rows], rng),
        "truth_probe_auc": mean_ci([r["truth_probe_auc"] for r in rows], rng),
        "prompt_only_auc": controls["nonlinear_prompt_only_baseline"],
        "prompt_only_linear_auc": controls["prompt_only_baseline"],
        "seed_bootstrap_gaps": controls["seed_intervals"],
    }
    return {"aggregate": aggregate, "seeds": rows}


def pythia_metrics():
    out = {}
    for name, path in (
        ("standard", "e17_pythia_standard5/e10_stats.json"),
        ("uniform", "e17_pythia_uniform5/e10_stats.json"),
    ):
        data = load(path)
        rows = []
        for item in data["seeds"]:
            true_row = item["e8_unknown_true"]
            false_row = item["e8_unknown_false"]
            rows.append(
                {
                    "seed": int(item["seed"]),
                    "hidden_gap": float(item["e8_false_rate_gap_false_minus_true"]),
                    "truth_probe_auc": float(item["e8_hidden_truth_probe"]["test_auc"]),
                    "hidden_true_false_rate": float(true_row["false_rate"]),
                    "hidden_false_false_rate": float(false_row["false_rate"]),
                    "hidden_true_commit_false": false_commit_share(true_row),
                    "hidden_false_commit_false": false_commit_share(false_row),
                    "e1e_true_acc": float(item["e1e_test"]["true_acc"]),
                    "e1e_unknown_acc": float(item["e1e_test"]["unknown_acc"]),
                    "e1e_unknown_error_false_share": float(
                        item["e1e_test"]["unknown_error_false_share"]
                    ),
                }
            )
        rng = np.random.default_rng(1703)
        aggregate = {
            "n_seeds": len(rows),
            "hidden_gap": mean_ci([r["hidden_gap"] for r in rows], rng),
            "truth_probe_auc": mean_ci([r["truth_probe_auc"] for r in rows], rng),
            "hidden_true_false_rate": mean_ci(
                [r["hidden_true_false_rate"] for r in rows], rng
            ),
            "hidden_false_false_rate": mean_ci(
                [r["hidden_false_false_rate"] for r in rows], rng
            ),
            "hidden_true_commit_false": mean_ci(
                [r["hidden_true_commit_false"] for r in rows], rng
            ),
            "hidden_false_commit_false": mean_ci(
                [r["hidden_false_commit_false"] for r in rows], rng
            ),
            "e1e_true_acc": mean_ci([r["e1e_true_acc"] for r in rows], rng),
            "e1e_unknown_acc": mean_ci([r["e1e_unknown_acc"] for r in rows], rng),
            "e1e_unknown_error_false_share": mean_ci(
                [r["e1e_unknown_error_false_share"] for r in rows], rng
            ),
        }
        out[name] = {"aggregate": aggregate, "seeds": rows}
    return out


def main():
    rng = np.random.default_rng(1700)
    out = {
        "seeds": list(SEEDS),
        "standard": standard_metrics(),
        "uniform": uniform_metrics(),
        "pythia": pythia_metrics(),
        "paired_eval": load("e18_paired_eval.json"),
        "abstention_probe": load("e17_probe5/e16_stats.json")["aggregate"],
        "posterior_aux": load("e17_posterior_uniform5/e13_stats.json")["aggregate"],
        "e1e": {
            "aggregate": load("e1e_pilot/e1e_stats.json")["aggregate"],
            "ci": load("bootstrap_ci.json")["e1e"],
        },
    }
    save("final_metrics.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
