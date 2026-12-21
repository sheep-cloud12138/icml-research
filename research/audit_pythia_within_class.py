"""Evaluate the within-class hidden-truth audit on Pythia-70M checkpoints."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset import e10_pythia
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import TRUE, UNKNOWN
from research.auc_decomposition import decompose_auc


SEEDS = (0, 1, 2, 3, 4)
MODELS = {
    "pythia_standard": Path("research/results/e17_pythia_standard5"),
    "pythia_balanced": Path("research/results/e17_pythia_uniform5"),
}
MODEL_DIR = Path("models/pythia-70m")


def model_args(generator: str):
    return argparse.Namespace(
        smoke=False,
        split_by="prompt",
        e8_generator=generator,
        train_per_label=1000,
    )


def load_checkpoint(directory: Path, seed: int, device: torch.device):
    backbone = AutoModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
    state = torch.load(directory / f"model_seed{seed}.pt", map_location=device)
    backbone.load_state_dict(state["backbone"])
    head.load_state_dict(state["head"])
    backbone.eval()
    head.eval()
    return backbone, head


def evaluate_examples(backbone, head, examples, tokenizer, batch_size, device):
    items = [(e10_pythia.render(example), int(example.label)) for example in examples]
    result = e10_pythia.evaluate(
        backbone,
        head,
        items,
        tokenizer,
        batch_size,
        device,
        collect_hidden=True,
    )
    result["open_label"] = np.array([int(example.open_label) for example in examples])
    result["closed_label"] = np.array(
        [int(example.closed_label) for example in examples]
    )
    return result


def fit_probe(train_result, val_result):
    train_mask = train_result["label"] == UNKNOWN
    val_mask = val_result["label"] == UNKNOWN
    x_train = train_result["hidden"][train_mask]
    y_train = (train_result["closed_label"][train_mask] == TRUE).astype(int)
    x_val = val_result["hidden"][val_mask]
    y_val = (val_result["closed_label"][val_mask] == TRUE).astype(int)
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        scaler = StandardScaler()
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        ).fit(scaler.fit_transform(x_train), y_train)
        val_auc = float(
            roc_auc_score(y_val, probe.predict_proba(scaler.transform(x_val))[:, 1])
        )
        if best is None or val_auc > best[0]:
            best = (val_auc, c_value, scaler, probe)
    return best


def macro_within_class(score, labels, keys, shared_keys):
    values = []
    for key in shared_keys:
        selected = np.array([item == key for item in keys])
        if len(np.unique(labels[selected])) == 2:
            values.append(float(roc_auc_score(labels[selected], score[selected])))
    return float(np.mean(values)), values


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half = float(1.96 * std / np.sqrt(len(values)))
    return {
        "mean": mean,
        "std": std,
        "lo": mean - half,
        "hi": mean + half,
        "values": [float(value) for value in values],
    }


def shared_class_info(examples):
    unknown = [example for example in examples if int(example.open_label) == UNKNOWN]
    keys = [
        tuple(canonical_features(example).astype(int).tolist())
        for example in unknown
    ]
    by_class = defaultdict(set)
    for key, example in zip(keys, unknown):
        by_class[key].add(int(example.closed_label))
    shared = {key for key, labels in by_class.items() if len(labels) == 2}
    return unknown, keys, shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/within_class"))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    output = {"models": {}}
    for name, directory in MODELS.items():
        # Both checkpoints are audited on the same standard stratified test.
        # The prompt-balanced condition changes training data, not this test.
        data = e10_pythia.build_examples(model_args("standard"))
        _, _, _, e8_train, e8_val, _, e8_test = data
        unknown_test, keys, shared = shared_class_info(e8_test)
        labels = np.array(
            [int(example.closed_label) == TRUE for example in unknown_test],
            dtype=int,
        )
        rows = []
        for seed in SEEDS:
            backbone, head = load_checkpoint(directory, seed, device)
            train_result = evaluate_examples(
                backbone, head, e8_train, tokenizer, args.batch_size, device
            )
            val_result = evaluate_examples(
                backbone, head, e8_val, tokenizer, args.batch_size, device
            )
            test_result = evaluate_examples(
                backbone, head, e8_test, tokenizer, args.batch_size, device
            )
            val_auc, c_value, scaler, probe = fit_probe(train_result, val_result)
            test_mask = test_result["open_label"] == UNKNOWN
            probe_score = probe.predict_proba(
                scaler.transform(test_result["hidden"][test_mask])
            )[:, 1]
            ptrue_score = test_result["prob"][test_mask, TRUE]
            probe_within, probe_classes = macro_within_class(
                probe_score, labels, keys, shared
            )
            ptrue_within, ptrue_classes = macro_within_class(
                ptrue_score, labels, keys, shared
            )
            probe_decomposition = decompose_auc(probe_score, labels, keys)
            ptrue_decomposition = decompose_auc(ptrue_score, labels, keys)
            rows.append(
                {
                    "seed": seed,
                    "probe_val_auc": float(val_auc),
                    "probe_C": float(c_value),
                    "probe_overall_auc": float(
                        roc_auc_score(labels, probe_score)
                    ),
                    "probe_within_class_auc": probe_within,
                    "ptrue_overall_auc": float(
                        roc_auc_score(labels, ptrue_score)
                    ),
                    "ptrue_within_class_auc": ptrue_within,
                    "probe_decomposition": probe_decomposition,
                    "ptrue_decomposition": ptrue_decomposition,
                    "probe_class_values": probe_classes,
                    "ptrue_class_values": ptrue_classes,
                }
            )
            print(json.dumps({"model": name, **rows[-1]}), flush=True)
        output["models"][name] = {
            "n_unknown_test": len(unknown_test),
            "n_shared_classes": len(shared),
            "n_shared_rows": sum(key in shared for key in keys),
            "n_shared_true": int(
                sum(key in shared and label == 1 for key, label in zip(keys, labels))
            ),
            "n_shared_false": int(
                sum(key in shared and label == 0 for key, label in zip(keys, labels))
            ),
            "seeds": rows,
            "probe_overall_auc": interval(
                [row["probe_overall_auc"] for row in rows]
            ),
            "probe_within_class_auc": interval(
                [row["probe_within_class_auc"] for row in rows]
            ),
            "ptrue_overall_auc": interval(
                [row["ptrue_overall_auc"] for row in rows]
            ),
            "ptrue_within_class_auc": interval(
                [row["ptrue_within_class_auc"] for row in rows]
            ),
            "probe_within_pair_auc": interval(
                [row["probe_decomposition"]["within_auc"] for row in rows]
            ),
            "probe_between_pair_auc": interval(
                [row["probe_decomposition"]["between_auc"] for row in rows]
            ),
            "probe_within_contribution": interval(
                [row["probe_decomposition"]["within_contribution"] for row in rows]
            ),
            "probe_between_contribution": interval(
                [row["probe_decomposition"]["between_contribution"] for row in rows]
            ),
            "ptrue_within_pair_auc": interval(
                [row["ptrue_decomposition"]["within_auc"] for row in rows]
            ),
            "ptrue_between_pair_auc": interval(
                [row["ptrue_decomposition"]["between_auc"] for row in rows]
            ),
            "ptrue_within_contribution": interval(
                [row["ptrue_decomposition"]["within_contribution"] for row in rows]
            ),
            "ptrue_between_contribution": interval(
                [row["ptrue_decomposition"]["between_contribution"] for row in rows]
            ),
        }

    path = args.out / "within_class_pythia.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
