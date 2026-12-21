"""E67: probe UNKNOWN-vs-FALSE in the frozen E65 ProofWriter checkpoints."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from research.e64_proofwriter_interface import LABELS, load_rows, render_explicit
from research.e66_proofwriter_canonical_names import load_checkpoint


def split_rows(path: Path):
    rows = load_rows(path)
    rng = np.random.default_rng(20261102)
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["answer"]].append(row)
    train, val = [], []
    for label_rows in by_label.values():
        order = rng.permutation(len(label_rows))
        cut = int(0.8 * len(label_rows))
        train.extend(label_rows[int(i)] for i in order[:cut])
        val.extend(label_rows[int(i)] for i in order[cut:])
    return train, val


@torch.inference_mode()
def collect(backbone, head, rows, mode, tokenizer, device, max_length, seed, variants=1):
    rng = np.random.default_rng(seed)
    feature_sets, probability_sets = [], []
    labels = np.array([LABELS[row["answer"]] for row in rows])
    for _ in range(variants):
        texts = [render_explicit(row["theory"], row["question"], mode, rng) for row in rows]
        enc = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length,
            return_tensors="pt",
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        features, probabilities = [], []
        for start in range(0, len(rows), 32):
            batch = {key: value[start:start + 32] for key, value in enc.items()}
            output = backbone(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                output_hidden_states=True,
            )
            lengths = batch["attention_mask"].sum(dim=1) - 1
            index = torch.arange(batch["input_ids"].shape[0], device=device)
            layer3 = output.hidden_states[3][index, lengths]
            last = output.last_hidden_state[index, lengths]
            features.append(layer3.float().cpu().numpy())
            probabilities.append(torch.softmax(head(last.float()), dim=-1).cpu().numpy())
        feature_sets.append(np.concatenate(features, axis=0))
        probability_sets.append(np.concatenate(probabilities, axis=0))
    return np.mean(feature_sets, axis=0), np.mean(probability_sets, axis=0), labels


def fit_probe(train_features, train_labels, val_features, val_labels):
    selected = (train_labels == 1) | (train_labels == 2)
    x_train = train_features[selected]
    y_train = (train_labels[selected] == 2).astype(int)
    selected_val = (val_labels == 1) | (val_labels == 2)
    x_val = val_features[selected_val]
    y_val = (val_labels[selected_val] == 2).astype(int)
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value, class_weight="balanced", max_iter=2000, solver="liblinear"
            ),
        )
        clf.fit(x_train, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(x_val)[:, 1])
        if best is None or auc > best[0]:
            best = (float(auc), c_value, clf)
    return best


def binary_auc(labels, scores):
    selected = (labels == 1) | (labels == 2)
    return float(roc_auc_score((labels[selected] == 2).astype(int), scores[selected]))


def base_recalls(probabilities, labels):
    pred = probabilities.argmax(axis=1)
    return {
        name: float((pred[labels == label] == label).mean())
        for name, label in (("TRUE", 0), ("FALSE", 1), ("UNKNOWN", 2))
    }


def select_gate(val_probabilities, val_scores, val_labels, max_false_drop=0.05):
    base_pred = val_probabilities.argmax(axis=1)
    base_false = float((base_pred[val_labels == 1] == 1).mean())
    best = None
    for threshold in np.unique(val_scores):
        pred = base_pred.copy()
        pred[(pred == 1) & (val_scores >= threshold)] = 2
        false_recall = float((pred[val_labels == 1] == 1).mean())
        unknown_recall = float((pred[val_labels == 2] == 2).mean())
        if false_recall >= base_false - max_false_drop:
            candidate = (unknown_recall, false_recall, float(threshold))
            if best is None or candidate[0] > best[0]:
                best = candidate
    return best if best is not None else (0.0, base_false, float("inf"))


def apply_gate(probabilities, scores, threshold):
    pred = probabilities.argmax(axis=1)
    pred[(pred == 1) & (scores >= threshold)] = 2
    return pred


def evaluate(backbone, head, rows, mode, tokenizer, device, max_length, seed):
    features, probabilities, labels = collect(
        backbone, head, rows, mode, tokenizer, device, max_length, seed
    )
    return features, probabilities, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("research/results/proofwriter_train_large.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("research/results/proofwriter_test.jsonl"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("research/results/e65_checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("research/results/e67_proofwriter_probe.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--variants", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows, val_rows = split_rows(args.train)
    test_rows = load_rows(args.test)
    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    rows = []
    started = __import__("time").perf_counter()
    for condition, mode in (("RR_names", "random"), ("CR_names", "canonical")):
        for seed in args.seeds:
            path = args.checkpoint_dir / f"{condition}_seed{seed}.pt"
            backbone, head = load_checkpoint(path, device)
            train_features, _, train_labels = evaluate(
                backbone, head, train_rows, mode, tokenizer, device,
                args.max_length, 7000 + seed,
            )
            val_features, val_probabilities, val_labels = evaluate(
                backbone, head, val_rows, mode, tokenizer, device,
                args.max_length, 7100 + seed,
            )
            val_auc, c_value, probe = fit_probe(
                train_features, train_labels, val_features, val_labels
            )
            outputs = {}
            for interface, interface_mode in (
                ("canonical", "canonical"), ("random", "random")
            ):
                test_features, test_probabilities, test_labels = evaluate(
                    backbone, head, test_rows, interface_mode, tokenizer, device,
                    args.max_length, 7200 + seed,
                )
                scores = probe.predict_proba(test_features)[:, 1]
                _, _, threshold = select_gate(
                    val_probabilities, probe.predict_proba(val_features)[:, 1],
                    val_labels, max_false_drop=0.05,
                )
                gated = apply_gate(test_probabilities, scores, threshold)
                outputs[interface] = {
                    "probe_auc": binary_auc(test_labels, scores),
                    "model_auc": binary_auc(test_labels, test_probabilities[:, 2]),
                    "base_recalls": base_recalls(test_probabilities, test_labels),
                    "gate_threshold": float(threshold),
                    "gate_recalls": {
                        name: float((gated[test_labels == label] == label).mean())
                        for name, label in (("TRUE", 0), ("FALSE", 1), ("UNKNOWN", 2))
                    },
                    "gate_balanced": float(np.mean([
                        (gated[test_labels == label] == label).mean()
                        for label in (0, 1, 2)
                    ])),
                }
            rows.append({
                "condition": condition,
                "seed": seed,
                "val_probe_auc": val_auc,
                "probe_C": float(c_value),
                "test": outputs,
            })
            print(json.dumps({"condition": condition, "seed": seed, "val_probe_auc": val_auc}), flush=True)
            torch.cuda.empty_cache()
    summary = {}
    for condition in ("RR_names", "CR_names"):
        selected = [row for row in rows if row["condition"] == condition]
        summary[condition] = {}
        for interface in ("canonical", "random"):
            summary[condition][interface] = {
                "probe_auc": float(np.mean([row["test"][interface]["probe_auc"] for row in selected])),
                "model_auc": float(np.mean([row["test"][interface]["model_auc"] for row in selected])),
                "base_recalls": {
                    name: float(np.mean([row["test"][interface]["base_recalls"][name] for row in selected]))
                    for name in ("TRUE", "FALSE", "UNKNOWN")
                },
                "gate_balanced": float(np.mean([row["test"][interface]["gate_balanced"] for row in selected])),
                "gate_recalls": {
                    name: float(np.mean([row["test"][interface]["gate_recalls"][name] for row in selected]))
                    for name in ("TRUE", "FALSE", "UNKNOWN")
                },
            }
    payload = {
        "scope": "E65 checkpoints; final-token layer-3 UNKNOWN-vs-FALSE probe",
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "seeds": args.seeds,
        "summary": summary,
        "rows": rows,
        "elapsed_seconds": __import__("time").perf_counter() - started,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
