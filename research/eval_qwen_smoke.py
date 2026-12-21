"""Formal post-hoc audit of the saved one-epoch Qwen smoke checkpoint."""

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
from research.paired_eval import paired_test_examples, summarize


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
CHECKPOINT = ROOT / "research" / "results" / "e19_qwen_smoke" / "model_seed0.pt"


def load_checkpoint(device: torch.device):
    state = torch.load(CHECKPOINT, map_location=device)
    backbone = AutoModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("research/results/e19_qwen_smoke/e19_qwen_smoke.json"),
    )
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data_args = argparse.Namespace(
        smoke=True,
        split_by="prompt",
        e8_generator="standard",
        train_per_label=1000,
    )
    _, _, _, e8_train, e8_val, _, e8_test = e10_pythia.build_examples(data_args)
    paired = paired_test_examples()
    backbone, head = load_checkpoint(device)

    train_result = evaluate_examples(
        backbone, head, e8_train, tokenizer, args.batch_size, device
    )
    val_result = evaluate_examples(
        backbone, head, e8_val, tokenizer, args.batch_size, device
    )
    test_result = evaluate_examples(
        backbone, head, e8_test, tokenizer, args.batch_size, device
    )
    paired_result = evaluate_examples(
        backbone, head, paired, tokenizer, args.batch_size, device
    )

    val_auc, c_value, scaler, probe = fit_probe(train_result, val_result)
    test_mask = test_result["open_label"] == UNKNOWN
    test_labels = (test_result["closed_label"][test_mask] == TRUE).astype(int)
    probe_score = probe.predict_proba(
        scaler.transform(test_result["hidden"][test_mask])
    )[:, 1]
    ptrue_score = test_result["prob"][test_mask, TRUE]

    unknown_examples = [example for example in e8_test if int(example.open_label) == UNKNOWN]
    keys = [tuple(canonical_features(example).astype(int).tolist()) for example in unknown_examples]
    by_class = defaultdict(set)
    for key, example in zip(keys, unknown_examples):
        by_class[key].add(int(example.closed_label))
    shared = {key for key, labels in by_class.items() if len(labels) == 2}
    probe_within, probe_classes = macro_within_class(
        probe_score, test_labels, keys, shared
    )
    ptrue_within, ptrue_classes = macro_within_class(
        ptrue_score, test_labels, keys, shared
    )

    output = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "model": "Qwen2.5-0.5B-Instruct",
        "scope": "one seed, one epoch, 100 examples per training label; post-hoc audit",
        "standard_stratified": summarize(
            test_result["pred"], test_result["label"], test_result["closed_label"]
        ),
        "paired_prompts": summarize(
            paired_result["pred"], paired_result["label"], paired_result["closed_label"]
        ),
        "probe": {
            "val_auc": float(val_auc),
            "C": float(c_value),
            "overall_auc": float(roc_auc_score(test_labels, probe_score)),
            "within_class_auc": probe_within,
            "within_class_values": probe_classes,
        },
        "ptrue": {
            "overall_auc": float(roc_auc_score(test_labels, ptrue_score)),
            "within_class_auc": ptrue_within,
            "within_class_values": ptrue_classes,
        },
        "shared_classes": {
            "n_unknown_test": len(unknown_examples),
            "n_shared_classes": len(shared),
            "n_shared_rows": sum(key in shared for key in keys),
            "n_shared_true": int(
                sum(key in shared and label == 1 for key, label in zip(keys, test_labels))
            ),
            "n_shared_false": int(
                sum(key in shared and label == 0 for key, label in zip(keys, test_labels))
            ),
        },
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
