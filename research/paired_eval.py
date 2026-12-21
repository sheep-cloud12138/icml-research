"""Cross-evaluate trained models on stratified and prompt-paired tests."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset.e1 import evaluate as evaluate_tiny
from experiments.open_world_poset.e8 import build_partial_bank, split_prompt_bank
from experiments.open_world_poset.e8_analysis import build_examples as build_standard_examples
from experiments.open_world_poset.e10_pythia import (
    build_examples as build_pythia_examples,
    evaluate as evaluate_pythia,
    render,
)
from experiments.open_world_poset.e14_uniform_generator import build_examples as build_balanced_examples
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.seq_data import encode
from experiments.open_world_poset.tiny_model import TinyTransformer


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
SEEDS = tuple(range(5))


def paired_test_examples(n_prompts: int = 350):
    bank = build_partial_bank(
        enumerate_posets(4),
        np.random.default_rng(8100),
        repeats=250,
        max_per_poset=400,
    )
    _, _, test_bank = split_prompt_bank(bank)
    pool = [template for template in test_bank if template.open_label == UNKNOWN]
    rng = np.random.default_rng(12345)
    indices = rng.choice(len(pool), size=n_prompts, replace=False)
    examples = []
    for index in indices:
        template = pool[int(index)]
        base = encode(template, 0, rng)
        examples.append(replace(base, closed_label=TRUE))
        examples.append(replace(base, closed_label=FALSE))
    return examples


def summarize(pred, label, closed):
    mask = label == UNKNOWN
    pred = pred[mask]
    closed = closed[mask]
    committed = pred != UNKNOWN
    out = {
        "n": int(mask.sum()),
        "unknown_acc": float((pred == UNKNOWN).mean()),
        "commit_rate": float(committed.mean()),
        "false_share_committed": float((pred[committed] == FALSE).mean())
        if committed.any()
        else float("nan"),
    }
    for name, value in (("hidden_true", TRUE), ("hidden_false", FALSE)):
        selected = closed == value
        chosen = pred[selected]
        chosen_committed = chosen != UNKNOWN
        out[name] = {
            "n": int(selected.sum()),
            "false_rate": float((chosen == FALSE).mean()),
            "true_rate": float((chosen == TRUE).mean()),
            "unknown_rate": float((chosen == UNKNOWN).mean()),
            "commit_false": float((chosen[chosen_committed] == FALSE).mean())
            if chosen_committed.any()
            else float("nan"),
        }
    out["delta"] = out["hidden_false"]["false_rate"] - out["hidden_true"]["false_rate"]
    out["commit_gap"] = out["hidden_false"]["commit_false"] - out["hidden_true"]["commit_false"]
    return out


def aggregate(rows):
    keys = (
        "unknown_acc",
        "commit_rate",
        "false_share_committed",
        "delta",
        "commit_gap",
    )
    out = {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "std": float(np.std([row[key] for row in rows], ddof=1)),
            "values": [float(row[key]) for row in rows],
        }
        for key in keys
    }
    for stratum in ("hidden_true", "hidden_false"):
        for key in ("false_rate", "commit_false"):
            out[f"{stratum}_{key}"] = {
                "mean": float(np.mean([row[stratum][key] for row in rows])),
                "std": float(np.std([row[stratum][key] for row in rows], ddof=1)),
                "values": [float(row[stratum][key]) for row in rows],
            }
    return out


def load_tiny(path, seed, device):
    model = TinyTransformer(
        vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    model.load_state_dict(torch.load(path / f"model_seed{seed}.pt", map_location=device))
    model.eval()
    return model


def tiny_cross_eval(device):
    _, _, standard_test = build_standard_examples("prompt")
    _, _, balanced_test = build_balanced_examples(0)
    paired = paired_test_examples()
    definitions = {
        "tiny_standard": RESULTS / "e17_standard5_pat8",
        "tiny_balanced_prompt": RESULTS / "e17_uniform5_pat8",
    }
    output = {}
    for name, directory in definitions.items():
        per_test = {}
        for test_name, examples in (
            ("standard_stratified", standard_test),
            ("paired_prompts", paired),
            ("balanced_stratified", balanced_test),
        ):
            rows = []
            for seed in SEEDS:
                model = load_tiny(directory, seed, device)
                result = evaluate_tiny(model, examples, device)
                rows.append(
                    summarize(result["pred"], result["label"], result["closed_label"])
                )
            per_test[test_name] = {"aggregate": aggregate(rows), "seeds": rows}
        output[name] = per_test
    return output


def pythia_items(examples):
    return [(render(example), int(example.label)) for example in examples]


def load_pythia(path, seed, device):
    state = torch.load(path / f"model_seed{seed}.pt", map_location=device)
    backbone = AutoModel.from_pretrained(
        ROOT / "models" / "pythia-70m",
        local_files_only=True,
    ).to(device)
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
    backbone.load_state_dict(state["backbone"])
    head.load_state_dict(state["head"])
    backbone.eval()
    head.eval()
    return backbone, head


def pythia_cross_eval(device):
    args = SimpleNamespace(
        smoke=False,
        split_by="prompt",
        train_per_label=1000,
        e8_generator="standard",
    )
    standard_examples = build_pythia_examples(args)[-1]
    paired_examples_data = paired_test_examples()
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "models" / "pythia-70m", local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    definitions = {
        "pythia_standard": RESULTS / "e17_pythia_standard5",
        "pythia_balanced_prompt": RESULTS / "e17_pythia_uniform5",
    }
    output = {}
    for name, directory in definitions.items():
        per_test = {}
        for test_name, examples in (
            ("standard_stratified", standard_examples),
            ("paired_prompts", paired_examples_data),
        ):
            items = pythia_items(examples)
            labels = np.array([int(example.label) for example in examples])
            hidden = np.array([int(example.closed_label) for example in examples])
            rows = []
            for seed in SEEDS:
                backbone, head = load_pythia(directory, seed, device)
                result = evaluate_pythia(
                    backbone, head, items, tokenizer, 64, device
                )
                rows.append(summarize(result["pred"], labels, hidden))
            per_test[test_name] = {"aggregate": aggregate(rows), "seeds": rows}
        output[name] = per_test
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "e18_paired_eval.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "tiny": tiny_cross_eval(device),
        "pythia": pythia_cross_eval(device),
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
