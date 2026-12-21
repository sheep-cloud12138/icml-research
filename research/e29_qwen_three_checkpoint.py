"""E29: reduced-bank Qwen checkpoints for the standard/balanced generators.

The seed-0 standard checkpoint is the saved E19 checkpoint.  All other
checkpoints use the same one-epoch, full-parameter bf16 fine-tuning recipe on
the frozen reduced bank.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from experiments.open_world_poset import e10_pythia
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from research.auc_decomposition import decompose_auc
from research.eval_qwen_smoke import evaluate_examples, fit_probe, macro_within_class
from research.paired_eval import paired_test_examples, summarize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct"
E19_CHECKPOINT = ROOT / "research" / "results" / "e19_qwen_smoke" / "model_seed0.pt"


def build_data(generator: str):
    args = SimpleNamespace(
        smoke=True,
        split_by="prompt",
        e8_generator=generator,
        train_per_label=1000,
    )
    return e10_pythia.build_examples(args)


def train_checkpoint(
    seed,
    model_dir,
    out_path,
    train_examples,
    tokenizer,
    batch_size,
    lr,
    epochs,
    device,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_examples) / batch_size)) * epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=max(1, total_steps // 10)
    )
    rng = np.random.default_rng(seed + 100)
    train_items = [
        (e10_pythia.render(example), int(example.label))
        for example in train_examples
    ]
    history = []
    for epoch in range(epochs):
        backbone.train()
        head.train()
        losses = []
        for encoded, target in e10_pythia.make_batches(
            train_items,
            tokenizer,
            batch_size,
            device,
            shuffle=True,
            rng=rng,
        ):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                output = backbone(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                )
                last = output.last_hidden_state
                lengths = encoded["attention_mask"].sum(dim=1) - 1
                pooled = last[
                    torch.arange(last.shape[0], device=device), lengths
                ]
                logits = head(pooled)
                loss = F.cross_entropy(logits.float(), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
        print(json.dumps(history[-1]), flush=True)
    state = {
        "backbone": {key: value.detach().cpu() for key, value in backbone.state_dict().items()},
        "head": {key: value.detach().cpu() for key, value in head.state_dict().items()},
    }
    torch.save(state, out_path)
    del optimizer, backbone, head
    torch.cuda.empty_cache()
    return history


def load_checkpoint(path, model_dir, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    backbone = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    backbone.load_state_dict(
        {key: value.float() for key, value in state["backbone"].items()}
    )
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
    head.load_state_dict({key: value.float() for key, value in state["head"].items()})
    backbone.eval()
    head.eval()
    return backbone, head


def label_accuracy(result):
    out = {}
    for name, value in (("true", TRUE), ("false", FALSE), ("unknown", UNKNOWN)):
        selected = result["label"] == value
        out[f"{name}_acc"] = float((result["pred"][selected] == value).mean())
        out[f"{name}_n"] = int(selected.sum())
    return out


def evaluate_seed(seed, checkpoint, model_dir, tokenizer, device, data, paired):
    _, _, _, e8_train, e8_val, _, e8_test = data
    checkpoint = checkpoint.resolve()
    backbone, head = load_checkpoint(checkpoint, model_dir, device)
    train_result = evaluate_examples(
        backbone, head, e8_train, tokenizer, 16, device
    )
    val_result = evaluate_examples(
        backbone, head, e8_val, tokenizer, 16, device
    )
    test_result = evaluate_examples(
        backbone, head, e8_test, tokenizer, 16, device
    )
    paired_result = evaluate_examples(
        backbone, head, paired, tokenizer, 16, device
    )

    val_auc, c_value, scaler, probe = fit_probe(train_result, val_result)
    test_mask = test_result["open_label"] == UNKNOWN
    test_labels = (test_result["closed_label"][test_mask] == TRUE).astype(int)
    probe_score = probe.predict_proba(
        scaler.transform(test_result["hidden"][test_mask])
    )[:, 1]
    ptrue_score = test_result["prob"][test_mask, TRUE]

    unknown_examples = [
        example for example in e8_test if int(example.open_label) == UNKNOWN
    ]
    keys = [
        tuple(canonical_features(example).astype(int).tolist())
        for example in unknown_examples
    ]
    by_class = defaultdict(set)
    for key, example in zip(keys, unknown_examples):
        by_class[key].add(int(example.closed_label))
    shared = {key for key, labels in by_class.items() if len(labels) == 2}
    probe_within, _ = macro_within_class(probe_score, test_labels, keys, shared)
    ptrue_within, _ = macro_within_class(ptrue_score, test_labels, keys, shared)

    return {
        "seed": seed,
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "standard_stratified": summarize(
            test_result["pred"], test_result["label"], test_result["closed_label"]
        ),
        "paired_prompts": summarize(
            paired_result["pred"], paired_result["label"], paired_result["closed_label"]
        ),
        "standard_label_accuracy": label_accuracy(test_result),
        "probe": {
            "val_auc": float(val_auc),
            "C": float(c_value),
            "overall_auc": float(roc_auc_score(test_labels, probe_score)),
            "within_class_auc": float(probe_within),
        },
        "ptrue": {
            "overall_auc": float(roc_auc_score(test_labels, ptrue_score)),
            "within_class_auc": float(ptrue_within),
        },
        "probe_decomposition": decompose_auc(probe_score, test_labels, keys),
        "ptrue_decomposition": decompose_auc(ptrue_score, test_labels, keys),
        "shared_classes": {
            "n_unknown_test": len(unknown_examples),
            "n_shared_classes": len(shared),
            "n_shared_rows": int(sum(key in shared for key in keys)),
            "n_shared_true": int(
                sum(key in shared and label == 1 for key, label in zip(keys, test_labels))
            ),
            "n_shared_false": int(
                sum(key in shared and label == 0 for key, label in zip(keys, test_labels))
            ),
        },
    }


def metric(rows, path):
    values = []
    for row in rows:
        value = row
        for part in path.split("."):
            value = value[part]
        values.append(float(value))
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": values,
    }


def aggregate(rows):
    paths = (
        "probe.overall_auc",
        "probe.within_class_auc",
        "ptrue.overall_auc",
        "ptrue.within_class_auc",
        "probe_decomposition.within_auc",
        "probe_decomposition.between_auc",
        "probe_decomposition.within_contribution",
        "probe_decomposition.between_contribution",
        "ptrue_decomposition.within_auc",
        "ptrue_decomposition.between_auc",
        "ptrue_decomposition.within_contribution",
        "ptrue_decomposition.between_contribution",
        "standard_stratified.delta",
        "standard_stratified.unknown_acc",
        "standard_stratified.false_share_committed",
        "standard_label_accuracy.true_acc",
        "standard_label_accuracy.false_acc",
        "paired_prompts.delta",
        "paired_prompts.unknown_acc",
        "paired_prompts.false_share_committed",
        "paired_prompts.commit_rate",
    )
    return {path: metric(rows, path) for path in paths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=ROOT / "research" / "results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--generators", nargs="+", choices=("standard", "uniform"), default=["standard", "uniform"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--reuse-standard-seed0", action="store_true", default=True)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    paired = paired_test_examples()

    for generator in args.generators:
        name = "standard" if generator == "standard" else "balanced"
        out_dir = args.out_root / f"e29_qwen_{name}_smoke"
        out_dir.mkdir(parents=True, exist_ok=True)
        data = build_data(generator)
        rows = []
        for seed in args.seeds:
            started = time.perf_counter()
            checkpoint = out_dir / f"model_seed{seed}.pt"
            history = None
            if generator == "standard" and seed == 0 and args.reuse_standard_seed0:
                checkpoint = E19_CHECKPOINT
                source = "E19"
            else:
                source = "e29"
                if args.eval_only:
                    if not checkpoint.exists():
                        raise FileNotFoundError(checkpoint)
                else:
                    history = train_checkpoint(
                        seed,
                        args.model,
                        checkpoint,
                        data[0],
                        tokenizer,
                        args.batch_size,
                        args.lr,
                        args.epochs,
                        device,
                    )
            row = evaluate_seed(
                seed, checkpoint, args.model, tokenizer, device, data, paired
            )
            row["checkpoint_source"] = source
            row["history"] = history
            row["elapsed_seconds"] = time.perf_counter() - started
            rows.append(row)
            (out_dir / f"e29_qwen_{name}.json").write_text(
                json.dumps({"generator": generator, "seeds": rows}, indent=2),
                encoding="utf-8",
            )
            print(json.dumps(row, indent=2), flush=True)
        output = {
            "generator": generator,
            "scope": "one epoch, 100 examples per training label, strict prompt split",
            "paired_test": "standard-bank paired prompts for both generators",
            "aggregate": aggregate(rows),
            "seeds": rows,
        }
        (out_dir / f"e29_qwen_{name}.json").write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        print(json.dumps(output["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
