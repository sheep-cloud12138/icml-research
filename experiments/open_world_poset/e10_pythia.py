"""E10: pretrained Pythia-70M replication of the mixed-evidence task."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .e1e import split_query_bank
from .e8 import build_partial_bank, sample_examples, split_prompt_bank
from .e14_uniform_generator import reassign_bank
from .poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    ARROW,
    BOS,
    CLOSED,
    EOS,
    FACT,
    NEG,
    OPEN,
    QUERY,
    SYM_OFFSET,
    balanced_examples,
    build_negative_four_bank,
)


def symbol(index: int) -> str:
    return chr(ord("a") + index - SYM_OFFSET)


def render(example) -> str:
    tokens = example.tokens
    mode = "OPEN" if tokens[1] == OPEN else "CLOSED"
    pieces = [mode]
    index = 2
    while tokens[index] == FACT:
        a = symbol(tokens[index + 1])
        relation = "!=" if tokens[index + 2] == NEG else "->"
        b = symbol(tokens[index + 3])
        pieces.append(f"{a} {relation} {b}")
        index += 4
    if tokens[index] != QUERY or tokens[index + 4] != EOS:
        raise ValueError("unexpected token layout")
    a = symbol(tokens[index + 1])
    b = symbol(tokens[index + 3])
    pieces.append(f"QUERY {a} -> {b}")
    return " | ".join(pieces)


def balanced_accuracy(pred, label):
    recalls = []
    for value in (TRUE, FALSE, UNKNOWN):
        selected = label == value
        if selected.any():
            recalls.append(float((pred[selected] == value).mean()))
    return float(np.mean(recalls))


def build_examples(args):
    posets4 = enumerate_posets(4)
    e1e_bank = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    e1e_train, e1e_val, e1e_test = split_query_bank(e1e_bank, 4)
    e8_bank = build_partial_bank(
        posets4,
        np.random.default_rng(8100),
        repeats=130 if args.smoke else 250,
        max_per_poset=400,
    )
    if args.split_by == "prompt":
        e8_train, e8_val, e8_test = split_prompt_bank(e8_bank)
    else:
        e8_train, e8_val, e8_test = split_query_bank(e8_bank, 4)
    if args.e8_generator == "uniform":
        rng = np.random.default_rng(9400)
        e8_train = reassign_bank(e8_train, rng)
        e8_val = reassign_bank(e8_val, rng)
        e8_test = reassign_bank(e8_test, rng)
    if args.smoke:
        n = 100
    else:
        n = args.train_per_label
    data_rng = np.random.default_rng(9300)
    e1e_train_examples = balanced_examples(
        e1e_train, tuple(range(16)), data_rng, n, 0
    )
    e8_train_examples = sample_examples(
        e8_train,
        data_rng,
        {
            (TRUE, None): n,
            (FALSE, None): n,
            (UNKNOWN, TRUE): n // 2,
            (UNKNOWN, FALSE): n // 2,
        },
        allow_repeats=True,
    )
    train = e1e_train_examples + e8_train_examples
    data_rng.shuffle(train)
    e1e_val_examples = balanced_examples(
        e1e_val, tuple(range(16)), data_rng, 100, 0
    )
    e8_val_examples = sample_examples(
        e8_val,
        data_rng,
        {
            (TRUE, None): 60 if args.split_by == "prompt" else 80,
            (FALSE, None): 240,
            (UNKNOWN, TRUE): 240,
            (UNKNOWN, FALSE): 300,
        },
    )
    val = e1e_val_examples + e8_val_examples
    data_rng.shuffle(val)
    e1e_test_examples = balanced_examples(
        e1e_test, tuple(range(16)), np.random.default_rng(21), 700, 0
    )
    e8_test_examples = sample_examples(
        e8_test,
        np.random.default_rng(8200),
        {
            (TRUE, None): 80 if args.split_by == "prompt" else 100,
            (FALSE, None): 500,
            (UNKNOWN, TRUE): 350,
            (UNKNOWN, FALSE): 350,
        },
    )
    return (
        train,
        val,
        e1e_train_examples,
        e8_train_examples,
        e8_val_examples,
        e1e_test_examples,
        e8_test_examples,
    )


def make_batches(items, tokenizer, batch_size, device, shuffle=False, rng=None):
    order = np.arange(len(items))
    if shuffle:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chosen = [items[int(index)] for index in order[start : start + batch_size]]
        encoded = tokenizer(
            [text for text, _ in chosen],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        labels = torch.tensor([label for _, label in chosen], dtype=torch.long)
        yield {
            key: value.to(device)
            for key, value in encoded.items()
        }, labels.to(device)


@torch.no_grad()
def evaluate(model, head, items, tokenizer, batch_size, device, collect_hidden=False):
    model.eval()
    head.eval()
    predictions = []
    probabilities = []
    labels = []
    hidden = []
    for encoded, target in make_batches(
        items, tokenizer, batch_size, device
    ):
        output = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )
        last = output.last_hidden_state
        lengths = encoded["attention_mask"].sum(dim=1) - 1
        pooled = last[torch.arange(last.shape[0], device=device), lengths]
        logits = head(pooled)
        probabilities.append(torch.softmax(logits, dim=-1).cpu())
        predictions.append(logits.argmax(dim=-1).cpu())
        labels.append(target.cpu())
        if collect_hidden:
            hidden.append(pooled.cpu())
    result = {
        "pred": torch.cat(predictions).numpy(),
        "prob": torch.cat(probabilities).numpy(),
        "label": torch.cat(labels).numpy(),
    }
    if collect_hidden:
        result["hidden"] = torch.cat(hidden).numpy()
    return result


def train_seed(seed, args, train_items, val_items, tokenizer, device, out):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device)
    head = nn.Linear(backbone.config.hidden_size, 3).to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(train_items) // args.batch_size + 1) * args.epochs)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=max(1, total_steps // 10)
    )
    best_state = None
    best_balanced = -1.0
    history = []
    rng = np.random.default_rng(seed + 100)
    for epoch in range(args.epochs):
        backbone.train()
        head.train()
        losses = []
        for encoded, target in make_batches(
            train_items,
            tokenizer,
            args.batch_size,
            device,
            shuffle=True,
            rng=rng,
        ):
            output = backbone(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            last = output.last_hidden_state
            lengths = encoded["attention_mask"].sum(dim=1) - 1
            pooled = last[torch.arange(last.shape[0], device=device), lengths]
            logits = head(pooled)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        val_result = evaluate(
            backbone, head, val_items, tokenizer, args.batch_size, device
        )
        val_balanced = balanced_accuracy(val_result["pred"], val_result["label"])
        val_acc = float((val_result["pred"] == val_result["label"]).mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_acc": val_acc,
                "val_balanced_acc": val_balanced,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if val_balanced > best_balanced:
            best_balanced = val_balanced
            best_state = {
                "backbone": copy.deepcopy(backbone.state_dict()),
                "head": copy.deepcopy(head.state_dict()),
            }
    backbone.load_state_dict(best_state["backbone"])
    head.load_state_dict(best_state["head"])
    torch.save(best_state, out / f"model_seed{seed}.pt")
    return backbone, head, history, best_balanced


def truth_probe(train_result, val_result, test_result):
    train_mask = train_result["label"] == UNKNOWN
    val_mask = val_result["label"] == UNKNOWN
    test_mask = test_result["label"] == UNKNOWN
    x_train = train_result["hidden"][train_mask]
    y_train = (train_result["closed_label"][train_mask] == TRUE).astype(int)
    x_val = val_result["hidden"][val_mask]
    y_val = (val_result["closed_label"][val_mask] == TRUE).astype(int)
    x_test = test_result["hidden"][test_mask]
    y_test = (test_result["closed_label"][test_mask] == TRUE).astype(int)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return None
    best = None
    for c_value in (0.01, 0.1, 1.0, 10.0):
        scaler = StandardScaler()
        probe = LogisticRegression(
            C=c_value, max_iter=3000, class_weight="balanced"
        )
        probe.fit(scaler.fit_transform(x_train), y_train)
        val_auc = roc_auc_score(y_val, probe.predict_proba(scaler.transform(x_val))[:, 1])
        if best is None or val_auc > best[0]:
            best = (val_auc, c_value, scaler, probe)
    val_auc, c_value, scaler, probe = best
    test_score = probe.predict_proba(scaler.transform(x_test))[:, 1]
    return {
        "selected_C": c_value,
        "val_auc": float(val_auc),
        "test_auc": float(roc_auc_score(y_test, test_score)),
    }


def summarize(result):
    pred = result["pred"]
    label = result["label"]
    out = {}
    for name, value in (("true", TRUE), ("false", FALSE), ("unknown", UNKNOWN)):
        selected = label == value
        out[f"{name}_acc"] = float((pred[selected] == value).mean())
        out[f"{name}_n"] = int(selected.sum())
    wrong = (label == UNKNOWN) & (pred != UNKNOWN)
    out["unknown_error_false_share"] = (
        float((pred[wrong] == FALSE).mean()) if wrong.any() else float("nan")
    )
    out["true_unknown_gap"] = out["true_acc"] - out["unknown_acc"]
    return out


def strata(result):
    out = {}
    for name, value in (("hidden_true", TRUE), ("hidden_false", FALSE)):
        mask = (result["label"] == UNKNOWN) & (result["label"] == value)
        # The model target is always UNKNOWN on these queries; the hidden label
        # is carried separately by the caller for E8.
        out[name] = int(mask.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e10_pilot"))
    ap.add_argument("--model", type=Path, default=Path("models/pythia-70m"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--train-per-label", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split-by", choices=("query", "prompt"), default="query")
    ap.add_argument(
        "--e8-generator", choices=("standard", "uniform"), default="standard"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    (
        train_examples,
        val_examples,
        e1e_train_examples,
        e8_train_examples,
        e8_val_examples,
        e1e_test_examples,
        e8_test_examples,
    ) = build_examples(args)
    train_items = [(render(example), int(example.label)) for example in train_examples]
    val_items = [(render(example), int(example.label)) for example in val_examples]
    e1e_test_items = [(render(example), int(example.label)) for example in e1e_test_examples]
    e8_test_items = [(render(example), int(example.label)) for example in e8_test_examples]
    e8_train_items = [
        (render(example), int(example.label), int(example.closed_label))
        for example in e8_train_examples
        if int(example.open_label) == UNKNOWN
    ]
    e8_val_items = [
        (render(example), int(example.label), int(example.closed_label))
        for example in e8_val_examples
        if int(example.open_label) == UNKNOWN
    ]
    print(
        json.dumps(
            {
                "train": len(train_items),
                "val": len(val_items),
                "e1e_test": len(e1e_test_items),
                "e8_test": len(e8_test_items),
                "e8_train_unknown": len(e8_train_items),
                "e8_val_unknown": len(e8_val_items),
            },
            indent=2,
        ),
        flush=True,
    )
    reports = []
    for seed in args.seeds:
        started = time.perf_counter()
        backbone, head, history, best_balanced = train_seed(
            seed, args, train_items, val_items, tokenizer, device, args.out
        )
        e1e_result = evaluate(
            backbone, head, e1e_test_items, tokenizer, args.batch_size, device
        )
        e8_result = evaluate(
            backbone,
            head,
            e8_test_items,
            tokenizer,
            args.batch_size,
            device,
            collect_hidden=True,
        )
        e8_train_result = evaluate(
            backbone,
            head,
            [(text, label) for text, label, _ in e8_train_items],
            tokenizer,
            args.batch_size,
            device,
            collect_hidden=True,
        )
        e8_val_result = evaluate(
            backbone,
            head,
            [(text, label) for text, label, _ in e8_val_items],
            tokenizer,
            args.batch_size,
            device,
            collect_hidden=True,
        )
        # Restore the hidden closed label for the unknown-only probe sets.
        e8_train_result["closed_label"] = np.array([x[2] for x in e8_train_items])
        e8_val_result["closed_label"] = np.array([x[2] for x in e8_val_items])
        e8_unknown = np.array([int(example.open_label) == UNKNOWN for example in e8_test_examples])
        hidden = np.array([int(example.closed_label) for example in e8_test_examples])
        e8_result["open_label"] = np.array([int(example.open_label) for example in e8_test_examples])
        e8_result["closed_label"] = hidden
        e8_summary = summarize(e8_result)
        # E8 hidden strata use the generating closed-world label, not the model target.
        e8_true = (e8_result["label"] == UNKNOWN) & (e8_result["closed_label"] == TRUE)
        e8_false = (e8_result["label"] == UNKNOWN) & (e8_result["closed_label"] == FALSE)
        e8_strata = {}
        for name, mask in (("hidden_true", e8_true), ("hidden_false", e8_false)):
            selected_pred = e8_result["pred"][mask]
            e8_strata[name] = {
                "n": int(mask.sum()),
                "true_rate": float((selected_pred == TRUE).mean()),
                "false_rate": float((selected_pred == FALSE).mean()),
                "unknown_rate": float((selected_pred == UNKNOWN).mean()),
            }
        probe = truth_probe(e8_train_result, e8_val_result, e8_result)
        report = {
            "seed": seed,
            "best_val_balanced_acc": best_balanced,
            "history": history,
            "e1e_test": summarize(e1e_result),
            "e8_test": e8_summary,
            "e8_unknown_true": e8_strata["hidden_true"],
            "e8_unknown_false": e8_strata["hidden_false"],
            "e8_false_rate_gap_false_minus_true": (
                e8_strata["hidden_false"]["false_rate"]
                - e8_strata["hidden_true"]["false_rate"]
            ),
            "e8_hidden_truth_probe": probe,
            "elapsed_seconds": time.perf_counter() - started,
        }
        reports.append(report)
        (args.out / "e10_partial.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    aggregate = {
        "n_seeds": len(reports),
        "mean_e1e_true": float(np.mean([r["e1e_test"]["true_acc"] for r in reports])),
        "mean_e1e_unknown": float(np.mean([r["e1e_test"]["unknown_acc"] for r in reports])),
        "mean_e1e_unknown_error_false_share": float(
            np.nanmean([r["e1e_test"]["unknown_error_false_share"] for r in reports])
        ),
        "mean_e8_hidden_true_false_rate": float(
            np.mean([r["e8_unknown_true"]["false_rate"] for r in reports])
        ),
        "mean_e8_hidden_false_false_rate": float(
            np.mean([r["e8_unknown_false"]["false_rate"] for r in reports])
        ),
        "mean_e8_false_rate_gap": float(
            np.mean([r["e8_false_rate_gap_false_minus_true"] for r in reports])
        ),
        "mean_e8_probe_auc": float(
            np.nanmean([r["e8_hidden_truth_probe"]["test_auc"] if r["e8_hidden_truth_probe"] else np.nan for r in reports])
        ),
    }
    (args.out / "e10_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
