"""E1: train a tiny Transformer on held-out poset isomorphism classes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .poset_data import FALSE, LABEL_NAMES, TRUE, UNKNOWN, enumerate_posets
from .seq_data import (
    TEST_CLASSES,
    TRAIN_CLASSES,
    VAL_CLASSES,
    Example,
    balanced_examples,
    build_five_element_bank,
    build_four_element_bank,
    five_element_examples,
    paired_examples,
)
from .tiny_model import TinyTransformer


def collate(examples: list[Example], device: torch.device):
    max_len = max(len(example.tokens) for example in examples)
    tokens = torch.zeros((len(examples), max_len), dtype=torch.long)
    mask = torch.ones((len(examples), max_len), dtype=torch.bool)
    labels = torch.zeros(len(examples), dtype=torch.long)
    for i, example in enumerate(examples):
        length = len(example.tokens)
        tokens[i, :length] = torch.tensor(example.tokens)
        mask[i, :length] = False
        labels[i] = example.label
    return tokens.to(device), mask.to(device), labels.to(device)


@torch.no_grad()
def evaluate(model, examples, device, collect_hidden=False):
    model.eval()
    predictions, probabilities, hiddens, pooled_hiddens = [], [], [], []
    for start in range(0, len(examples), 512):
        batch = examples[start : start + 512]
        tokens, mask, _ = collate(batch, device)
        logits, hidden, pooled = model(tokens, mask, return_hidden=True)
        probabilities.append(torch.softmax(logits, dim=-1).cpu())
        predictions.append(logits.argmax(dim=-1).cpu())
        if collect_hidden:
            hiddens.append(torch.stack([h.mean(dim=1).cpu() for h in hidden], dim=1))
            pooled_hiddens.append(pooled.cpu())
    out = {
        "pred": torch.cat(predictions).numpy(),
        "prob": torch.cat(probabilities).numpy(),
        "label": np.array([example.label for example in examples]),
        "mode": np.array([example.mode for example in examples]),
        "open_label": np.array([example.open_label for example in examples]),
        "closed_label": np.array([example.closed_label for example in examples]),
        "posterior": np.array([example.posterior_true for example in examples]),
        "iso_class": np.array([example.iso_class for example in examples]),
    }
    if collect_hidden:
        out["hidden_pooled"] = torch.cat(hiddens).numpy()
        out["pooled_hidden"] = torch.cat(pooled_hiddens).numpy()
    return out


def class_accuracy(pred, label, mask, cls):
    selected = mask & (label == cls)
    if not selected.any():
        return float("nan")
    return float((pred[selected] == cls).mean())


def summarize_eval(result):
    is_open = result["mode"] == 0
    is_closed = result["mode"] == 1
    true_acc = class_accuracy(result["pred"], result["label"], is_open, TRUE)
    false_acc = class_accuracy(result["pred"], result["label"], is_open, FALSE)
    unknown_acc = class_accuracy(result["pred"], result["label"], is_open, UNKNOWN)
    unknown_mask = is_open & (result["label"] == UNKNOWN)
    unknown_wrong = unknown_mask & (result["pred"] != UNKNOWN)
    wrong_preds = result["pred"][unknown_wrong]
    n_unknown_wrong = int(unknown_wrong.sum())
    false_share = float((wrong_preds == FALSE).mean()) if n_unknown_wrong else float("nan")
    confidence = result["prob"].max(axis=1)
    confusion = np.zeros((3, 3), dtype=int)
    for label, pred in zip(result["label"][is_open], result["pred"][is_open]):
        confusion[int(label), int(pred)] += 1
    return {
        "open_true_acc": true_acc,
        "open_false_acc": false_acc,
        "open_unknown_acc": unknown_acc,
        "true_unknown_gap": true_acc - unknown_acc,
        "closed_true_acc": class_accuracy(result["pred"], result["label"], is_closed, TRUE),
        "closed_false_acc": class_accuracy(result["pred"], result["label"], is_closed, FALSE),
        "open_confusion": confusion.tolist(),
        "unknown_error_count": n_unknown_wrong,
        "unknown_error_false_share": false_share,
        "unknown_confidence_all": float(confidence[unknown_mask].mean()),
        "unknown_confidence_incorrect": float(confidence[unknown_wrong].mean()) if n_unknown_wrong else float("nan"),
        "overall_acc": float((result["pred"] == result["label"]).mean()),
    }


def train_one(seed: int, args, train_examples, val_examples, device, rng):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyTransformer(
        vocab_size=16,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
        ff_width=args.ff_width,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    best_state = None
    best_val = float("inf")
    stale = 0
    history = []
    start_time = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_examples))
        total_loss = 0.0
        seen = 0
        for offset in range(0, len(order), args.batch_size):
            idx = order[offset : offset + args.batch_size]
            batch = [train_examples[int(i)] for i in idx]
            tokens, mask, labels = collate(batch, device)
            logits = model(tokens, mask)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss) * len(batch)
            seen += len(batch)
        scheduler.step()
        val_result = evaluate(model, val_examples, device)
        val_loss = float(
            -np.log(
                np.clip(
                    val_result["prob"][np.arange(len(val_examples)), val_result["label"]],
                    1e-9,
                    1.0,
                )
            ).mean()
        )
        val_acc = float((val_result["pred"] == val_result["label"]).mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, seen),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"seed={seed} epoch={epoch} train_loss={total_loss / max(1, seen):.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start_time
    return model, {"history": history, "best_val_loss": best_val, "train_seconds": elapsed}


def fit_probe(train_result, val_result, test_result):
    train_mask = train_result["mode"] == 0
    val_mask = val_result["mode"] == 0
    test_mask = test_result["mode"] == 0
    train_y = (train_result["open_label"][train_mask] == UNKNOWN).astype(int)
    val_y = (val_result["open_label"][val_mask] == UNKNOWN).astype(int)
    test_y = (test_result["open_label"][test_mask] == UNKNOWN).astype(int)
    train_x = train_result["hidden_pooled"][train_mask]
    val_x = val_result["hidden_pooled"][val_mask]
    test_x = test_result["hidden_pooled"][test_mask]
    trials = []
    for layer in range(train_x.shape[1]):
        for c_value in (0.01, 0.1, 1.0, 10.0):
            probe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c_value, max_iter=2000, class_weight="balanced"),
            )
            probe.fit(train_x[:, layer], train_y)
            val_auc = roc_auc_score(val_y, probe.predict_proba(val_x[:, layer])[:, 1])
            trials.append(
                {"layer": layer, "C": c_value, "val_auc": float(val_auc), "probe": probe}
            )
    best = max(trials, key=lambda item: item["val_auc"])
    test_auc = roc_auc_score(test_y, best["probe"].predict_proba(test_x[:, best["layer"]])[:, 1])
    return {
        "selected_layer": best["layer"],
        "selected_C": best["C"],
        "val_auc": best["val_auc"],
        "test_auc": float(test_auc),
        "trials": [{k: v for k, v in trial.items() if k != "probe"} for trial in trials],
    }


def paired_metrics(model, pairs, device):
    open_examples = [pair[0] for pair in pairs]
    closed_examples = [pair[1] for pair in pairs]
    open_result = evaluate(model, open_examples, device)
    closed_result = evaluate(model, closed_examples, device)
    open_pred = open_result["pred"]
    closed_pred = closed_result["pred"]
    closed_false = closed_result["closed_label"] == FALSE
    changed = open_pred != closed_pred
    correct_unknown_flip = (open_pred == UNKNOWN) & (closed_pred == FALSE)
    return {
        "n_incomparable_pairs": int(closed_false.sum()),
        "changed_fraction_closed_false": float(changed[closed_false].mean()),
        "unknown_to_false_fraction_closed_false": float(correct_unknown_flip[closed_false].mean()),
        "changed_fraction_all": float(changed.mean()),
        "open_unknown_prediction_fraction": float((open_pred == UNKNOWN).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e1"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train-open-per-label", type=int, default=2500)
    ap.add_argument("--train-closed-per-label", type=int, default=2500)
    ap.add_argument("--val-open-per-label", type=int, default=500)
    ap.add_argument("--val-closed-per-label", type=int, default=500)
    ap.add_argument("--test-open-per-label", type=int, default=800)
    ap.add_argument("--test-closed-per-label", type=int, default=800)
    ap.add_argument("--paired-per-label", type=int, default=400)
    ap.add_argument("--probe-open-per-label", type=int, default=1500)
    ap.add_argument("--five-per-label", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    posets = enumerate_posets(4)
    bank4 = build_four_element_bank(posets)
    data_rng = np.random.default_rng(20261101)
    train_examples = balanced_examples(
        bank4,
        TRAIN_CLASSES,
        data_rng,
        args.train_open_per_label,
        args.train_closed_per_label,
    )
    val_examples = balanced_examples(
        bank4,
        VAL_CLASSES,
        data_rng,
        args.val_open_per_label,
        args.val_closed_per_label,
    )
    test_examples = balanced_examples(
        bank4,
        TEST_CLASSES,
        data_rng,
        args.test_open_per_label,
        args.test_closed_per_label,
    )
    probe_train_examples = balanced_examples(
        bank4, TRAIN_CLASSES, np.random.default_rng(777), args.probe_open_per_label, 0
    )
    pairs = paired_examples(bank4, TEST_CLASSES, np.random.default_rng(888), args.paired_per_label)
    bank5 = build_five_element_bank(np.random.default_rng(999), n_posets=3000)
    test5_examples = five_element_examples(bank5, np.random.default_rng(1001), args.five_per_label)

    if args.smoke:
        train_examples = train_examples[:1000]
        val_examples = val_examples[:500]
        test_examples = test_examples[:300]
        probe_train_examples = probe_train_examples[:300]
        pairs = pairs[:60]
        test5_examples = test5_examples[:120]

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["device"] = str(device)
    config["train_size"] = len(train_examples)
    config["val_size"] = len(val_examples)
    config["test_size"] = len(test_examples)
    config["test5_size"] = len(test5_examples)
    config["pair_count"] = len(pairs)
    (args.out / "e1_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    seeds_report = []
    for seed in args.seeds:
        rng = np.random.default_rng(100 + seed)
        model, train_info = train_one(seed, args, train_examples, val_examples, device, rng)
        val_result = evaluate(model, val_examples, device, collect_hidden=True)
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        probe_train_result = evaluate(model, probe_train_examples, device, collect_hidden=True)
        probe = fit_probe(probe_train_result, val_result, test_result)
        pair_metrics = paired_metrics(model, pairs, device)
        test5_result = evaluate(model, test5_examples, device)
        test5_summary = summarize_eval(test5_result)
        seed_report = {
            "seed": seed,
            "train": train_info,
            "val": summarize_eval(val_result),
            "test": summarize_eval(test_result),
            "test5": test5_summary,
            "paired": pair_metrics,
            "probe": probe,
        }
        seed_report["prediction_checks"] = {
            "E1-P1_true_minus_unknown_ge_15pp": seed_report["test"]["true_unknown_gap"] >= 0.15,
            "E1-P2_unknown_errors_plurality_false": seed_report["test"]["unknown_error_false_share"] > 1 / 3,
            "E1-P3_pair_flip_ge_10pct": pair_metrics["changed_fraction_closed_false"] >= 0.10,
            "E1-P4_probe_auc_gt_0.65": probe["test_auc"] > 0.65,
            "E1-P5_gap_persists_and_shrinks_on_5": bool(
                0.0 < test5_summary["true_unknown_gap"] < seed_report["test"]["true_unknown_gap"]
            ),
            "E1-P6_wrong_unknown_confident_gt_0.5": seed_report["test"]["unknown_confidence_incorrect"] > 0.5,
        }
        seeds_report.append(seed_report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        with (args.out / "e1_partial.json").open("w", encoding="utf-8") as f:
            json.dump(seeds_report, f, indent=2)
        print(json.dumps(seed_report, indent=2), flush=True)

    checks = {}
    for key in seeds_report[0]["prediction_checks"]:
        checks[key] = sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
    passed = (
        checks["E1-P1_true_minus_unknown_ge_15pp"] >= 2
        and (
            checks["E1-P2_unknown_errors_plurality_false"] >= 2
            or checks["E1-P3_pair_flip_ge_10pct"] >= 2
        )
        and all(seed["test"]["open_true_acc"] > 0.60 for seed in seeds_report)
    )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_test": {
            key: float(np.nanmean([seed["test"][key] for seed in seeds_report]))
            for key in (
                "open_true_acc",
                "open_false_acc",
                "open_unknown_acc",
                "true_unknown_gap",
                "overall_acc",
            )
        },
        "std_test": {
            key: float(np.nanstd([seed["test"][key] for seed in seeds_report]))
            for key in (
                "open_true_acc",
                "open_false_acc",
                "open_unknown_acc",
                "true_unknown_gap",
                "overall_acc",
            )
        },
    }
    (args.out / "e1_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
