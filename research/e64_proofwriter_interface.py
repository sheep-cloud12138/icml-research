"""E64: explicit three-way epistemic interface on ProofWriter.

The data, split, order conditions, model, and optimizer match E60.  The only
change is the prompt interface: it names True/False/Uncertain and defines when
Uncertain is the correct answer.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from research.e58_proofwriter_order import (
    LABELS,
    LABEL_NAMES,
    canonical_premises,
    split_sentences,
)


INSTRUCTION = (
    "Task: decide whether the question is entailed by the premises.\n"
    "Answer True if the premises entail the question.\n"
    "Answer False if the premises entail its negation.\n"
    "Answer Uncertain if neither the question nor its negation is entailed.\n"
)


def render_explicit(theory: str, question: str, mode: str, rng: np.random.Generator) -> str:
    sentences = split_sentences(theory)
    if mode == "canonical":
        sentences = canonical_premises(sentences, "sort")
    elif mode == "random":
        sentences = [sentences[int(i)] for i in rng.permutation(len(sentences))]
    else:
        raise ValueError(mode)
    premises = "\n".join(f"- {sentence}" for sentence in sentences)
    return f"{INSTRUCTION}Premises:\n{premises}\nQuestion: {question}\nAnswer:"


def load_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_encodings(rows, mode, rng, tokenizer, device, max_length, render_fn=render_explicit):
    texts = [render_fn(row["theory"], row["question"], mode, rng) for row in rows]
    labels = torch.tensor([LABELS[row["answer"]] for row in rows], dtype=torch.long, device=device)
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {key: value.to(device) for key, value in enc.items()}, labels


def infer(backbone, head, rows, mode, variants, seed, tokenizer, device, max_length, batch_size=16, render_fn=render_explicit):
    rng = np.random.default_rng(seed)
    probs = []
    for _ in range(variants):
        enc, _ = make_encodings(rows, mode, rng, tokenizer, device, max_length, render_fn)
        batch_probs = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = {key: value[start:start + batch_size] for key, value in enc.items()}
                hidden = backbone(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                ).last_hidden_state
                lengths = batch["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device=device), lengths]
                batch_probs.append(torch.softmax(head(pooled.float()), dim=-1).cpu().numpy())
        probs.append(np.concatenate(batch_probs, axis=0))
    average = np.mean(probs, axis=0)
    labels = np.array([LABELS[row["answer"]] for row in rows])
    pred = average.argmax(axis=1)
    recalls = {name: float((pred[labels == label] == label).mean())
               for name, label in zip(LABEL_NAMES, (0, 1, 2))}
    return {
        "balanced": float(np.mean(list(recalls.values()))),
        "recalls": recalls,
        "unknown_to_false": float((pred[labels == 2] == 1).mean()),
        "pred": pred,
        "prob": average,
    }


def train_one(seed, train_rows, val_rows, mode, args, tokenizer, device, render_fn=render_explicit):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = AutoModel.from_pretrained(
        "models/pythia-70m", local_files_only=True, torch_dtype=torch.float32
    ).to(device)
    head = torch.nn.Linear(backbone.config.hidden_size, 3).to(device)
    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    best = None
    stale = 0
    rng = np.random.default_rng(seed + 5000)
    for epoch in range(args.epochs):
        examples = [render_fn(row["theory"], row["question"], mode, rng) for row in train_rows]
        labels = torch.tensor([LABELS[row["answer"]] for row in train_rows], dtype=torch.long, device=device)
        order = rng.permutation(len(examples))
        losses = []
        backbone.train()
        head.train()
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            enc = tokenizer(
                [examples[int(i)] for i in indices], padding=True, truncation=True,
                max_length=args.max_length, return_tensors="pt",
            )
            enc = {key: value.to(device) for key, value in enc.items()}
            hidden = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=device), lengths]
            target = labels[torch.as_tensor(indices, device=device)]
            logits = head(pooled.float())
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = infer(
            backbone, head, val_rows, mode, 1, args.eval_seed + epoch,
            tokenizer, device, args.max_length, render_fn=render_fn,
        )
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                          "val_balanced": val["balanced"]}), flush=True)
        if best is None or val["balanced"] > best[0]:
            best = (val["balanced"], copy.deepcopy(backbone.state_dict()), copy.deepcopy(head.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    backbone.load_state_dict(best[1])
    head.load_state_dict(best[2])
    return backbone, head, float(best[0])


def summarize(rows):
    out = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        out[condition] = {}
        for interface in ("canonical", "random"):
            metrics = [row["test"][interface] for row in selected]
            out[condition][interface] = {
                "n": len(metrics),
                "balanced": float(np.mean([m["balanced"] for m in metrics])),
                "balanced_sd": float(np.std([m["balanced"] for m in metrics], ddof=1)),
                "recalls": {name: float(np.mean([m["recalls"][name] for m in metrics])) for name in LABEL_NAMES},
                "unknown_to_false": float(np.mean([m["unknown_to_false"] for m in metrics])),
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("research/results/proofwriter_train_large.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("research/results/proofwriter_test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("research/results/e64_proofwriter_interface.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=8100)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_train = load_rows(args.train)
    test_rows = load_rows(args.test)
    rng = np.random.default_rng(20261102)
    by_label = defaultdict(list)
    for row in all_train:
        by_label[row["answer"]].append(row)
    train_rows, val_rows = [], []
    for label_rows in by_label.values():
        order = rng.permutation(len(label_rows))
        cut = int(0.8 * len(label_rows))
        train_rows.extend(label_rows[int(i)] for i in order[:cut])
        val_rows.extend(label_rows[int(i)] for i in order[cut:])
    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    conditions = {"RR_explicit": "random", "CR_explicit": "canonical"}
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    for condition, mode in conditions.items():
        for seed in args.seeds:
            backbone, head, val_bal = train_one(seed, train_rows, val_rows, mode, args, tokenizer, device)
            if args.checkpoint_dir is not None:
                torch.save(
                    {"backbone": backbone.state_dict(), "head": head.state_dict()},
                    args.checkpoint_dir / f"{condition}_seed{seed}.pt",
                )
            test = {
                interface: infer(
                    backbone, head, test_rows, interface, args.variants,
                    args.eval_seed + seed, tokenizer, device, args.max_length,
                )
                for interface in ("canonical", "random")
            }
            row = {
                "condition": condition,
                "seed": seed,
                "train_mode": mode,
                "val_balanced": val_bal,
                "test": test,
            }
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "test"}), flush=True)
            torch.cuda.empty_cache()
    payload = {
        "scope": "large balanced ProofWriter subset; explicit three-way epistemic interface",
        "instruction": INSTRUCTION,
        "seeds": args.seeds,
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "seed_counts": {label: sum(row["answer"] == label for row in train_rows) for label in LABELS},
        "summary": summarize(rows),
        "rows": [
            {**row, "test": {interface: {key: value for key, value in metric.items()
                                         if key not in ("pred", "prob")}
                             for interface, metric in row["test"].items()}}
            for row in rows
        ],
        "elapsed_seconds": time.perf_counter() - started,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
