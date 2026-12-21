"""E58: premise-order external check on the balanced OWA ProofWriter subset.

The synthetic experiments vary both fact order and symbol names.  This external
check isolates the first coordinate: premises are natural-language facts and
rules from ProofWriter, entity names are left unchanged, and only the order of
the premises is canonicalized or randomized.  Train and test theories are
disjoint in the released split.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


LABELS = {"True": 0, "False": 1, "Uncertain": 2}
LABEL_NAMES = ("TRUE", "FALSE", "UNKNOWN")


def split_sentences(theory: str) -> list[str]:
    pieces = [piece.strip() for piece in theory.split(". ") if piece.strip()]
    return [piece if piece.endswith(".") else piece + "." for piece in pieces]


def canonical_premises(sentences: list[str], rule_mode: str = "sort") -> list[str]:
    facts = [sentence for sentence in sentences if not sentence.startswith("If ")]
    rules = [sentence for sentence in sentences if sentence.startswith("If ")]
    if rule_mode == "sort":
        rules = sorted(rules)
    elif rule_mode != "keep":
        raise ValueError(rule_mode)
    return sorted(facts) + rules


def order_sentences(
    sentences: list[str], mode: str, rng: np.random.Generator, rule_mode: str = "sort"
) -> list[str]:
    if mode == "canonical":
        return canonical_premises(sentences, rule_mode)
    if mode == "random":
        order = rng.permutation(len(sentences))
        return [sentences[int(i)] for i in order]
    raise ValueError(mode)


def render_prompt(
    theory: str, question: str, mode: str, rng: np.random.Generator,
    rule_mode: str = "sort",
) -> str:
    sentences = order_sentences(split_sentences(theory), mode, rng, rule_mode)
    premises = "\n".join(f"- {sentence}" for sentence in sentences)
    return f"Premises:\n{premises}\nQuestion: {question}\nAnswer:"


def load_rows(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def make_encodings(rows, mode, rng, tokenizer, device, max_length, rule_mode="sort"):
    texts = [
        render_prompt(row["theory"], row["question"], mode, rng, rule_mode)
        for row in rows
    ]
    labels = torch.tensor([LABELS[row["answer"]] for row in rows], dtype=torch.long, device=device)
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {key: value.to(device) for key, value in enc.items()}, labels


def infer(
    backbone, head, rows, mode, variants, seed, tokenizer, device, max_length,
    rule_mode="sort", batch_size=16,
):
    rng = np.random.default_rng(seed)
    probs = []
    for _ in range(variants):
        enc, _ = make_encodings(
            rows, mode, rng, tokenizer, device, max_length, rule_mode
        )
        batch_probs = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = {key: value[start:start + batch_size] for key, value in enc.items()}
                hidden = backbone(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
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


def train_one(seed, train_rows, val_rows, mode, rule_mode, args, tokenizer, device):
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
        examples = [
            render_prompt(row["theory"], row["question"], mode, rng, rule_mode)
            for row in train_rows
        ]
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
            hidden = backbone(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            ).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=device), lengths]
            target = labels[torch.as_tensor(indices, device=device)]
            logits = head(pooled.float())
            loss = F.cross_entropy(logits, target)
            if args.unknown_margin_weight > 0:
                ambiguous = target == 2
                if ambiguous.any():
                    committed = torch.maximum(logits[ambiguous, 0], logits[ambiguous, 1])
                    margin_loss = F.relu(
                        committed - logits[ambiguous, 2] + args.margin
                    ).mean()
                    loss = loss + args.unknown_margin_weight * margin_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 1.0
            )
            optimizer.step()
            losses.append(float(loss.detach()))
        val = infer(
            backbone, head, val_rows, mode, 1, args.eval_seed + epoch,
            tokenizer, device, args.max_length, rule_mode,
        )
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                          "val_balanced": val["balanced"]}), flush=True)
        if best is None or val["balanced"] > best[0]:
            best = (
                val["balanced"],
                copy.deepcopy(backbone.state_dict()),
                copy.deepcopy(head.state_dict()),
            )
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    backbone.load_state_dict(best[1])
    head.load_state_dict(best[2])
    return backbone, head, float(best[0])


def summarize(rows):
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    out = {}
    for condition, selected in by_condition.items():
        out[condition] = {}
        for interface in ("canonical", "random"):
            out[condition][interface] = {
                key: float(np.mean([row["test"][interface][key] for row in selected]))
                for key in ("balanced", "unknown_to_false")
            }
            out[condition][interface]["recalls"] = {
                name: float(np.mean([row["test"][interface]["recalls"][name] for row in selected]))
                for name in LABEL_NAMES
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("research/results/proofwriter_train.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("research/results/proofwriter_test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("research/results/e58_proofwriter_order.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=8100)
    parser.add_argument("--unknown-margin-weight", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--rule-mode", choices=("auto", "sort", "keep"), default="auto")
    parser.add_argument(
        "--conditions", nargs="+", choices=("RR", "CR", "CF"), default=("RR", "CR")
    )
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
    conditions = {
        "RR": ("random", "sort"),
        "CR": ("canonical", "sort"),
        "CF": ("canonical", "keep"),
    }
    rows = []
    for condition in args.conditions:
        mode, rule_mode = conditions[condition]
        if args.rule_mode != "auto":
            rule_mode = args.rule_mode
        for seed in args.seeds:
            backbone, head, val_bal = train_one(
                seed, train_rows, val_rows, mode, rule_mode, args, tokenizer, device
            )
            test = {
                interface: infer(
                    backbone, head, test_rows, interface, args.variants,
                    args.eval_seed + seed, tokenizer, device, args.max_length,
                    rule_mode,
                )
                for interface in ("canonical", "random")
            }
            row = {
                "condition": condition,
                "seed": seed,
                "train_mode": mode,
                "rule_mode": rule_mode,
                "val_balanced": val_bal,
                "test": test,
            }
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "test"}), flush=True)
    payload = {
        "scope": "balanced ProofWriter OWA subset; premise order only; entity names fixed",
        "config": {key: value for key, value in vars(args).items() if key not in ("train", "test", "out")},
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "seed_counts": {label: sum(row["answer"] == label for row in train_rows) for label in LABELS},
        "summary": summarize(rows),
        "rows": [
            {**row, "test": {interface: {key: value for key, value in metric.items()
                                         if key not in ("pred", "prob")}
                             for interface, metric in row["test"].items()}}
            for row in rows
        ],
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
