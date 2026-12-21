"""E72: natural-language premise-order test on FOLIO.

The official train split is used for fitting and model selection; the official
validation split is held out as an external test.  Only premise order changes:
entity names remain natural-language constants.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


LABELS = {"True": 0, "False": 1, "Uncertain": 2, "Unknown": 2}


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "premises": [str(p).strip() for p in row["premises"]],
                    "conclusion": str(row["conclusion"]).strip(),
                    "label": LABELS[row["label"]],
                    "group": str(row.get("story_id", f"sample-{len(rows)}")),
                }
            )
    return rows


def render(row, order: str, rng: random.Random | None = None) -> str:
    premises = list(row["premises"])
    if order == "canonical":
        premises.sort(key=lambda s: " ".join(s.lower().split()))
    elif order == "random":
        if rng is None:
            rng = random.Random(0)
        rng.shuffle(premises)
    else:
        raise ValueError(order)
    body = "\n".join(f"- {p}" for p in premises)
    return (
        "Read the premises and answer whether the conclusion is forced true, "
        "forced false, or not determined.\n"
        f"Premises:\n{body}\n"
        f"Conclusion: {row['conclusion']}\n"
        "Answer with TRUE, FALSE, or UNKNOWN.\nAnswer:"
    )


def make_batches(rows, order, tokenizer, batch_size, device, shuffle=False, seed=0):
    order_idx = list(range(len(rows)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order_idx)
    for start in range(0, len(order_idx), batch_size):
        batch = [rows[i] for i in order_idx[start : start + batch_size]]
        rng_order = random.Random(seed + start)
        texts = [render(r, order, rng_order) for r in batch]
        enc = tokenizer(
            texts, padding=True, truncation=True, max_length=512,
            return_tensors="pt",
        )
        yield (
            {k: v.to(device) for k, v in enc.items()},
            torch.tensor([r["label"] for r in batch], device=device),
        )


@torch.inference_mode()
def evaluate(backbone, head, rows, order, tokenizer, device, variants=4):
    if not rows:
        return {"balanced": float("nan"), "true": float("nan"),
                "false": float("nan"), "unknown": float("nan"), "n": 0}
    all_probs = []
    for variant in range(variants):
        probs = []
        for enc, y in make_batches(
            rows, order, tokenizer, 64, device, shuffle=False, seed=9100 + variant
        ):
            out = backbone(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            ).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = out[torch.arange(out.shape[0], device=device), lengths]
            probs.append(torch.softmax(head(pooled.float()), dim=-1).cpu().numpy())
        all_probs.append(np.concatenate(probs))
    probs = np.stack(all_probs, axis=0).mean(axis=0)
    pred = probs.argmax(axis=1)
    y = np.array([r["label"] for r in rows])
    recalls = {}
    for name, index in (("true", 0), ("false", 1), ("unknown", 2)):
        mask = y == index
        recalls[name] = float((pred[mask] == index).mean()) if mask.any() else float("nan")
    return {
        **recalls,
        "balanced": float(np.mean([recalls[k] for k in ("true", "false", "unknown")])),
        "n": int(len(rows)),
    }


def train(seed, train_rows, val_rows, train_order, tokenizer, device, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    backbone = AutoModel.from_pretrained(
        "models/pythia-70m", local_files_only=True, torch_dtype=torch.float32
    ).to(device)
    head = torch.nn.Linear(backbone.config.hidden_size, 3).to(device)
    opt = torch.optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    best = None
    stale = 0
    for epoch in range(args.epochs):
        backbone.train()
        head.train()
        losses = []
        for enc, y in make_batches(
            train_rows, train_order, tokenizer, args.batch_size, device,
            shuffle=True, seed=seed * 1000 + epoch,
        ):
            out = backbone(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            ).last_hidden_state
            lengths = enc["attention_mask"].sum(dim=1) - 1
            pooled = out[torch.arange(out.shape[0], device=device), lengths]
            loss = F.cross_entropy(head(pooled), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 1.0
            )
            opt.step()
            losses.append(float(loss.detach()))
        val = evaluate(backbone, head, val_rows, train_order, tokenizer, device, variants=1)
        print(json.dumps({"seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                          "val_bal": val["balanced"]}), flush=True)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("research/data/FOLIO/data/v0.0/folio-train.jsonl"))
    ap.add_argument("--test", type=Path, default=Path("research/data/FOLIO/data/v0.0/folio-validation.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("research/results/e72_folio_order.json"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_all = read_jsonl(args.train)
    test_rows = read_jsonl(args.test)
    groups = sorted({r["group"] for r in train_all})
    rng = random.Random(20261104)
    rng.shuffle(groups)
    val_groups = set(groups[: max(1, len(groups) // 5)])
    train_rows = [r for r in train_all if r["group"] not in val_groups]
    val_rows = [r for r in train_all if r["group"] in val_groups]
    # FOLIO validation has no story_id. Treat each example as a distinct group;
    # the official split is already story-disjoint from the training file.

    tokenizer = AutoTokenizer.from_pretrained("models/pythia-70m", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rows = []
    for condition in ("canonical", "random"):
        for seed in args.seeds:
            backbone, head, val_bal = train(
                seed, train_rows, val_rows, condition, tokenizer, device, args
            )
            test = {}
            for interface in ("canonical", "random"):
                test[interface] = evaluate(
                    backbone, head, test_rows, interface, tokenizer, device,
                    variants=1 if interface == "canonical" else 4,
                )
            rows.append({
                "condition": condition,
                "seed": seed,
                "val_balanced": val_bal,
                "test": test,
            })
            print(json.dumps(rows[-1]), flush=True)

    summary = {}
    for condition in ("canonical", "random"):
        selected = [r for r in rows if r["condition"] == condition]
        summary[condition] = {}
        for interface in ("canonical", "random"):
            summary[condition][interface] = {
                key: float(np.mean([r["test"][interface][key] for r in selected]))
                for key in ("balanced", "true", "false", "unknown")
            }

    cc = summary["canonical"]["canonical"]
    rr = summary["random"]["canonical"]
    by_seed = {
        condition: {r["seed"]: r["test"]["canonical"]["balanced"] for r in rows
                    if r["condition"] == condition}
        for condition in ("canonical", "random")
    }
    paired = {
        seed: by_seed["canonical"][seed] - by_seed["random"][seed]
        for seed in by_seed["canonical"]
    }
    status = {
        "E72-P1": bool(cc["balanced"] >= 0.40 and rr["balanced"] >= 0.40),
        "E72-P2": bool(cc["balanced"] - rr["balanced"] >= 0.05),
        "E72-P3": bool(cc["unknown"] - rr["unknown"] >= 0.08),
        "E72-P4": bool(sum(value > 0 for value in paired.values()) >= 2),
    }
    payload = {
        "scope": "FOLIO natural-language external test; official validation held out",
        "sizes": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "split": {"fold": args.fold, "val_groups": len(val_groups)},
        "summary": summary,
        "paired_canonical_minus_random": paired,
        "status": status,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
