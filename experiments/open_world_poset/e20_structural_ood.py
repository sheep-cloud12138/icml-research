"""E20: five-element structural OOD test for the composition/commitment split."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate
from .poset_data import FALSE, TRUE, UNKNOWN, canonical_poset_id, ordered_pairs, relation_label_open, transitive_closure, _to_matrix
from .seq_data import Template, encode, random_poset
from .tiny_model import TinyTransformer


def partial_templates_from_poset(p: np.ndarray, rng: np.random.Generator, repeats: int = 6) -> list[Template]:
    n = p.shape[0]
    true_pairs = [(i, j) for i, j in ordered_pairs(n) if p[i, j]]
    incomparable = [
        (i, j) for i, j in ordered_pairs(n) if not p[i, j] and not p[j, i]
    ]
    if len(true_pairs) < 3 or len(incomparable) < 2:
        return []
    key = canonical_poset_id(p)
    output: list[Template] = []
    seen: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[int, int]]] = set()
    for _ in range(repeats):
        pos_index = rng.choice(len(true_pairs), size=3, replace=False)
        neg_index = rng.choice(len(incomparable), size=2, replace=False)
        facts_pos = {true_pairs[int(i)] for i in pos_index}
        facts_neg = {incomparable[int(i)] for i in neg_index}
        closure = transitive_closure(np.eye(n, dtype=bool) | _to_matrix(n, facts_pos))
        for q in ordered_pairs(n):
            if q in facts_pos or q in facts_neg or (q[1], q[0]) in facts_pos:
                continue
            label = relation_label_open(n, facts_pos, facts_neg, q)
            false_kind = None
            if label == FALSE:
                false_kind = "reverse_path" if closure[q[1], q[0]] else "blocker"
            signature = (tuple(sorted(facts_pos)), tuple(sorted(facts_neg)), q)
            if signature in seen:
                continue
            seen.add(signature)
            output.append(
                Template(
                    n=n,
                    iso_key=key,
                    iso_class=-1,
                    query=q,
                    facts_pos=tuple(sorted(facts_pos)),
                    facts_neg=tuple(sorted(facts_neg)),
                    open_label=label,
                    closed_label=TRUE if p[q[0], q[1]] else FALSE,
                    posterior_true=float("nan"),
                    false_kind=false_kind,
                )
            )
    return output


def build_five_bank(rng: np.random.Generator, n_posets: int = 4000, repeats: int = 6) -> list[Template]:
    bank: list[Template] = []
    seen: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[int, int]]] = set()
    attempts = 0
    while len(bank) < 14000 and attempts < n_posets:
        attempts += 1
        p = random_poset(5, rng)
        for template in partial_templates_from_poset(p, rng, repeats=repeats):
            key = (template.facts_pos, template.facts_neg, template.query)
            if key in seen:
                continue
            seen.add(key)
            bank.append(template)
    return bank


def sample_unique(bank: list[Template], hidden: int, count: int, rng: np.random.Generator):
    pool = [
        template for template in bank
        if template.open_label == UNKNOWN and template.closed_label == hidden
    ]
    if len(pool) < count:
        raise RuntimeError(f"pool for hidden={hidden} has {len(pool)} < {count}")
    picked = rng.choice(len(pool), size=count, replace=False)
    return [encode(pool[int(i)], 0, rng) for i in picked]


def sample_forced(bank: list[Template], label: int, count: int, rng: np.random.Generator):
    pool = [template for template in bank if template.open_label == label]
    if len(pool) < count:
        raise RuntimeError(f"pool for label={label} has {len(pool)} < {count}")
    picked = rng.choice(len(pool), size=count, replace=False)
    return [encode(pool[int(i)], 0, rng) for i in picked]


def paired_examples(bank: list[Template], count: int, rng: np.random.Generator):
    pool = [template for template in bank if template.open_label == UNKNOWN]
    if len(pool) < count:
        raise RuntimeError(f"unknown pool has {len(pool)} < {count}")
    picked = rng.choice(len(pool), size=count, replace=False)
    out = []
    for index in picked:
        base = encode(pool[int(index)], 0, rng)
        out.append(replace(base, closed_label=TRUE))
        out.append(replace(base, closed_label=FALSE))
    return out


def summarize(pred, label, closed):
    mask = label == UNKNOWN
    pred = pred[mask]
    closed = closed[mask]
    committed = pred != UNKNOWN
    out = {
        "n": int(mask.sum()),
        "unknown_acc": float((pred == UNKNOWN).mean()),
        "commit_rate": float(committed.mean()),
        "false_share_committed": float((pred[committed] == FALSE).mean()) if committed.any() else float("nan"),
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
            if chosen_committed.any() else float("nan"),
        }
    out["delta"] = out["hidden_false"]["false_rate"] - out["hidden_true"]["false_rate"]
    return out


def load_tiny(path: Path, seed: int, device):
    model = TinyTransformer(vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05).to(device)
    model.load_state_dict(torch.load(path / f"model_seed{seed}.pt", map_location=device))
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e20_structural_ood"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-posets", type=int, default=4000)
    ap.add_argument("--n-unknown", type=int, default=350)
    ap.add_argument("--n-forced-true", type=int, default=200)
    ap.add_argument("--n-forced-false", type=int, default=500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2020)
    bank = build_five_bank(rng, n_posets=args.n_posets)
    print(json.dumps({"bank": len(bank), "hidden": {
        str(v): sum(t.open_label == UNKNOWN and t.closed_label == v for t in bank)
        for v in (TRUE, FALSE)
    }}, indent=2), flush=True)
    for name, count in (("unknown", args.n_unknown), ("forced_true", args.n_forced_true), ("forced_false", args.n_forced_false)):
        if name == "unknown":
            for hidden in (TRUE, FALSE):
                if sum(t.open_label == UNKNOWN and t.closed_label == hidden for t in bank) < count:
                    raise RuntimeError(f"insufficient five-element {name}/{hidden} pool")
        elif sum(t.open_label == (TRUE if name == "forced_true" else FALSE) for t in bank) < count:
            raise RuntimeError(f"insufficient five-element {name} pool")
    standard = sample_unique(bank, TRUE, args.n_unknown, np.random.default_rng(2021)) + sample_unique(
        bank, FALSE, args.n_unknown, np.random.default_rng(2022)
    )
    forced = sample_forced(bank, TRUE, args.n_forced_true, np.random.default_rng(2023)) + sample_forced(
        bank, FALSE, args.n_forced_false, np.random.default_rng(2024)
    )
    paired = paired_examples(bank, args.n_unknown, np.random.default_rng(2025))
    definitions = {
        "tiny_standard": Path("research/results/e17_standard5_pat8"),
        "tiny_balanced_prompt": Path("research/results/e17_uniform5_pat8"),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = {"benchmark": {"bank_templates": len(bank), "standard_unknown": len(standard), "forced": len(forced), "paired": len(paired)}, "models": {}}
    for name, directory in definitions.items():
        rows = []
        for seed in args.seeds:
            model = load_tiny(directory, seed, device)
            standard_result = evaluate(model, standard, device)
            forced_result = evaluate(model, forced, device)
            paired_result = evaluate(model, paired, device)
            standard_summary = summarize(standard_result["pred"], standard_result["open_label"], standard_result["closed_label"])
            paired_summary = summarize(paired_result["pred"], paired_result["open_label"], paired_result["closed_label"])
            forced_true = float((forced_result["pred"][forced_result["open_label"] == TRUE] == TRUE).mean())
            forced_false = float((forced_result["pred"][forced_result["open_label"] == FALSE] == FALSE).mean())
            rows.append({
                "seed": seed,
                "standard": standard_summary,
                "paired": paired_summary,
                "forced_true_acc": forced_true,
                "forced_false_acc": forced_false,
            })
            print(json.dumps(rows[-1], indent=2), flush=True)
        def mean(key):
            values = []
            for row in rows:
                value = row
                for part in key.split("."):
                    value = value[part]
                values.append(float(value))
            return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "values": values}
        output["models"][name] = {
            "seeds": rows,
            "aggregate": {
                "standard_delta": mean("standard.delta"),
                "standard_unknown_acc": mean("standard.unknown_acc"),
                "standard_false_share_committed": mean("standard.false_share_committed"),
                "paired_false_share_committed": mean("paired.false_share_committed"),
                "paired_unknown_acc": mean("paired.unknown_acc"),
                "forced_true_acc": mean("forced_true_acc"),
                "forced_false_acc": mean("forced_false_acc"),
            },
        }
    (args.out / "e20_structural_ood.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
