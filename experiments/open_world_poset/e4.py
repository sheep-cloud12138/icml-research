"""E4: causal swaps of one negative fact at fixed surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate
from .e1e import split_query_bank
from .poset_data import (
    FALSE,
    TRUE,
    UNKNOWN,
    _to_matrix,
    enumerate_posets,
    ordered_pairs,
    relation_label_open,
    transitive_closure,
)
from .seq_data import (
    ARROW,
    BOS,
    EOS,
    FACT,
    NEG,
    OPEN,
    QUERY,
    SYM_OFFSET,
    Template,
    build_negative_four_bank,
    build_negative_random_bank,
)
from .tiny_model import TinyTransformer


def closure_from_template(template: Template):
    return transitive_closure(
        np.eye(template.n, dtype=bool) | _to_matrix(template.n, set(template.facts_pos))
    )


def region_for_query(closure, query):
    a, b = query
    return {
        (int(x), int(y))
        for x in np.flatnonzero(closure[:, a])
        for y in np.flatnonzero(closure[b, :])
    }


def valid_candidates(template, closure, q, negatives, inside):
    region = region_for_query(closure, q)
    out = []
    for x, y in ordered_pairs(template.n):
        pair = (x, y)
        if pair == q or pair == (q[1], q[0]) or pair in negatives:
            continue
        if closure[x, y] or closure[y, x]:
            continue
        if (pair in region) == inside:
            out.append(pair)
    return out


def replace_slot(template, slot, replacement):
    negatives = list(template.facts_neg)
    negatives[slot] = replacement
    return Template(
        n=template.n,
        iso_key=template.iso_key,
        iso_class=template.iso_class,
        query=template.query,
        facts_pos=template.facts_pos,
        facts_neg=tuple(negatives),
        open_label=relation_label_open(
            template.n, set(template.facts_pos), set(negatives), template.query
        ),
        closed_label=template.closed_label,
        posterior_true=float("nan"),
        false_kind=None,
    )


def build_triplets(bank, max_per_kind=250, seed=7300):
    rng = np.random.default_rng(seed)
    triplets = {"blocker": [], "unknown": []}
    for template in bank:
        closure = closure_from_template(template)
        q = template.query
        region = region_for_query(closure, q)
        critical = [i for i, pair in enumerate(template.facts_neg) if pair in region]
        if template.open_label == FALSE and template.false_kind == "blocker" and len(critical) == 1:
            slot = critical[0]
            critical_candidates = valid_candidates(
                template, closure, q, set(template.facts_neg), True
            )
            irrelevant_candidates = valid_candidates(
                template, closure, q, set(template.facts_neg), False
            )
            if not critical_candidates or not irrelevant_candidates:
                continue
            control = replace_slot(
                template, slot, critical_candidates[int(rng.integers(len(critical_candidates)))]
            )
            flip = replace_slot(
                template, slot, irrelevant_candidates[int(rng.integers(len(irrelevant_candidates)))]
            )
            if control.open_label != FALSE or flip.open_label != UNKNOWN:
                continue
            if len(triplets["blocker"]) < max_per_kind:
                triplets["blocker"].append((template, flip, control))
        elif template.open_label == UNKNOWN and len(critical) == 0:
            slot = 0
            critical_candidates = valid_candidates(
                template, closure, q, set(template.facts_neg), True
            )
            irrelevant_candidates = valid_candidates(
                template, closure, q, set(template.facts_neg), False
            )
            if not critical_candidates or not irrelevant_candidates:
                continue
            flip = replace_slot(
                template, slot, critical_candidates[int(rng.integers(len(critical_candidates)))]
            )
            control = replace_slot(
                template, slot, irrelevant_candidates[int(rng.integers(len(irrelevant_candidates)))]
            )
            if flip.open_label != FALSE or control.open_label != UNKNOWN:
                continue
            if len(triplets["unknown"]) < max_per_kind:
                triplets["unknown"].append((template, flip, control))
    return triplets


def encode_with_fixed_slots(template, symbol_perm, slot_order, mode=0):
    facts = [(a, b, False) for a, b in template.facts_pos]
    facts += [(a, b, True) for a, b in template.facts_neg]
    tokens = [BOS, OPEN if mode == 0 else 1]
    for slot in slot_order:
        a, b, is_negative = facts[int(slot)]
        tokens.extend(
            (
                FACT,
                SYM_OFFSET + int(symbol_perm[a]),
                NEG if is_negative else ARROW,
                SYM_OFFSET + int(symbol_perm[b]),
            )
        )
    q = template.query
    tokens.extend(
        (
            QUERY,
            SYM_OFFSET + int(symbol_perm[q[0]]),
            ARROW,
            SYM_OFFSET + int(symbol_perm[q[1]]),
            EOS,
        )
    )
    return tokens


def make_triplet_examples(triplet, rng, n):
    base, flip, control = triplet
    symbol_perm = rng.permutation(n)
    slot_order = rng.permutation(5)
    labels = []
    tokens = []
    metadata = []
    for template in (base, flip, control):
        token_list = encode_with_fixed_slots(template, symbol_perm, slot_order)
        tokens.append(tuple(token_list))
        labels.append(template.open_label)
        metadata.append(
            {
                "iso_class": template.iso_class,
                "n": template.n,
                "false_kind": template.false_kind,
                "query": template.query,
            }
        )
    return tokens, labels, metadata


class ExampleView:
    __slots__ = ("tokens", "label", "mode", "open_label", "closed_label", "posterior_true", "iso_class", "template_id", "n", "false_kind")

    def __init__(self, tokens, label, n, iso_class, false_kind):
        self.tokens = tokens
        self.label = label
        self.mode = 0
        self.open_label = label
        self.closed_label = label
        self.posterior_true = float("nan")
        self.iso_class = iso_class
        self.template_id = id(tokens)
        self.n = n
        self.false_kind = false_kind


def swap_stats(base_pred, flip_pred, control_pred, base_labels, flip_labels):
    base_labels = np.asarray(base_labels)
    flip_labels = np.asarray(flip_labels)
    base_acc = float((base_pred == base_labels).mean())
    flip_acc = float((flip_pred == flip_labels).mean())
    control_acc = float((control_pred == base_labels).mean())
    flip_change = float((flip_pred != base_pred).mean())
    control_change = float((control_pred != base_pred).mean())
    flip_wrong = flip_pred != flip_labels
    preserve = float(
        (flip_pred[flip_wrong] == base_labels[flip_wrong]).mean()
    ) if flip_wrong.any() else float("nan")
    return {
        "count": int(len(base_labels)),
        "base_accuracy": base_acc,
        "flip_accuracy": flip_acc,
        "control_accuracy": control_acc,
        "flip_change_rate": flip_change,
        "control_change_rate": control_change,
        "critical_minus_control_change": flip_change - control_change,
        "flip_error_preserves_base": preserve,
    }


def evaluate_triplets(model, triplets, device, seed):
    rng = np.random.default_rng(9000 + seed)
    all_stats = {}
    for kind, records in triplets.items():
        examples = []
        for triplet in records:
            tokens, labels, metadata = make_triplet_examples(
                triplet, rng, triplet[0].n
            )
            for token_list, label, meta in zip(tokens, labels, metadata):
                examples.append(
                    ExampleView(
                        token_list,
                        label,
                        meta["n"],
                        meta["iso_class"],
                        meta["false_kind"],
                    )
                )
        result = evaluate(model, examples, device)
        n = len(records)
        base = result["pred"][0 : 3 * n : 3]
        flip = result["pred"][1 : 3 * n : 3]
        control = result["pred"][2 : 3 * n : 3]
        base_labels = result["label"][0 : 3 * n : 3]
        flip_labels = result["label"][1 : 3 * n : 3]
        stats = swap_stats(base, flip, control, base_labels, flip_labels)
        if kind == "unknown":
            stats["flip_false_share"] = float((flip == FALSE).mean())
            stats["flip_true_share"] = float((flip == TRUE).mean())
        all_stats[kind] = stats
    return all_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e4"))
    ap.add_argument("--e1e-dir", type=Path, default=Path("research/results/e1e_pilot"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--four-per-kind", type=int, default=250)
    ap.add_argument("--seven-per-kind", type=int, default=250)
    ap.add_argument("--n7-posets", type=int, default=1500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    _, _, bank4_test = split_query_bank(bank4, 4)
    bank7, _ = build_negative_random_bank(
        np.random.default_rng(7100), 7, args.n7_posets, repeats=1
    )
    triplets4 = build_triplets(
        bank4_test, max_per_kind=args.four_per_kind, seed=7400
    )
    triplets7 = build_triplets(
        bank7, max_per_kind=args.seven_per_kind, seed=7500
    )
    print(
        json.dumps(
            {
                "four_element_triplets": {
                    key: len(value) for key, value in triplets4.items()
                },
                "seven_element_triplets": {
                    key: len(value) for key, value in triplets7.items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    if any(len(value) == 0 for value in triplets4.values()):
        raise ValueError("E4 could not construct one of the required 4-element triplet sets")

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["e1e_dir"] = str(config["e1e_dir"])
    config["four_element_triplet_counts"] = {
        key: len(value) for key, value in triplets4.items()
    }
    config["seven_element_triplet_counts"] = {
        key: len(value) for key, value in triplets7.items()
    }
    (args.out / "e4_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    seeds_report = []
    for seed in args.seeds:
        model = TinyTransformer(
            vocab_size=16,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
            ff_width=args.ff_width,
            dropout=args.dropout,
        ).to(device)
        model.load_state_dict(
            torch.load(args.e1e_dir / f"model_seed{seed}.pt", map_location=device)
        )
        model.eval()
        four = evaluate_triplets(model, triplets4, device, seed)
        seven = evaluate_triplets(model, triplets7, device, seed)
        p1 = four["blocker"]["base_accuracy"] - four["blocker"]["flip_accuracy"] >= 0.15
        p2 = four["unknown"]["base_accuracy"] - four["unknown"]["flip_accuracy"] >= 0.15
        p3 = (
            four["blocker"]["critical_minus_control_change"]
            + four["unknown"]["critical_minus_control_change"]
        ) / 2 >= 0.15
        p4 = (
            four["blocker"]["flip_error_preserves_base"]
            + four["unknown"]["flip_error_preserves_base"]
        ) / 2 >= 0.5
        p5 = (
            (1.0 - four["blocker"]["control_change_rate"])
            + (1.0 - four["unknown"]["control_change_rate"])
        ) / 2 >= 0.80
        p6 = (
            (seven["blocker"]["critical_minus_control_change"]
             + seven["unknown"]["critical_minus_control_change"])
            / 2
            >= 0.10
        )
        p7 = four["unknown"]["flip_false_share"] > four["unknown"]["flip_true_share"]
        report = {
            "seed": seed,
            "four_element": four,
            "seven_element": seven,
            "prediction_checks": {
                "E4-P1_blocker_flip_loss_ge_0.15": p1,
                "E4-P2_unknown_flip_loss_ge_0.15": p2,
                "E4-P3_change_gap_ge_0.15": p3,
                "E4-P4_flip_errors_preserve_base": p4,
                "E4-P5_irrelevant_stability_ge_0.80": p5,
                "E4-P6_seven_element_gap_ge_0.10": p6,
                "E4-P7_critical_add_predicts_false_over_true": p7,
            },
        }
        seeds_report.append(report)
        (args.out / "e4_partial.json").write_text(
            json.dumps(seeds_report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in seeds_report)
        for key in seeds_report[0]["prediction_checks"]
    }
    passed = (
        checks["E4-P3_change_gap_ge_0.15"] >= 2
        and checks["E4-P5_irrelevant_stability_ge_0.80"] >= 2
        and (
            checks["E4-P1_blocker_flip_loss_ge_0.15"] >= 2
            or checks["E4-P2_unknown_flip_loss_ge_0.15"] >= 2
        )
        and checks["E4-P4_flip_errors_preserve_base"] >= 2
    )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(seeds_report),
        "pass": bool(passed),
        "mean_four_blocker_gap": float(
            np.mean(
                [
                    seed["four_element"]["blocker"]["critical_minus_control_change"]
                    for seed in seeds_report
                ]
            )
        ),
        "mean_four_unknown_gap": float(
            np.mean(
                [
                    seed["four_element"]["unknown"]["critical_minus_control_change"]
                    for seed in seeds_report
                ]
            )
        ),
        "mean_seven_gaps": {
            kind: float(
                np.mean(
                    [
                        seed["seven_element"][kind]["critical_minus_control_change"]
                        for seed in seeds_report
                    ]
                )
            )
            for kind in ("blocker", "unknown")
        },
    }
    (args.out / "e4_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": seeds_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
