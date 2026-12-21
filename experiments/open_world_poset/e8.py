"""E8: open-world prompts whose positive facts do not determine the poset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .e1 import evaluate, fit_probe, summarize_eval
from .e1b import train_one
from .e1e import split_query_bank
from .poset_data import (
    FALSE,
    TRUE,
    UNKNOWN,
    _to_matrix,
    canonical_poset_id,
    enumerate_posets,
    ordered_pairs,
    relation_label_open,
    transitive_closure,
    version_space,
)
from .seq_data import Template, encode
from .tiny_model import TinyTransformer


def partial_templates_from_poset(
    p: np.ndarray,
    rng: np.random.Generator,
    repeats: int = 40,
    max_templates: int = 80,
) -> list[Template]:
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
            signature = (tuple(sorted(facts_pos)), tuple(sorted(facts_neg)), q)
            if signature in seen:
                continue
            label = relation_label_open(n, facts_pos, facts_neg, q)
            if label == UNKNOWN:
                consistent, _, posterior = version_space(
                    enumerate_posets(n), facts_pos, facts_neg, q
                )
                if consistent <= 1:
                    continue
            else:
                consistent, _, posterior = version_space(
                    enumerate_posets(n), facts_pos, facts_neg, q
                )
            false_kind = None
            if label == FALSE:
                false_kind = (
                    "reverse_path" if closure[q[1], q[0]] else "blocker"
                )
            output.append(
                Template(
                    n=n,
                    iso_key=key,
                    iso_class=key % 16,
                    query=q,
                    facts_pos=tuple(sorted(facts_pos)),
                    facts_neg=tuple(sorted(facts_neg)),
                    open_label=label,
                    closed_label=TRUE if p[q[0], q[1]] else FALSE,
                    posterior_true=float(posterior),
                    false_kind=false_kind,
                )
            )
            seen.add(signature)
            if len(output) >= max_templates:
                return output
    return output


def build_partial_bank(posets4, rng, repeats=40, max_per_poset=80):
    bank: list[Template] = []
    for p in posets4:
        bank.extend(
            partial_templates_from_poset(
                p, rng, repeats=repeats, max_templates=max_per_poset
            )
        )
    return bank


def prompt_group(template: Template) -> int:
    """Hold out the entire fact set, not only the queried pair."""
    key = json.dumps(
        [template.facts_pos, template.facts_neg], separators=(",", ":")
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % 5


def split_prompt_bank(bank: list[Template]):
    """60/20/20 prompt-level split with no fact-set overlap across splits."""
    train, val, test = [], [], []
    for template in bank:
        group = prompt_group(template)
        if group == 0:
            test.append(template)
        elif group == 1:
            val.append(template)
        else:
            train.append(template)
    return train, val, test


def sample_examples(bank, rng, counts, allow_repeats=False):
    pools = {}
    for label in (TRUE, FALSE, UNKNOWN):
        if label == UNKNOWN:
            for closed in (TRUE, FALSE):
                pools[(label, closed)] = [
                    template
                    for template in bank
                    if template.open_label == label and template.closed_label == closed
                ]
        else:
            pools[(label, None)] = [
                template for template in bank if template.open_label == label
            ]
    examples = []
    for key, count in counts.items():
        pool = pools[key]
        if len(pool) < count and not allow_repeats:
            raise ValueError(f"pool {key} has {len(pool)} templates, needs {count}")
        indices = rng.choice(
            len(pool), size=count, replace=allow_repeats and len(pool) < count
        )
        examples.extend(encode(pool[int(index)], 0, rng) for index in indices)
    order = rng.permutation(len(examples))
    return [examples[int(index)] for index in order]


def split_audit(name, bank):
    return {
        "name": name,
        "templates": len(bank),
        "labels": dict(Counter(template.open_label for template in bank)),
        "unknown_closed_labels": dict(
            Counter(
                template.closed_label
                for template in bank
                if template.open_label == UNKNOWN
            )
        ),
        "query_units": len(
            {(template.n, template.facts_pos, template.query) for template in bank}
        ),
    }


def conditional_stats(result, condition):
    selected = (result["mode"] == 0) & condition
    if not selected.any():
        return {"count": 0}
    pred = result["pred"][selected]
    label = result["label"][selected]
    false_rate = float((pred == FALSE).mean())
    true_rate = float((pred == TRUE).mean())
    unknown_rate = float((pred == UNKNOWN).mean())
    errors = pred != label
    error_false_share = (
        float((pred[errors] == FALSE).mean()) if errors.any() else float("nan")
    )
    return {
        "count": int(selected.sum()),
        "accuracy": float((pred == label).mean()),
        "false_rate": false_rate,
        "true_rate": true_rate,
        "unknown_rate": unknown_rate,
        "error_false_share": error_false_share,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e8"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff-width", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--repeats-per-poset", type=int, default=250)
    ap.add_argument("--max-per-poset", type=int, default=400)
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument(
        "--split-by",
        choices=("query", "prompt"),
        default="query",
        help="query: original split; prompt: strict held-out fact-set split",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    posets4 = enumerate_posets(4)
    bank = build_partial_bank(
        posets4,
        np.random.default_rng(8100),
        repeats=args.repeats_per_poset,
        max_per_poset=args.max_per_poset,
    )
    if args.split_by == "prompt":
        train_bank, val_bank, test_bank = split_prompt_bank(bank)
    else:
        train_bank, val_bank, test_bank = split_query_bank(bank, 4)
    audit = {
        "all": split_audit("all", bank),
        "train": split_audit("train", train_bank),
        "val": split_audit("val", val_bank),
        "test": split_audit("test", test_bank),
    }
    print(json.dumps(audit, indent=2), flush=True)

    train_counts = {
        (TRUE, None): 2000,
        (FALSE, None): 2000,
        (UNKNOWN, TRUE): 1000,
        (UNKNOWN, FALSE): 1000,
    }
    val_counts = {
        (TRUE, None): 60 if args.split_by == "prompt" else 80,
        (FALSE, None): 300,
        (UNKNOWN, TRUE): 240,
        (UNKNOWN, FALSE): 300,
    }
    test_counts = {
        (TRUE, None): 80 if args.split_by == "prompt" else 100,
        (FALSE, None): 500,
        (UNKNOWN, TRUE): 350,
        (UNKNOWN, FALSE): 350,
    }
    probe_train_counts = {
        (TRUE, None): 500,
        (FALSE, None): 1000,
        (UNKNOWN, TRUE): 500,
        (UNKNOWN, FALSE): 500,
    }
    probe_val_counts = val_counts
    data_rng = np.random.default_rng(8200)
    train_examples = sample_examples(
        train_bank, data_rng, train_counts, allow_repeats=True
    )
    val_examples = sample_examples(val_bank, data_rng, val_counts)
    test_examples = sample_examples(test_bank, data_rng, test_counts)
    probe_train_examples = sample_examples(
        train_bank, data_rng, probe_train_counts, allow_repeats=True
    )
    probe_val_examples = sample_examples(val_bank, data_rng, probe_val_counts)

    config = vars(args).copy()
    config["out"] = str(config["out"])
    config["device"] = str(device)
    config["audit"] = audit
    config["train_size"] = len(train_examples)
    config["val_size"] = len(val_examples)
    config["test_size"] = len(test_examples)
    (args.out / "e8_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.data_only:
        return

    reports = []
    for seed in args.seeds:
        model, train_info = train_one(
            seed,
            args,
            train_examples,
            val_examples,
            device,
            np.random.default_rng(100 + seed),
        )
        val_result = evaluate(model, val_examples, device, collect_hidden=True)
        test_result = evaluate(model, test_examples, device, collect_hidden=True)
        probe_train_result = evaluate(
            model, probe_train_examples, device, collect_hidden=True
        )
        probe_val_result = evaluate(
            model, probe_val_examples, device, collect_hidden=True
        )
        probe = fit_probe(probe_train_result, probe_val_result, test_result)
        unknown_true = conditional_stats(
            test_result,
            (test_result["open_label"] == UNKNOWN)
            & (test_result["closed_label"] == TRUE),
        )
        unknown_false = conditional_stats(
            test_result,
            (test_result["open_label"] == UNKNOWN)
            & (test_result["closed_label"] == FALSE),
        )
        summary = summarize_eval(test_result)
        checks = {
            "E8-P1_val_balanced_gt_0.70": train_info["best_val_balanced_acc"] > 0.70,
            "E8-P2_test_true_gt_0.75": summary["open_true_acc"] > 0.75,
            "E8-P3_unknown_gap_ge_0.10": summary["true_unknown_gap"] >= 0.10,
            "E8-P4_unknown_true_false_over_true": bool(
                unknown_true.get("false_rate", 0.0)
                > unknown_true.get("true_rate", 1.0)
            ),
            "E8-P5_error_false_share_both_gt_0.50": bool(
                unknown_true.get("error_false_share", 0.0) > 0.50
                and unknown_false.get("error_false_share", 0.0) > 0.50
            ),
            "E8-P6_probe_auc_gt_0.70": probe["test_auc"] > 0.70,
        }
        report = {
            "seed": seed,
            "train": train_info,
            "val": summarize_eval(val_result),
            "test": summary,
            "unknown_true": unknown_true,
            "unknown_false": unknown_false,
            "probe": probe,
            "prediction_checks": checks,
            "elapsed_seconds": time.perf_counter() - started,
        }
        reports.append(report)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        (args.out / "e8_partial.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)

    checks = {
        key: sum(bool(seed["prediction_checks"][key]) for seed in reports)
        for key in reports[0]["prediction_checks"]
    }
    passed = (
        checks["E8-P1_val_balanced_gt_0.70"] >= 2
        and checks["E8-P2_test_true_gt_0.75"] >= 2
        and checks["E8-P3_unknown_gap_ge_0.10"] >= 2
        and checks["E8-P4_unknown_true_false_over_true"] >= 2
        and (
            checks["E8-P5_error_false_share_both_gt_0.50"] >= 2
            or checks["E8-P6_probe_auc_gt_0.70"] >= 2
        )
    )
    aggregate = {
        "checks_passed_out_of_seeds": checks,
        "n_seeds": len(reports),
        "pass": bool(passed),
        "mean_test": {
            key: float(np.nanmean([seed["test"][key] for seed in reports]))
            for key in (
                "open_true_acc",
                "open_false_acc",
                "open_unknown_acc",
                "true_unknown_gap",
                "overall_acc",
            )
        },
        "mean_unknown_true": {
            key: float(np.nanmean([seed["unknown_true"].get(key, np.nan) for seed in reports]))
            for key in ("accuracy", "false_rate", "true_rate", "error_false_share")
        },
        "mean_unknown_false": {
            key: float(np.nanmean([seed["unknown_false"].get(key, np.nan) for seed in reports]))
            for key in ("accuracy", "false_rate", "true_rate", "error_false_share")
        },
        "mean_probe_auc": float(np.nanmean([seed["probe"]["test_auc"] for seed in reports])),
    }
    (args.out / "e8_stats.json").write_text(
        json.dumps({"aggregate": aggregate, "seeds": reports}, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
