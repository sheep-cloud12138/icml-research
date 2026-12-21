"""E0b: surface-matched OPEN/CLOSED pairs and isomorphism-class audit."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .e0 import entropy
from .poset_data import (
    FALSE,
    LABEL_NAMES,
    TRUE,
    UNKNOWN,
    canonical_poset_id,
    covers,
    enumerate_posets,
    make_balanced_pairs,
    ordered_pairs,
    relation_label_open,
)


def surface_signature(ep) -> tuple:
    return (
        ep.n,
        tuple(ep.facts_pos),
        tuple(ep.facts_neg),
        tuple(ep.query),
        len(ep.facts_pos),
        len(ep.facts_neg),
        2 + 4 * (len(ep.facts_pos) + len(ep.facts_neg)) + 4,
    )


def class_unknown_availability(posets):
    keys = sorted({canonical_poset_id(p) for p in posets})
    class_id = {key: i for i, key in enumerate(keys)}
    available = defaultdict(lambda: Counter())
    for p in posets:
        cls = class_id[canonical_poset_id(p)]
        cov = set(covers(p))
        for q in ordered_pairs(p.shape[0]):
            if q in cov or (q[1], q[0]) in cov:
                continue
            label = relation_label_open(p.shape[0], cov, set(), q)
            available[cls][LABEL_NAMES[label]] += 1
    return class_id, available


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e0"))
    ap.add_argument("--n-per-label", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    rng = np.random.default_rng(args.seed)
    posets = enumerate_posets(4)
    class_id, class_availability = class_unknown_availability(posets)
    pairs = make_balanced_pairs(rng, posets, 4, args.n_per_label)

    rows = []
    transitions = Counter()
    surface_matches = 0
    for idx, (op, cl) in enumerate(pairs):
        same_surface = surface_signature(op) == surface_signature(cl)
        surface_matches += int(same_surface)
        transitions[(LABEL_NAMES[op.label], LABEL_NAMES[cl.label])] += 1
        rows.append(
            {
                "pair_id": idx,
                "iso_class": class_id[op.iso_key],
                "query": list(op.query),
                "facts_pos": [list(x) for x in op.facts_pos],
                "facts_neg": [list(x) for x in op.facts_neg],
                "open_label": LABEL_NAMES[op.label],
                "closed_label": LABEL_NAMES[cl.label],
                "posterior_true": op.posterior_true,
                "posterior_entropy": entropy(op.posterior_true),
                "surface_identical": same_surface,
                "token_len": surface_signature(op)[-1],
            }
        )
    elapsed = time.perf_counter() - start

    open_counts = Counter(LABEL_NAMES[op.label] for op, _ in pairs)
    closed_counts = Counter(LABEL_NAMES[cl.label] for _, cl in pairs)
    unknown_rows = [r for r in rows if r["open_label"] == "unknown"]
    unknown_entropies = [r["posterior_entropy"] for r in unknown_rows]
    class_samples = defaultdict(Counter)
    for row in rows:
        class_samples[row["iso_class"]][row["open_label"]] += 1
    classes_with_unknown = sorted(
        cls for cls, counts in class_availability.items() if counts["unknown"] > 0
    )
    sampled_classes = sorted(class_samples)
    total = max(1, len(rows))
    max_balance_deviation = max(
        abs(open_counts[name] / total - 1 / 3) for name in LABEL_NAMES
    )
    expected_transitions = {
        ("true", "true"): open_counts["true"],
        ("false", "false"): open_counts["false"],
        ("unknown", "false"): open_counts["unknown"],
    }
    observed_transitions = {f"{a}->{b}": n for (a, b), n in sorted(transitions.items())}
    exact_transitions = all(
        transitions.get(key, 0) == value for key, value in expected_transitions.items()
    ) and sum(transitions.values()) == sum(expected_transitions.values())

    report = {
        "n_posets": len(posets),
        "n_iso_classes": len(class_id),
        "n_pairs": len(pairs),
        "sampled_iso_classes": len(sampled_classes),
        "elapsed_seconds": elapsed,
        "open_label_counts": dict(open_counts),
        "closed_label_counts": dict(closed_counts),
        "transitions": observed_transitions,
        "max_balance_deviation": max_balance_deviation,
        "surface_identical_fraction": surface_matches / total,
        "unknown_posterior": {
            "count": len(unknown_rows),
            "mean_entropy_bits": float(np.mean(unknown_entropies)),
            "fraction_entropy_ge_0.5": float(np.mean(np.asarray(unknown_entropies) >= 0.5)),
            "fraction_posterior_0.1_to_0.9": float(
                np.mean([0.1 <= r["posterior_true"] <= 0.9 for r in unknown_rows])
            ),
            "posterior_quantiles": {
                str(q): float(np.quantile([r["posterior_true"] for r in unknown_rows], q / 100))
                for q in (0, 10, 25, 50, 75, 90, 100)
            },
        },
        "class_availability": {
            str(cls): dict(counts) for cls, counts in sorted(class_availability.items())
        },
        "class_samples": {
            str(cls): dict(counts) for cls, counts in sorted(class_samples.items())
        },
        "classes_with_unknown": classes_with_unknown,
        "prediction_checks": {
            "E0b-P1_surface_identical": surface_matches == len(pairs),
            "E0b-P2_exact_transition": exact_transitions,
            "E0b-P3_balanced_open_within_1pct": max_balance_deviation <= 0.01,
            "E0b-P4_unknown_posterior_nontrivial": bool(
                np.mean(unknown_entropies) >= 0.5
                and np.mean([0.1 <= r["posterior_true"] <= 0.9 for r in unknown_rows]) >= 0.2
            ),
            "E0b-P5_ge_8_iso_classes_with_unknown": len(classes_with_unknown) >= 8,
            "E0b-P6_under_30_seconds": elapsed < 30.0,
            "E0b-P7_ge_12_classes_available": len(class_id) >= 12,
        },
    }
    (args.out / "e0b_stats.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out / "e0b_pairs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
