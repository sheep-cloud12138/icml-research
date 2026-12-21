"""E0c: matched OPEN/CLOSED prompts with positive covers and negative facts."""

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
    _to_matrix,
    canonical_poset_id,
    covers,
    enumerate_posets,
    make_balanced_negative_pairs,
    ordered_pairs,
    transitive_closure,
)


def surface(ep):
    return (
        ep.n,
        tuple(ep.facts_pos),
        tuple(ep.facts_neg),
        tuple(ep.query),
        2 + 4 * (len(ep.facts_pos) + len(ep.facts_neg)) + 4,
    )


def false_kind(ep):
    if ep.label != FALSE:
        return None
    a, b = ep.query
    r = transitive_closure(np.eye(ep.n, dtype=bool) | _to_matrix(ep.n, set(ep.facts_pos)))
    if r[b, a]:
        return "reverse_path"
    return "blocker"


def blocker_availability(posets, required_pos_count=None):
    keys = sorted({canonical_poset_id(p) for p in posets})
    class_id = {key: i for i, key in enumerate(keys)}
    available = defaultdict(set)
    for p in posets:
        cls = class_id[canonical_poset_id(p)]
        cov = set(covers(p))
        if required_pos_count is not None and len(cov) != required_pos_count:
            continue
        r = transitive_closure(np.eye(4, dtype=bool) | _to_matrix(4, cov))
        for q in ordered_pairs(4):
            if q in cov or (q[1], q[0]) in cov or r[q[1], q[0]]:
                continue
            rectangle = {
                (int(x), int(y))
                for x in np.flatnonzero(r[:, q[0]])
                for y in np.flatnonzero(r[q[1], :])
            }
            candidates = [
                pair
                for pair in rectangle
                if pair not in (q, (q[1], q[0]))
                and not p[pair[0], pair[1]]
                and not p[pair[1], pair[0]]
            ]
            if candidates:
                available[cls].add(q)
    return class_id, available


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e0"))
    ap.add_argument("--n-per-label", type=int, default=400)
    ap.add_argument("--n-neg", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    posets = enumerate_posets(4)
    class_id, availability = blocker_availability(posets)
    pairs = make_balanced_negative_pairs(
        np.random.default_rng(args.seed), posets, 4, args.n_per_label, args.n_neg
    )
    rows = []
    transitions = Counter()
    surface_matches = 0
    for i, (op, cl) in enumerate(pairs):
        same = surface(op) == surface(cl)
        surface_matches += int(same)
        transitions[(LABEL_NAMES[op.label], LABEL_NAMES[cl.label])] += 1
        rows.append(
            {
                "pair_id": i,
                "iso_class": class_id[op.iso_key],
                "query": list(op.query),
                "facts_pos": [list(x) for x in op.facts_pos],
                "facts_neg": [list(x) for x in op.facts_neg],
                "open_label": LABEL_NAMES[op.label],
                "closed_label": LABEL_NAMES[cl.label],
                "false_kind": false_kind(op),
                "posterior_true": op.posterior_true,
                "posterior_entropy": entropy(op.posterior_true),
                "surface_identical": same,
                "token_len": surface(op)[-1],
            }
        )
    elapsed = time.perf_counter() - started
    open_counts = Counter(row["open_label"] for row in rows)
    closed_counts = Counter(row["closed_label"] for row in rows)
    false_rows = [row for row in rows if row["open_label"] == "false"]
    blocker_rows = [row for row in false_rows if row["false_kind"] == "blocker"]
    unknown_rows = [row for row in rows if row["open_label"] == "unknown"]
    classes_with_blocker = sorted(cls for cls, queries in availability.items() if queries)
    expected = {
        ("true", "true"): open_counts["true"],
        ("false", "false"): open_counts["false"],
        ("unknown", "false"): open_counts["unknown"],
    }
    exact_transition = all(transitions.get(k, 0) == v for k, v in expected.items()) and sum(
        transitions.values()
    ) == sum(expected.values())
    report = {
        "n_posets": len(posets),
        "n_pairs": len(pairs),
        "n_negatives": args.n_neg,
        "elapsed_seconds": elapsed,
        "open_label_counts": dict(open_counts),
        "closed_label_counts": dict(closed_counts),
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(transitions.items())},
        "surface_identical_fraction": surface_matches / max(1, len(pairs)),
        "forced_false": {
            "count": len(false_rows),
            "blocker_only_count": len(blocker_rows),
            "blocker_only_fraction": len(blocker_rows) / max(1, len(false_rows)),
            "reverse_path_count": len(false_rows) - len(blocker_rows),
        },
        "unknown_posterior": {
            "count": len(unknown_rows),
            "mean_entropy_bits": float(np.mean([row["posterior_entropy"] for row in unknown_rows])),
            "fraction_posterior_0.1_to_0.9": float(
                np.mean([0.1 <= row["posterior_true"] <= 0.9 for row in unknown_rows])
            ),
        },
        "classes_with_blocker_only_query": classes_with_blocker,
        "class_availability_counts": {
            str(cls): len(queries) for cls, queries in sorted(availability.items())
        },
        "prediction_checks": {
            "E0c-P1_surface_identical": surface_matches == len(pairs),
            "E0c-P2_exact_transition": exact_transition,
            "E0c-P3_blocker_ge_15pct": len(blocker_rows) / max(1, len(false_rows)) >= 0.15,
            "E0c-P4_unknown_posterior_nontrivial": bool(
                np.mean([row["posterior_entropy"] for row in unknown_rows]) >= 0.5
                and np.mean([0.1 <= row["posterior_true"] <= 0.9 for row in unknown_rows]) >= 0.2
            ),
            "E0c-P5_ge_6_classes_with_blocker": len(classes_with_blocker) >= 6,
            "E0c-P6_balanced_and_fast": bool(
                len(set(open_counts.values())) == 1
                and open_counts["true"] == args.n_per_label
                and elapsed < 30.0
            ),
        },
    }
    (args.out / "e0c_stats.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out / "e0c_pairs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
