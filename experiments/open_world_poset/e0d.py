"""E0d: fixed three-cover plus two-negative-fact surface control."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .e0 import entropy
from .e0c import blocker_availability, false_kind, surface
from .poset_data import LABEL_NAMES, FALSE, TRUE, UNKNOWN, enumerate_posets, make_balanced_negative_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e0"))
    ap.add_argument("--n-per-label", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    posets = enumerate_posets(4)
    class_id, availability = blocker_availability(posets, required_pos_count=3)
    pairs = make_balanced_negative_pairs(
        np.random.default_rng(args.seed),
        posets,
        4,
        args.n_per_label,
        n_neg=2,
        required_pos_count=3,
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
    false_rows = [row for row in rows if row["open_label"] == "false"]
    blocker_rows = [row for row in false_rows if row["false_kind"] == "blocker"]
    unknown_rows = [row for row in rows if row["open_label"] == "unknown"]
    blocker_classes = sorted({row["iso_class"] for row in blocker_rows})
    fact_grid = {
        label: {
            "n_pos": sorted({len(row["facts_pos"]) for row in rows if row["open_label"] == label}),
            "n_neg": sorted({len(row["facts_neg"]) for row in rows if row["open_label"] == label}),
            "token_len": sorted({row["token_len"] for row in rows if row["open_label"] == label}),
        }
        for label in ("true", "false", "unknown")
    }
    expected = {
        ("true", "true"): open_counts["true"],
        ("false", "false"): open_counts["false"],
        ("unknown", "false"): open_counts["unknown"],
    }
    exact_transition = all(transitions.get(k, 0) == v for k, v in expected.items()) and sum(
        transitions.values()
    ) == sum(expected.values())
    report = {
        "n_pairs": len(pairs),
        "elapsed_seconds": elapsed,
        "open_label_counts": dict(open_counts),
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(transitions.items())},
        "surface_identical_fraction": surface_matches / max(1, len(pairs)),
        "fact_grid": fact_grid,
        "forced_false": {
            "count": len(false_rows),
            "blocker_only_count": len(blocker_rows),
            "blocker_only_fraction": len(blocker_rows) / max(1, len(false_rows)),
        },
        "blocker_classes": blocker_classes,
        "available_blocker_classes": sorted(cls for cls, qs in availability.items() if qs),
        "unknown_posterior": {
            "count": len(unknown_rows),
            "mean_entropy_bits": float(np.mean([row["posterior_entropy"] for row in unknown_rows])),
            "fraction_posterior_0.1_to_0.9": float(
                np.mean([0.1 <= row["posterior_true"] <= 0.9 for row in unknown_rows])
            ),
        },
        "prediction_checks": {
            "E0d-P1_all_labels_200": all(open_counts[name] == args.n_per_label for name in ("true", "false", "unknown")),
            "E0d-P2_surface_fixed": bool(
                surface_matches == len(pairs)
                and all(grid["n_pos"] == [3] and grid["n_neg"] == [2] for grid in fact_grid.values())
            ),
            "E0d-P3_blocker_ge_15pct": len(blocker_rows) / max(1, len(false_rows)) >= 0.15,
            "E0d-P4_ge_3_blocker_classes": len(blocker_classes) >= 3,
            "E0d-P5_unknown_posterior_nontrivial": bool(
                np.mean([row["posterior_entropy"] for row in unknown_rows]) >= 0.5
                and np.mean([0.1 <= row["posterior_true"] <= 0.9 for row in unknown_rows]) >= 0.2
            ),
            "E0d-P6_under_30_seconds": elapsed < 30.0,
        },
    }
    (args.out / "e0d_stats.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out / "e0d_pairs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
