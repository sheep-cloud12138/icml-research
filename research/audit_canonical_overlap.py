"""Audit canonical prompt overlap between the two standard-test strata."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from experiments.open_world_poset.e8_analysis import build_examples
from experiments.open_world_poset.e8_controls import canonical_features
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN


def main() -> None:
    _, _, test = build_examples("prompt")
    rows = [example for example in test if int(example.open_label) == UNKNOWN]
    by_class: dict[bytes, set[int]] = defaultdict(set)
    for example in rows:
        by_class[canonical_features(example).tobytes()].add(int(example.closed_label))

    shared = sum(len(labels) == 2 for labels in by_class.values())
    true_only = sum(labels == {TRUE} for labels in by_class.values())
    false_only = sum(labels == {FALSE} for labels in by_class.values())
    token_classes = len({tuple(int(token) for token in example.tokens) for example in rows})
    output = {
        "n_unknown_rows": len(rows),
        "n_exact_token_sequences": token_classes,
        "n_canonical_classes": len(by_class),
        "canonical_shared": shared,
        "canonical_true_only": true_only,
        "canonical_false_only": false_only,
        "definition": (
            "canonical_features: full prompt (positive facts, negative facts, "
            "and query) minimized over all permutations of the four symbols"
        ),
    }
    out_dir = Path("research/results/canonical_overlap")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "canonical_overlap.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
