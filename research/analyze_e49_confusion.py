"""Confusion matrices for the E49 fixed-random and asymmetric checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e8 import build_partial_bank
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN, enumerate_posets
from experiments.open_world_poset.tiny_model import TinyTransformer
from research.canonical_split_train import bucket, canon_prompt
from research.e45_orbit_open_world import sample_templates
from research.e49_online_augmentation import eval_interface


RESULTS = Path("research/results/e49_full")
CONDITIONS = ("RR_fixed", "CR_online")
INTERFACES = {
    "RR_native": ("random", "random"),
    "CR_native": ("random", "canon"),
    "CR_canonical": ("canon", "canon"),
}


def make_test_pool(fold, groups, fold_groups):
    test_keys = set(fold_groups[fold])
    test_counts = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}
    return sample_templates(
        [t for key in test_keys for t in groups[key]],
        test_counts,
        np.random.default_rng(9200 + fold),
    )


def add_matrix(total, templates, pred):
    labels = np.array([t.open_label for t in templates], dtype=int)
    for label, prediction in zip(labels, pred):
        total[int(label), int(prediction)] += 1
    return total


def main():
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for template in bank:
        groups[canon_prompt(template)].append(template)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    totals = {condition: {name: np.zeros((3, 3), dtype=int) for name in INTERFACES}
              for condition in CONDITIONS}
    for fold in range(5):
        test_t = make_test_pool(fold, groups, fold_groups)
        for condition in CONDITIONS:
            path = RESULTS / f"{condition}_fold{fold}_seed4.pt"
            model = TinyTransformer(
                vocab_size=17, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
            ).to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            for name, (symbols, facts) in INTERFACES.items():
                if condition == "RR_fixed" and name != "RR_native":
                    continue
                if condition == "CR_online" and name == "RR_native":
                    continue
                pred, _ = eval_interface(
                    model, test_t, symbols, facts, 0, device, 4, 9500 + fold,
                )
                add_matrix(totals[condition][name], test_t, pred)

    out = {}
    for condition in CONDITIONS:
        out[condition] = {}
        for name, matrix in totals[condition].items():
            if matrix.sum() == 0:
                continue
            row_sums = matrix.sum(axis=1, keepdims=True)
            normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums > 0)
            out[condition][name] = {
                "labels": ["TRUE", "FALSE", "UNKNOWN"],
                "counts": matrix.tolist(),
                "row_normalized": np.round(normalized, 4).tolist(),
            }
    path = Path("research/results/e49_confusion.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
