"""Exact pair-level decomposition of hidden-truth AUC."""

from __future__ import annotations

import numpy as np


def decompose_auc(score, labels, keys):
    score = np.asarray(score, dtype=float)
    labels = np.asarray(labels, dtype=int)
    keys = list(keys)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    total_pairs = len(positives) * len(negatives)
    within_pairs = 0
    within_concordant = 0.0
    between_concordant = 0.0
    for positive in positives:
        differences = score[positive] - score[negatives]
        concordance = (differences > 0).astype(float) + 0.5 * (differences == 0)
        same_class = np.array(
            [keys[j] == keys[positive] for j in negatives], dtype=bool
        )
        within_pairs += int(same_class.sum())
        within_concordant += float(concordance[same_class].sum())
        between_concordant += float(concordance[~same_class].sum())
    between_pairs = total_pairs - within_pairs
    return {
        "overall_auc": float((within_concordant + between_concordant) / total_pairs),
        "within_pairs": int(within_pairs),
        "between_pairs": int(between_pairs),
        "within_pair_share": float(within_pairs / total_pairs),
        "within_auc": float(within_concordant / within_pairs)
        if within_pairs
        else float("nan"),
        "between_auc": float(between_concordant / between_pairs)
        if between_pairs
        else float("nan"),
        "within_contribution": float(within_concordant / total_pairs),
        "between_contribution": float(between_concordant / total_pairs),
    }
