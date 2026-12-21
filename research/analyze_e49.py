"""Summarize E49 with fold-clustered paired differences."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    path = Path("research/results/e49_full/e49_online_augmentation.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    by = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for interface in ("native", "raw_seen", "raw_unseen", "canonical"):
            by[(row["condition"], interface)][row["fold"]].append(row[interface]["balanced_acc"])
    means = {key: {fold: float(np.mean(vals)) for fold, vals in folds.items()} for key, folds in by.items()}

    def paired(a, b):
        diffs = np.array([means[a][fold] - means[b][fold] for fold in range(5)])
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(10000):
            idx = rng.choice(5, size=5, replace=True)
            boot.append(float(diffs[idx].mean()))
        return {
            "mean": float(diffs.mean()),
            "folds": diffs.tolist(),
            "lo": float(np.quantile(boot, 0.025)),
            "hi": float(np.quantile(boot, 0.975)),
        }

    out = {
        "cr_canonical_minus_cc_canonical": paired(("CR_online", "canonical"), ("CC_fixed", "canonical")),
        "cr_canonical_minus_rr_fixed_native": paired(("CR_online", "canonical"), ("RR_fixed", "native")),
        "rr_online_raw_unseen_minus_rr_fixed_raw_unseen": paired(("RR_online", "raw_unseen"), ("RR_fixed", "raw_unseen")),
        "rr_fixed_false_minus_unknown": {
            "mean": float(np.mean([
                row["native"]["false_acc"] - row["native"]["unknown_acc"]
                for row in rows if row["condition"] == "RR_fixed"
            ])),
            "folds": [
                float(np.mean([
                    row["native"]["false_acc"] - row["native"]["unknown_acc"]
                    for row in rows if row["condition"] == "RR_fixed" and row["fold"] == fold
                ]))
                for fold in range(5)
            ],
        },
        "gbm_mean": float(np.mean([v["balanced_acc"] for v in data["gbm"].values()])),
        "gbm_folds": [float(v["balanced_acc"]) for v in data["gbm"].values()],
    }
    Path("research/results/e49_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
