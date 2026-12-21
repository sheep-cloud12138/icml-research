"""Fold-cluster bootstrap for shared-bank structural comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_rows(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def paired_values(rows_a, rows_b, key_a="five", key_b=None):
    key_b = key_a if key_b is None else key_b
    a = {(r["fold"], r["seed"]): r[key_a]["balanced"] for r in rows_a}
    b = {(r["fold"], r["seed"]): r[key_b]["balanced"] for r in rows_b}
    keys = sorted(set(a) & set(b))
    return keys, np.array([a[k] - b[k] for k in keys])


def cluster_interval(keys, values, draws: int, seed: int):
    folds = np.array(sorted({k[0] for k in keys}))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(folds, size=len(folds), replace=True)
        estimates.append(float(np.mean([
            values[i] for i, key in enumerate(keys) if key[0] in sampled
        ])))
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(keys, values, draws: int, seed: int):
    lo, hi = cluster_interval(keys, values, draws, seed)
    return {
        "mean": float(values.mean()),
        "ci95": [lo, hi],
        "positive_runs": int((values > 0).sum()),
        "runs": int(len(values)),
    }


def select(rows, condition, position_mode=None):
    return [
        r for r in rows
        if r["condition"] == condition
        and (position_mode is None or r["position_mode"] == position_mode)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e33", type=Path, default=Path("research/results/e33_five_element_allfolds.json"))
    ap.add_argument("--e39", type=Path, default=Path("research/results/e39_recipe_ood_allfolds.json"))
    ap.add_argument("--e41", type=Path, default=Path("research/results/e41_position_ablation.json"))
    ap.add_argument("--e42", type=Path, default=Path("research/results/e42_six_element_ood.json"))
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=Path("research/results/fold_cluster_bootstrap.json"))
    args = ap.parse_args()

    e33 = load_rows(args.e33)
    e39 = load_rows(args.e39)
    rr = select(e33, "random_random")
    cc = select(e33, "canonical_canonical")
    comparisons = {
        "asymmetric_minus_cc": paired_values(e39, cc),
        "asymmetric_minus_rr": paired_values(e39, rr),
        "cc_minus_rr": paired_values(cc, rr),
    }
    result = {
        "draws": args.draws,
        "seed": args.seed,
        "unit": "fold",
        "comparisons": {
            name: summarize(keys, values, args.draws, args.seed)
            for name, (keys, values) in comparisons.items()
        },
    }

    e41 = load_rows(args.e41)
    e41_result = {}
    for mode in ("learned", "none"):
        keys, values = paired_values(
            select(e41, "random_canonical", mode),
            select(e41, "random_random", mode),
            "seen",
        )
        e41_result[f"canonical_minus_random_{mode}"] = summarize(
            keys, values, args.draws, args.seed
        )
    keyed = {}
    for mode in ("learned", "none"):
        for condition in ("random_canonical", "random_random"):
            for r in select(e41, condition, mode):
                keyed[(mode, condition, r["fold"], r["seed"])] = r["seen"]["balanced"]
    keys = sorted({(fold, seed) for _, _, fold, seed in keyed})
    did = np.array([
        (keyed[("learned", "random_canonical", *key)] - keyed[("learned", "random_random", *key)])
        - (keyed[("none", "random_canonical", *key)] - keyed[("none", "random_random", *key)])
        for key in keys
    ])
    e41_result["difference_in_differences"] = summarize(
        keys, did, args.draws, args.seed
    )
    result["e41_position_ablation"] = e41_result

    e42 = load_rows(args.e42)
    asym = select(e42, "random_canonical")
    cc6 = select(e42, "canonical_canonical")
    rr6 = select(e42, "random_random")
    result["e42_six_element"] = {
        "asymmetric_minus_cc": summarize(
            *paired_values(asym, cc6, "canonical", "canonical"), args.draws, args.seed
        ),
        "asymmetric_minus_rr_native": summarize(
            *paired_values(asym, rr6, "canonical", "native"), args.draws, args.seed
        ),
        "asymmetric_minus_rr_canonical": summarize(
            *paired_values(asym, rr6, "canonical", "canonical"), args.draws, args.seed
        ),
        "cc_minus_rr_native": summarize(
            *paired_values(cc6, rr6, "canonical", "native"), args.draws, args.seed
        ),
    }

    for group in ("comparisons", "e41_position_ablation", "e42_six_element"):
        for name, value in result[group].items():
            print(group, name, value, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
