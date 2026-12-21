"""E0: exact data and surface-statistics check. No model training."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .poset_data import (
    FALSE,
    LABEL_NAMES,
    TRUE,
    UNKNOWN,
    enumerate_posets,
    make_balanced_episodes,
    relation_label_open,
    sample_episode,
    shortest_positive_path,
    transitive_closure,
    version_space,
)


def entropy(p: float) -> float:
    if not 0.0 < p < 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def describe(ep, posets):
    facts_pos = set(ep.facts_pos)
    facts_neg = set(ep.facts_neg)
    m = np.zeros((ep.n, ep.n), dtype=bool)
    for i, j in facts_pos:
        m[i, j] = True
    a, b = ep.query
    # Measure path length on the displayed facts, not the transitive closure.
    path_len = shortest_positive_path(m, a, b)
    reverse_path_len = shortest_positive_path(m, b, a)
    direct = int(
        ep.query in facts_pos
        or ep.query in facts_neg
        or (b, a) in facts_pos
        or (b, a) in facts_neg
    )
    if ep.mode == "closed_full":
        consistent, post = 1, float(ep.label == TRUE)
        exact_label = ep.label
    else:
        consistent, _, post = version_space(posets, facts_pos, facts_neg, ep.query)
        exact_label = TRUE if post == 1.0 else FALSE if post == 0.0 else UNKNOWN
    return {
        "n": ep.n,
        "mode": ep.mode,
        "label": ep.label,
        "posterior_true": post,
        "exact_label": exact_label,
        "consistent": consistent,
        "n_pos": len(facts_pos),
        "n_neg": len(facts_neg),
        "n_facts": len(facts_pos) + len(facts_neg),
        "token_len": 2 + 4 * (len(facts_pos) + len(facts_neg)) + 4,
        "direct_witness": direct,
        "positive_path_len": path_len,
        "reverse_path_len": reverse_path_len,
        "posterior_entropy": entropy(post),
    }


def summarize(rows):
    by_mode_label = defaultdict(list)
    for r in rows:
        by_mode_label[(r["mode"], r["label"])].append(r)
    summary = {}
    for (mode, label), group in sorted(by_mode_label.items()):
        summary[f"{mode}/{LABEL_NAMES[label]}"] = {
            "count": len(group),
            "mean_pos": float(np.mean([x["n_pos"] for x in group])),
            "mean_neg": float(np.mean([x["n_neg"] for x in group])),
            "mean_facts": float(np.mean([x["n_facts"] for x in group])),
            "mean_token_len": float(np.mean([x["token_len"] for x in group])),
            "direct_witness_fraction": float(np.mean([x["direct_witness"] for x in group])),
            "mean_posterior_entropy": float(np.mean([x["posterior_entropy"] for x in group])),
            "mean_positive_path_len": float(np.mean([x["positive_path_len"] for x in group if x["positive_path_len"] is not None])) if any(x["positive_path_len"] is not None for x in group) else None,
            "mean_reverse_path_len": float(np.mean([x["reverse_path_len"] for x in group if x["reverse_path_len"] is not None])) if any(x["reverse_path_len"] is not None for x in group) else None,
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e0"))
    ap.add_argument("--n-per-label", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    posets = enumerate_posets(4)

    # Unbalanced prevalence, before any label-conditioned sampling.
    prevalence = {}
    for mode in ("open_full", "closed_full", "open_mixed"):
        counts = Counter()
        for _ in range(3000):
            ep = sample_episode(rng, posets, 4, mode)
            if ep is not None:
                counts[LABEL_NAMES[ep.label]] += 1
        prevalence[mode] = dict(counts)

    rows = []
    for mode in ("open_full", "closed_full", "open_mixed"):
        labels = (TRUE, FALSE) if mode == "closed_full" else (TRUE, FALSE, UNKNOWN)
        episodes = make_balanced_episodes(rng, posets, 4, mode, args.n_per_label, labels=labels)
        for ep in episodes:
            rows.append(describe(ep, posets))

    bad = [r for r in rows if r["label"] != r["exact_label"]]
    summary = summarize(rows)
    report = {
        "n_posets": len(posets),
        "prevalence_unbalanced": prevalence,
        "summary": summary,
        "theorem_label_mismatches": len(bad),
        "prediction_checks": {
            "E0-P1_open_unknown_ge_15pct": bool((prevalence["open_full"].get("unknown", 0) / max(1, sum(prevalence["open_full"].values()))) >= 0.15),
            "E0-P1_closed_unknown_zero": bool(prevalence["closed_full"].get("unknown", 0) == 0),
            "E0-P2_balanced_labels": bool(all(
                abs(sum(1 for r in rows if r["mode"] == m and r["label"] == l) / max(1, sum(1 for r in rows if r["mode"] == m)) - 1 / len(labels))
                <= 0.05
                for m, labels in [("open_full", (TRUE, FALSE, UNKNOWN)), ("open_mixed", (TRUE, FALSE, UNKNOWN))]
                for l in labels
            )),
            "E0-P3_no_direct_witness_ge_80pct": bool(np.mean([not r["direct_witness"] for r in rows if r["mode"] != "closed_full"]) >= 0.80),
            "E0-P4_middle_posterior_ge_10pct": bool(np.mean([0.1 <= r["posterior_true"] <= 0.9 for r in rows if r["mode"] != "closed_full"]) >= 0.10),
        },
    }
    (args.out / "e0_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.out / "e0_examples.jsonl").open("w", encoding="utf-8") as f:
        for r in rows[:2000]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

