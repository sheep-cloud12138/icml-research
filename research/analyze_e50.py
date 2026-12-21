"""Summarize E50 dose curves and score the frozen predictions."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "research" / "results" / "e50_full" / "e50_dose_response.json"


def rank(values):
    order = np.argsort(np.asarray(values, dtype=float), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(len(order), dtype=float)
    return ranks


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def fold_means(rows, condition, interface):
    grouped = defaultdict(list)
    for row in rows:
        if row["name"] == condition:
            grouped[row["fold"]].append(row["test"][interface]["balanced_acc"])
    return {fold: float(np.mean(values)) for fold, values in grouped.items()}


def paired_bootstrap(rows, left, right, interface):
    a = fold_means(rows, left, interface)
    b = fold_means(rows, right, interface)
    folds = sorted(set(a) & set(b))
    diffs = np.array([a[f] - b[f] for f in folds], dtype=float)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(5000):
        idx = rng.choice(len(diffs), size=len(diffs), replace=True)
        draws.append(float(np.mean(diffs[idx])))
    return {
        "mean": float(np.mean(diffs)),
        "lo": float(np.quantile(draws, 0.025)),
        "hi": float(np.quantile(draws, 0.975)),
        "folds": [float(v) for v in diffs],
    }


def main():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    rows = data["rows"]
    names = list(data["summary"])
    fact_names = [f"fact{p:.2f}_symbol1.00" for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    symbol_names = [f"fact0.00_symbol{p:.2f}" for p in (0.0, 0.25, 0.5, 0.75, 1.0)]

    table = {}
    for name in names:
        table[name] = {
            interface: float(data["summary"][name][interface]["mean"])
            for interface in ("cc", "cr", "rc", "rr")
        }

    fact_curve = [table[n]["cc"] for n in fact_names]
    symbol_curve = [table[n]["cc"] for n in symbol_names]
    fact_rho = spearman([0.0, 0.25, 0.5, 0.75, 1.0], fact_curve)
    symbol_rho = spearman([0.0, 0.25, 0.5, 0.75, 1.0], symbol_curve)
    fact_endpoint = paired_bootstrap(rows, fact_names[0], fact_names[-1], "cc")
    symbol_endpoint = paired_bootstrap(rows, symbol_names[-1], symbol_names[0], "cc")

    cr = table["fact0.00_symbol1.00"]
    cc = table["fact0.00_symbol0.00"]
    rr = table["fact1.00_symbol1.00"]
    cr_preserve = min(cr["cc"], cr["cr"])
    cr_randomize = max(cr["rc"], cr["rr"])
    cr_gap = cr_preserve - cr_randomize
    cr_symbol_gap = abs(cr["cc"] - cr["cr"])

    status = {
        "E50-P1": bool(fact_endpoint["mean"] >= 0.12 and fact_rho <= -0.80),
        "E50-P2": bool(symbol_endpoint["mean"] >= 0.05 and symbol_rho >= 0.60),
        "E50-P3": bool(cr["cc"] > 0.85 and cr["cr"] > 0.85
                       and cr["rc"] <= 0.75 and cr["rr"] <= 0.75 and cr_gap >= 0.15),
        "E50-P4": bool(cr_symbol_gap <= 0.04),
    }
    payload = {
        "table": table,
        "fact_curve": {"conditions": fact_names, "cc": fact_curve, "spearman": fact_rho},
        "symbol_curve": {"conditions": symbol_names, "cc": symbol_curve, "spearman": symbol_rho},
        "fact_endpoint": fact_endpoint,
        "symbol_endpoint": symbol_endpoint,
        "cr_preserve_minus_randomize": cr_gap,
        "cr_cc_minus_cr": cr["cc"] - cr["cr"],
        "status": status,
    }
    (RESULT.parent / "e50_analysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
