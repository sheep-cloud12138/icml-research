"""E74: test-time fact-order ensembling on the main E49 checkpoints."""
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
from research.e49_online_augmentation import (
    average_probs,
    balanced_from_pred,
    render_fresh,
)


COUNTS = {(TRUE, None): 120, (FALSE, None): 300, (UNKNOWN, TRUE): 300, (UNKNOWN, FALSE): 300}


def load_model(path: Path, device):
    model = TinyTransformer(
        vocab_size=17, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
    ).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def variants_for(templates, k, seed):
    rng = np.random.default_rng(seed)
    return [
        [render_fresh(t, "random", "random", rng) for t in templates]
        for _ in range(k)
    ]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path("research/results/e74_fact_ensemble_main.json")
    bank = build_partial_bank(
        enumerate_posets(4), np.random.default_rng(8100), repeats=250, max_per_poset=400
    )
    groups = defaultdict(list)
    for t in bank:
        groups[canon_prompt(t)].append(t)
    fold_groups = defaultdict(list)
    for key in groups:
        fold_groups[bucket(key)].append(key)

    rows = []
    for fold in range(5):
        test_keys = set(fold_groups[fold])
        test = sample_templates(
            [t for key in test_keys for t in groups[key]], COUNTS,
            np.random.default_rng(9200 + fold),
        )
        rr = load_model(Path(f"research/results/e49_full/RR_fixed_fold{fold}_seed4.pt"), device)
        cr = load_model(Path(f"research/results/e49_full/CR_online_fold{fold}_seed4.pt"), device)
        row = {"fold": fold, "test_n": len(test), "rr": {}, "cr_canonical": {}}
        for k in (1, 4, 16, 32):
            pred = average_probs(rr, variants_for(test, k, 7000 + fold * 100 + k), device)
            row["rr"][str(k)] = balanced_from_pred(test, pred)
        cr_examples = [render_fresh(t, "canon", "canon", np.random.default_rng(0)) for t in test]
        cr_pred = average_probs(cr, [cr_examples], device)
        row["cr_canonical"] = balanced_from_pred(test, cr_pred)
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {"rr": {}, "cr_canonical": {}}
    for k in ("1", "4", "16", "32"):
        summary["rr"][k] = {
            key: float(np.mean([r["rr"][k][key] for r in rows]))
            for key in ("balanced_acc", "true_acc", "false_acc", "unknown_acc")
        }
    summary["cr_canonical"] = {
        key: float(np.mean([r["cr_canonical"][key] for r in rows]))
        for key in ("balanced_acc", "true_acc", "false_acc", "unknown_acc")
    }
    status = {
        "E74-P1": bool(summary["rr"]["32"]["unknown_acc"] - summary["rr"]["1"]["unknown_acc"] >= 0.08),
        "E74-P2": bool(summary["cr_canonical"]["balanced_acc"] - summary["rr"]["32"]["balanced_acc"] >= 0.15),
        "E74-P3": bool(summary["rr"]["32"]["balanced_acc"] <= 0.85),
    }
    payload = {"scope": "E49 checkpoints; test-time fact/symbol ensemble", "summary": summary,
               "status": status, "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "status": status}, indent=2), flush=True)


if __name__ == "__main__":
    main()
