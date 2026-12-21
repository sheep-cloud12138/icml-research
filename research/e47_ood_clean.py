"""E47: five-element structural OOD for the clean-split E45 models."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.open_world_poset.e1 import evaluate
from experiments.open_world_poset.e20_structural_ood import build_five_bank, sample_unique, sample_forced, paired_examples, summarize, load_tiny
from experiments.open_world_poset.poset_data import FALSE, TRUE, UNKNOWN
from research.e45_orbit_open_world import render_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e47_ood_clean"))
    ap.add_argument("--base", type=Path, default=Path("research/results/e45_orbit_open_world_30_5seed"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-posets", type=int, default=4000)
    ap.add_argument("--n-unknown", type=int, default=350)
    ap.add_argument("--n-forced-true", type=int, default=200)
    ap.add_argument("--n-forced-false", type=int, default=500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(2020)
    bank = build_five_bank(rng, n_posets=args.n_posets)
    std_t = sample_unique(bank, TRUE, args.n_unknown, np.random.default_rng(2021))
    std_t += sample_unique(bank, FALSE, args.n_unknown, np.random.default_rng(2022))
    # sample_unique returns Examples; recover their templates is awkward, so
    # rebuild with the same RNGs at the Template level.
    bank_u_true = [t for t in bank if t.open_label == UNKNOWN and t.closed_label == TRUE]
    bank_u_false = [t for t in bank if t.open_label == UNKNOWN and t.closed_label == FALSE]
    idx_t = np.random.default_rng(2021).choice(len(bank_u_true), size=args.n_unknown, replace=False)
    idx_f = np.random.default_rng(2022).choice(len(bank_u_false), size=args.n_unknown, replace=False)
    unknown_templates = [bank_u_true[int(i)] for i in idx_t] + [bank_u_false[int(i)] for i in idx_f]
    ft = [t for t in bank if t.open_label == TRUE]
    ff = [t for t in bank if t.open_label == FALSE]
    forced_templates = [ft[int(i)] for i in np.random.default_rng(2023).choice(len(ft), size=args.n_forced_true, replace=False)]
    forced_templates += [ff[int(i)] for i in np.random.default_rng(2024).choice(len(ff), size=args.n_forced_false, replace=False)]
    upool = [t for t in bank if t.open_label == UNKNOWN]
    pidx = np.random.default_rng(2025).choice(len(upool), size=args.n_unknown, replace=False)
    paired_templates = [upool[int(i)] for i in pidx]

    output = {"benchmark": {"bank_templates": len(bank), "unknown": len(unknown_templates), "forced": len(forced_templates), "paired": len(paired_templates)}, "models": {}}
    for condition, rep in (("standard", "random"), ("fact_canon", "full"), ("full_canon", "full")):
        rows = []
        for seed in args.seeds:
            model = load_tiny(args.base, seed, device) if False else None
            # load_tiny assumes model_seed{seed}.pt; E45 names include condition.
            model = __import__("experiments.open_world_poset.tiny_model", fromlist=["TinyTransformer"]).TinyTransformer(
                vocab_size=16, width=128, layers=6, heads=4, ff_width=512, dropout=0.05
            ).to(device)
            state = torch.load(args.base / f"{condition}_seed{seed}.pt", map_location=device)
            model.load_state_dict(state)
            model.eval()
            standard = [render_template(t, rep, np.random.default_rng(5000 + i)) for i, t in enumerate(unknown_templates)]
            forced = [render_template(t, rep, np.random.default_rng(6000 + i)) for i, t in enumerate(forced_templates)]
            paired = []
            for i, t in enumerate(paired_templates):
                base = render_template(t, rep, np.random.default_rng(7000 + i))
                paired.append(replace(base, closed_label=TRUE))
                paired.append(replace(base, closed_label=FALSE))
            sr = evaluate(model, standard, device)
            fr = evaluate(model, forced, device)
            pr = evaluate(model, paired, device)
            row = {
                "seed": seed,
                "standard": summarize(sr["pred"], sr["open_label"], sr["closed_label"]),
                "paired": summarize(pr["pred"], pr["open_label"], pr["closed_label"]),
                "forced_true_acc": float((fr["pred"][fr["open_label"] == TRUE] == TRUE).mean()),
                "forced_false_acc": float((fr["pred"][fr["open_label"] == FALSE] == FALSE).mean()),
            }
            rows.append(row)
            print(json.dumps({"condition": condition, **row}, indent=2), flush=True)
        def mean(key):
            vals = []
            for row in rows:
                v = row
                for part in key.split("."):
                    v = v[part]
                vals.append(float(v))
            return {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)), "values": vals}
        output["models"][condition] = {
            "seeds": rows,
            "aggregate": {
                "standard_delta": mean("standard.delta"),
                "standard_unknown_acc": mean("standard.unknown_acc"),
                "standard_false_share_committed": mean("standard.false_share_committed"),
                "paired_false_share_committed": mean("paired.false_share_committed"),
                "paired_unknown_acc": mean("paired.unknown_acc"),
                "forced_true_acc": mean("forced_true_acc"),
                "forced_false_acc": mean("forced_false_acc"),
            },
        }
    (args.out / "e47_ood_clean.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
