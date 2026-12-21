"""Verify that the paper's headline numbers match the saved full results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(root: Path, relative: str):
    return json.loads((root / relative).read_text(encoding="utf-8"))


def check(actual, expected, name, tol=5e-4):
    if not math.isclose(float(actual), float(expected), abs_tol=tol):
        raise AssertionError(f"{name}: got {actual:.6f}, expected {expected:.6f}")
    print(f"PASS {name}: {actual:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "research/results")
    args = parser.parse_args()
    root = args.results_root

    e49 = load(root, "e49_full/e49_online_augmentation.json")
    if len(e49["folds"]) != 5:
        raise AssertionError("E49 must contain five folds")
    for fold, payload in e49["folds"].items():
        if any(int(value) != 0 for value in payload["overlap"].values()):
            raise AssertionError(f"E49 fold {fold} has canonical overlap")
        for condition, rows in payload["conditions"].items():
            if len(rows) != 5:
                raise AssertionError(f"E49 {condition} fold {fold} must have five seeds")
    check(e49["summary"]["RR_fixed"]["native"]["mean"], 0.7322, "E49 RR-fixed native")
    check(e49["summary"]["CR_online"]["canonical"]["mean"], 0.9078, "E49 CR-online canonical")
    check(e49["summary"]["CC_fixed"]["canonical"]["mean"], 0.7986, "E49 CC-fixed canonical")

    e61 = load(root, "e61_probe_across_seeds.json")
    rr = e61["aggregate"]["RR_fixed"]
    cr = e61["aggregate"]["CR_online"]
    check(rr["model_recalls"]["UNKNOWN"]["mean"], 0.4459, "E61 RR UNKNOWN recall")
    check(rr["model_recalls"]["FALSE"]["mean"], 0.8532, "E61 RR FALSE recall")
    check(rr["linear"]["final"]["layer3"]["mean"], 0.7282, "E61 RR layer-3 probe")
    check(cr["model_recalls"]["UNKNOWN"]["mean"], 0.9091, "E61 CR UNKNOWN recall")
    check(cr["linear"]["final"]["layer3"]["mean"], 0.9600, "E61 CR layer-3 probe")
    check(cr["mlp"]["layer3"]["mean"], 0.9626, "E61 CR MLP probe")

    e62 = load(root, "e62_fact_order_dose_probe.json")
    check(e62["summary"]["0.00"]["unknown_recall"], 0.9237, "E62 p=0 UNKNOWN recall")
    check(e62["summary"]["1.00"]["unknown_recall"], 0.4652, "E62 p=1 UNKNOWN recall")
    check(e62["probe_unknown_correlation"], 0.8637, "E62 probe-behavior correlation")

    e78 = load(root, "e78_readout_steering.json")
    rr78 = e78["summary"]["RR_fixed"]
    check(rr78["test_base"]["balanced"], 0.7227, "E78 base balanced")
    check(rr78["test_steered"]["balanced"], 0.7153, "E78 steered balanced")
    check(rr78["test_steered"]["UNKNOWN"], 0.3980, "E78 steered UNKNOWN recall")
    check(rr78["test_steered"]["FALSE"], 0.8513, "E78 steered FALSE recall")
    check(rr78["test_permuted"]["UNKNOWN"], 0.4117, "E78 permuted UNKNOWN recall")
    check(rr78["test_permuted"]["balanced"], 0.7292, "E78 permuted balanced")
    if any(e78["status"].values()):
        raise AssertionError("E78 predictions must remain negative")
    print("PASS E78 negative causal status")


if __name__ == "__main__":
    main()
