"""Write LaTeX number macros from the final result JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"


def load(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def p(value, digits=1):
    return f"{100.0 * float(value):.{digits}f}"


def fnum(value, digits=2):
    return f"{float(value):.{digits}f}"


def p_or_dash(value, digits=1):
    if value is None or not np_isfinite(value):
        return "--"
    return p(value, digits)


def np_isfinite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def mean(table):
    return table["mean"] if isinstance(table, dict) and "mean" in table else table


def ci_macros(prefix, table, digits=1):
    return {
        prefix: p(mean(table), digits),
        prefix + "Lo": p(table["lo"], digits),
        prefix + "Hi": p(table["hi"], digits),
    }


def main():
    d = load("final_metrics.json")
    std = d["standard"]["aggregate"]
    uni = d["uniform"]["aggregate"]
    py_s = d["pythia"]["standard"]["aggregate"]
    py_u = d["pythia"]["uniform"]["aggregate"]
    probe = d["abstention_probe"]
    aux = d["posterior_aux"]
    e1e = d["e1e"]["aggregate"]
    e1e_ci = d["e1e"]["ci"]
    paired = d["paired_eval"]

    def paired_value(model, test, key):
        family = "tiny" if model.startswith("tiny_") else "pythia"
        return p(paired[family][model][test]["aggregate"][key]["mean"])

    macros = {
        "NSeeds": str(std["n_seeds"]),
        "NPosets": "219",
        "NTrain": "6000",
        "NVal": "900",
        "NTest": "1280",
        "NUnknownStratum": "350",
        "LeakTemplates": "2083",
        "LeakTemplatesTotal": "2149",
        "LeakPct": "96.9",
        "LeakPrompts": "706",
        "LeakPromptsTotal": "729",
        "LeakPromptPct": "96.8",
    }
    names = {
        "Std": std,
        "Uni": uni,
    }
    fields = (
        "True",
        "False",
        "Unknown",
        "HidTrueFalse",
        "HidFalseFalse",
        "HidGap",
        "CommitTrue",
        "CommitFalse",
        "CommitGap",
        "ErrFalse",
        "PostAdjGap",
        "Probe",
        "ModelAUC",
        "PostAUC",
        "PromptAUC",
    )
    source = {
        "True": "true_acc",
        "False": "false_acc",
        "Unknown": "unknown_acc",
        "HidTrueFalse": "hidden_true_false_rate",
        "HidFalseFalse": "hidden_false_false_rate",
        "HidGap": "hidden_gap",
        "CommitTrue": "hidden_true_commit_false",
        "CommitFalse": "hidden_false_commit_false",
        "CommitGap": "commit_gap",
        "ErrFalse": "unknown_error_false_share",
        "PostAdjGap": "posterior_adjusted_gap",
        "Probe": "truth_probe_auc",
        "ModelAUC": "model_prob_true_auc",
        "PostAUC": "posterior_true_auc",
        "PromptAUC": "prompt_only_auc",
    }
    for prefix, table in names.items():
        for field in fields:
            key = source[field]
            if key not in table:
                continue
            payload = table[key]
            if field == "PromptAUC" and isinstance(payload, dict):
                if "test_auc" in payload:
                    macros[prefix + field] = p(payload["test_auc"])
                    macros[prefix + "PromptAUCVal"] = p(payload["val_auc"])
                else:
                    macros[prefix + field] = p(payload["mean"])
                continue
            macros.update(ci_macros(prefix + field, payload))
    # The linear prompt-only control and the exact posterior are scalar
    # references, not seed-level bootstrap quantities.
    macros["StdPromptLinearAUC"] = p(
        std["prompt_only_linear_auc"]["test_auc"]
    )
    macros["StdGapMin"] = p(min(std["hidden_gap"]["values"]))
    macros["StdGapMax"] = p(max(std["hidden_gap"]["values"]))
    macros["StdProbeMin"] = p(min(std["truth_probe_auc"]["values"]))
    macros["StdProbeMax"] = p(max(std["truth_probe_auc"]["values"]))
    macros["UniGapMin"] = p(min(uni["hidden_gap"]["values"]))
    macros["UniGapMax"] = p(max(uni["hidden_gap"]["values"]))
    macros["UniUnknownMin"] = p(min(uni["unknown_acc"]["values"]))
    macros["UniUnknownMax"] = p(max(uni["unknown_acc"]["values"]))

    pythia_fields = {
        "PytStdGap": ("standard", "hidden_gap"),
        "PytStdProbe": ("standard", "truth_probe_auc"),
        "PytStdCommitTrue": ("standard", "hidden_true_commit_false"),
        "PytStdCommitFalse": ("standard", "hidden_false_commit_false"),
        "PytStdEoneTrue": ("standard", "e1e_true_acc"),
        "PytStdEoneUnknown": ("standard", "e1e_unknown_acc"),
        "PytStdEoneErrFalse": ("standard", "e1e_unknown_error_false_share"),
        "PytUniGap": ("uniform", "hidden_gap"),
        "PytUniProbe": ("uniform", "truth_probe_auc"),
        "PytUniCommitTrue": ("uniform", "hidden_true_commit_false"),
        "PytUniCommitFalse": ("uniform", "hidden_false_commit_false"),
        "PytUniEoneTrue": ("uniform", "e1e_true_acc"),
        "PytUniEoneUnknown": ("uniform", "e1e_unknown_acc"),
        "PytUniEoneErrFalse": ("uniform", "e1e_unknown_error_false_share"),
    }
    for macro, (which, key) in pythia_fields.items():
        table = d["pythia"][which]["aggregate"][key]
        macros.update(ci_macros(macro, table))
    macros["PytUniCommitOverall"] = p(
        (py_u["hidden_true_commit_false"]["mean"] * 0.5
         + py_u["hidden_false_commit_false"]["mean"] * 0.5)
    )
    macros["PytStdCommitOverall"] = p(
        (py_s["hidden_true_commit_false"]["mean"] * 0.5
         + py_s["hidden_false_commit_false"]["mean"] * 0.5)
    )

    macros.update(
        {
            "ProbeAUC": p(probe["mean_probe_auc"]),
            "ProbeUnknownBase": p(probe["baseline_unknown"]),
            "ProbeUnknownChosen": p(probe["chosen_unknown"]),
            "ProbeBalancedBase": p(probe["baseline_balanced"]),
            "ProbeBalancedChosen": p(probe["chosen_balanced"]),
            "ProbeDeltaUnknown": p(probe["chosen_unknown"] - probe["baseline_unknown"]),
            "ProbeDeltaBalanced": p(probe["chosen_balanced"] - probe["baseline_balanced"]),
            "AuxTrue": p(aux["mean_test"]["open_true_acc"]),
            "AuxFalse": p(aux["mean_test"]["open_false_acc"]),
            "AuxUnknown": p(aux["mean_test"]["open_unknown_acc"]),
            "AuxGap": p(aux["mean_gap"]),
            "EoneTrue": p(e1e["mean_test"]["open_true_acc"]),
            "EoneFalse": p(e1e["mean_test"]["open_false_acc"]),
            "EoneUnknown": p(e1e["mean_test"]["open_unknown_acc"]),
            "EoneGap": p(e1e["mean_test"]["true_unknown_gap"]),
            "EoneTrueLo": p(e1e_ci["test_open"]["0"]["lo"]),
            "EoneTrueHi": p(e1e_ci["test_open"]["0"]["hi"]),
            "EoneFalseLo": p(e1e_ci["test_open"]["1"]["lo"]),
            "EoneFalseHi": p(e1e_ci["test_open"]["1"]["hi"]),
            "EoneUnknownLo": p(e1e_ci["test_open"]["2"]["lo"]),
            "EoneUnknownHi": p(e1e_ci["test_open"]["2"]["hi"]),
            "EoneGapLo": p(e1e_ci["test_open"]["true_minus_unknown"]["lo"]),
            "EoneGapHi": p(e1e_ci["test_open"]["true_minus_unknown"]["hi"]),
            "EoneErrFalse": p(e1e_ci["unknown_error_false_share"]["mean"]),
            "EoneErrFalseLo": p(e1e_ci["unknown_error_false_share"]["lo"]),
            "EoneErrFalseHi": p(e1e_ci["unknown_error_false_share"]["hi"]),
            "EoneSevenTrue": p(e1e_ci["test7"]["0"]["mean"]),
            "EoneSevenFalse": p(e1e_ci["test7"]["1"]["mean"]),
            "EoneSevenUnknown": p(e1e_ci["test7"]["2"]["mean"]),
            "EoneSevenGap": p(e1e_ci["test7"]["true_minus_unknown"]["mean"]),
            "EoneSevenGapLo": p(e1e_ci["test7"]["true_minus_unknown"]["lo"]),
            "EoneSevenGapHi": p(e1e_ci["test7"]["true_minus_unknown"]["hi"]),
        }
    )

    e20_path = RESULTS / "e20_structural_ood" / "e20_structural_ood.json"
    if e20_path.exists():
        e20 = json.loads(e20_path.read_text(encoding="utf-8"))
        macros["OodBank"] = str(e20["benchmark"]["bank_templates"])
        for source_name, prefix in (
            ("tiny_standard", "OodStd"),
            ("tiny_balanced_prompt", "OodBal"),
        ):
            aggregate = e20["models"][source_name]["aggregate"]
            macros[prefix + "Gap"] = p(aggregate["standard_delta"]["mean"])
            macros[prefix + "Unknown"] = p(aggregate["standard_unknown_acc"]["mean"])
            macros[prefix + "PairedCommit"] = p(aggregate["paired_false_share_committed"]["mean"])
            macros[prefix + "ForcedTrue"] = p(aggregate["forced_true_acc"]["mean"])

    e24_path = RESULTS / "e24_propensity_audit" / "e24_propensity_audit.json"
    if e24_path.exists():
        e24 = json.loads(e24_path.read_text(encoding="utf-8"))
        macros["PropAUC"] = p(e24["propensity"]["auc_test"])
        macros["PropPairs"] = fnum(
            e24["models"]["tiny_balanced_prompt"]["aggregate"]["n_pairs"]["mean"], 0
        )
        for source_name, prefix in (
            ("tiny_standard", "PropStd"),
            ("tiny_balanced_prompt", "PropBal"),
        ):
            aggregate = e24["models"][source_name]["aggregate"]
            raw = aggregate["raw_gap"]["mean"]
            matched = aggregate["matched_gap"]["mean"]
            macros[prefix + "RawGap"] = p(raw)
            macros[prefix + "MatchGap"] = p(matched)
            macros[prefix + "Reduction"] = p(1.0 - matched / raw) if raw else "--"
        macros["PropOverlapTrue"] = p(
            e24["models"]["tiny_balanced_prompt"]["aggregate"]["overlap_true"]["mean"]
        )
        macros["PropOverlapFalse"] = p(
            e24["models"]["tiny_balanced_prompt"]["aggregate"]["overlap_false"]["mean"]
        )
        macros["PropSMDBefore"] = fnum(
            e24["models"]["tiny_balanced_prompt"]["aggregate"]["smd_before"]["mean"]
        )
        macros["PropSMDAfter"] = fnum(
            e24["models"]["tiny_balanced_prompt"]["aggregate"]["smd_after"]["mean"]
        )

    e23_path = RESULTS / "e23_commitment_prior" / "e23_commitment_prior.json"
    if e23_path.exists():
        e23 = json.loads(e23_path.read_text(encoding="utf-8"))
        base = e23["aggregate"]["baseline"]
        calibrated = e23["aggregate"]["calibrated"]
        macros["CalBasePairedCommit"] = p_or_dash(base["paired_false_share_committed"]["mean"])
        macros["CalPairedCommit"] = p_or_dash(calibrated["paired_false_share_committed"]["mean"])
        macros["CalDrop"] = p_or_dash(
            base["paired_false_share_committed"]["mean"]
            - calibrated["paired_false_share_committed"]["mean"]
        )
        macros["CalBasePairedUnknown"] = p_or_dash(base["paired_unknown_acc"]["mean"])
        macros["CalPairedUnknown"] = p_or_dash(calibrated["paired_unknown_acc"]["mean"])
        macros["CalCommit"] = p_or_dash(calibrated["paired_commit_rate"]["mean"])
        macros["CalStdGap"] = p_or_dash(calibrated["standard_gap"]["mean"])
        macros["CalBaseStdBalanced"] = p_or_dash(base["standard_balanced_acc"]["mean"])
        macros["CalStdBalanced"] = p_or_dash(calibrated["standard_balanced_acc"]["mean"])
        macros["CalDelta"] = fnum(e23["selected"]["delta"])
        macros["CalTheta"] = fnum(e23["selected"]["theta"])
        cal_losses = [
            row["baseline_standard"]["forced_false_acc"]
            - row["calibrated_standard"]["forced_false_acc"]
            for row in e23["seeds"]
        ]
        macros["CalForcedFalseLoss"] = p_or_dash(sum(cal_losses) / len(cal_losses))

    e22_path = RESULTS / "e22_commitment_margin" / "e22_commitment_margin.json"
    if e22_path.exists():
        e22 = json.loads(e22_path.read_text(encoding="utf-8"))
        intervention = e22["aggregate"]["intervention"]
        baseline = e22["aggregate"]["baseline"]
        macros["E22PairedCommit"] = p_or_dash(intervention["paired_false_share_committed"]["mean"])
        macros["E22StdGap"] = p_or_dash(intervention["standard_gap"]["mean"])
        macros["E22BalancedLoss"] = p_or_dash(
            baseline["standard_true_acc"]["mean"] - intervention["standard_true_acc"]["mean"]
        )
        macros["E22Selected"] = fnum(e22["selected"]["margin"], 2) + "/" + fnum(e22["selected"]["lam"], 2)

    e23b_path = RESULTS / "e23b_per_checkpoint" / "e23b_per_checkpoint.json"
    if e23b_path.exists():
        e23b = json.loads(e23b_path.read_text(encoding="utf-8"))
        base = e23b["aggregate"]["baseline"]
        calibrated = e23b["aggregate"]["calibrated"]
        macros["CalBBasePairedCommit"] = p_or_dash(base["paired_false_share_committed"]["mean"])
        macros["CalBPairedCommit"] = p_or_dash(calibrated["paired_false_share_committed"]["mean"])
        macros["CalBDrop"] = p_or_dash(
            base["paired_false_share_committed"]["mean"]
            - calibrated["paired_false_share_committed"]["mean"]
        )
        macros["CalBBasePairedUnknown"] = p_or_dash(base["paired_unknown_acc"]["mean"])
        macros["CalBPairedUnknown"] = p_or_dash(calibrated["paired_unknown_acc"]["mean"])
        macros["CalBStdGap"] = p_or_dash(calibrated["standard_gap"]["mean"])
        macros["CalBBaseStdBalanced"] = p_or_dash(base["standard_balanced_acc"]["mean"])
        macros["CalBStdBalanced"] = p_or_dash(calibrated["standard_balanced_acc"]["mean"])
        macros["CalBCommit"] = p_or_dash(calibrated["paired_commit_rate"]["mean"])
        macros["CalBForcedFalseLossMin"] = p_or_dash(
            min(
                row["baseline_standard"]["forced_false_acc"]
                - row["calibrated_standard"]["forced_false_acc"]
                for row in e23b["seeds"]
            )
        )
        macros["CalBForcedFalseLossMax"] = p_or_dash(
            max(
                row["baseline_standard"]["forced_false_acc"]
                - row["calibrated_standard"]["forced_false_acc"]
                for row in e23b["seeds"]
            )
        )
        macros["CalBViolations"] = str(
            sum(
                row["baseline_standard"]["forced_false_acc"]
                - row["calibrated_standard"]["forced_false_acc"]
                > 0.10
                for row in e23b["seeds"]
            )
        )

    e25_path = RESULTS / "e25_fixed_direction" / "e25_fixed_direction.json"
    if e25_path.exists():
        e25 = json.loads(e25_path.read_text(encoding="utf-8"))
        base = e25["aggregate"]["baseline"]
        calibrated = e25["aggregate"]["calibrated"]
        macros["FixBasePairedCommit"] = p_or_dash(base["paired_false_share_committed"]["mean"])
        macros["FixPairedCommit"] = p_or_dash(calibrated["paired_false_share_committed"]["mean"])
        macros["FixDrop"] = p_or_dash(
            base["paired_false_share_committed"]["mean"]
            - calibrated["paired_false_share_committed"]["mean"]
        )
        macros["FixBaseUnknown"] = p_or_dash(base["paired_unknown_acc"]["mean"])
        macros["FixUnknown"] = p_or_dash(calibrated["paired_unknown_acc"]["mean"])
        macros["FixStdGap"] = p_or_dash(calibrated["standard_gap"]["mean"])
        macros["FixBaseStdBalanced"] = p_or_dash(base["standard_balanced_acc"]["mean"])
        macros["FixStdBalanced"] = p_or_dash(calibrated["standard_balanced_acc"]["mean"])
        macros["FixForcedFalseBase"] = p_or_dash(base["forced_false_acc"]["mean"])
        macros["FixForcedFalse"] = p_or_dash(calibrated["forced_false_acc"]["mean"])
        macros["FixForcedFalseLoss"] = p_or_dash(
            base["forced_false_acc"]["mean"] - calibrated["forced_false_acc"]["mean"]
        )
        macros["FixCommit"] = p_or_dash(calibrated["paired_commit_rate"]["mean"])

    canon_path = RESULTS / "canonical_overlap" / "canonical_overlap.json"
    if canon_path.exists():
        canon = json.loads(canon_path.read_text(encoding="utf-8"))
        macros["CanonRows"] = str(canon["n_unknown_rows"])
        macros["CanonExact"] = str(canon["n_exact_token_sequences"])
        macros["CanonClasses"] = str(canon["n_canonical_classes"])
        macros["CanonShared"] = str(canon["canonical_shared"])
        macros["CanonTrueOnly"] = str(canon["canonical_true_only"])
        macros["CanonFalseOnly"] = str(canon["canonical_false_only"])

    within_path = RESULTS / "within_class" / "within_class.json"
    if within_path.exists():
        within = json.loads(within_path.read_text(encoding="utf-8"))
        macros["WithinClasses"] = str(within["n_shared_classes"])
        macros["WithinRows"] = str(within["n_shared_rows"])
        macros["WithinTrue"] = str(within["n_shared_true"])
        macros["WithinFalse"] = str(within["n_shared_false"])
        for model, prefix in (
            ("tiny_standard", "WithinStd"),
            ("tiny_balanced", "WithinBal"),
        ):
            aggregate = within["models"][model]
            macros[prefix + "Probe"] = p(aggregate["probe_overall_auc"]["mean"])
            macros[prefix + "ProbeWithin"] = p(
                aggregate["probe_within_class_auc"]["mean"]
            )
            macros[prefix + "ProbeWithinLo"] = p(
                aggregate["probe_within_class_auc"]["lo"]
            )
            macros[prefix + "ProbeWithinHi"] = p(
                aggregate["probe_within_class_auc"]["hi"]
            )
            macros[prefix + "PTrue"] = p(aggregate["ptrue_overall_auc"]["mean"])
            macros[prefix + "PTrueWithin"] = p(
                aggregate["ptrue_within_class_auc"]["mean"]
            )
            macros[prefix + "PTrueWithinLo"] = p(
                aggregate["ptrue_within_class_auc"]["lo"]
            )
            macros[prefix + "PTrueWithinHi"] = p(
                aggregate["ptrue_within_class_auc"]["hi"]
            )
        macros["WithinPrompt"] = "50.0"
        macros["WithinPromptDrop"] = p(
            (std["prompt_only_auc"]["test_auc"] if isinstance(std["prompt_only_auc"], dict) else std["prompt_only_auc"])
            - 0.5
        )
    pythia_within_path = RESULTS / "within_class" / "within_class_pythia.json"
    if pythia_within_path.exists():
        pythia_within = json.loads(pythia_within_path.read_text(encoding="utf-8"))
        for model, prefix in (
            ("pythia_standard", "PytWithinStd"),
            ("pythia_balanced", "PytWithinBal"),
        ):
            aggregate = pythia_within["models"][model]
            macros[prefix + "Classes"] = str(aggregate["n_shared_classes"])
            macros[prefix + "Rows"] = str(aggregate["n_shared_rows"])
            macros[prefix + "Probe"] = p(aggregate["probe_overall_auc"]["mean"])
            macros[prefix + "ProbeWithin"] = p(
                aggregate["probe_within_class_auc"]["mean"]
            )
            macros[prefix + "ProbeWithinLo"] = p(
                aggregate["probe_within_class_auc"]["lo"]
            )
            macros[prefix + "ProbeWithinHi"] = p(
                aggregate["probe_within_class_auc"]["hi"]
            )
            macros[prefix + "PTrue"] = p(aggregate["ptrue_overall_auc"]["mean"])
            macros[prefix + "PTrueWithin"] = p(
                aggregate["ptrue_within_class_auc"]["mean"]
            )
            macros[prefix + "PTrueWithinLo"] = p(
                aggregate["ptrue_within_class_auc"]["lo"]
            )
            macros[prefix + "PTrueWithinHi"] = p(
                aggregate["ptrue_within_class_auc"]["hi"]
            )

    qwen_path = RESULTS / "e19_qwen_smoke" / "e19_qwen_smoke.json"
    if qwen_path.exists():
        qwen = json.loads(qwen_path.read_text(encoding="utf-8"))
        macros["QwenClasses"] = str(qwen["shared_classes"]["n_shared_classes"])
        macros["QwenRows"] = str(qwen["shared_classes"]["n_shared_rows"])
        macros["QwenGap"] = p(qwen["standard_stratified"]["delta"])
        macros["QwenPairedGap"] = p(qwen["paired_prompts"]["delta"])
        macros["QwenPairedCommit"] = p(
            qwen["paired_prompts"]["false_share_committed"]
        )
        macros["QwenProbe"] = p(qwen["probe"]["overall_auc"])
        macros["QwenProbeWithin"] = p(qwen["probe"]["within_class_auc"])
        macros["QwenPTrue"] = p(qwen["ptrue"]["overall_auc"])
        macros["QwenPTrueWithin"] = p(qwen["ptrue"]["within_class_auc"])
    macros.update(
        {
            "TinyStdStdTestGap": paired_value("tiny_standard", "standard_stratified", "delta"),
            "TinyStdPairedGap": paired_value("tiny_standard", "paired_prompts", "delta"),
            "TinyBalStdTestGap": paired_value("tiny_balanced_prompt", "standard_stratified", "delta"),
            "TinyBalPairedGap": paired_value("tiny_balanced_prompt", "paired_prompts", "delta"),
            "TinyStdStdTestCTrue": paired_value("tiny_standard", "standard_stratified", "hidden_true_commit_false"),
            "TinyStdStdTestCFalse": paired_value("tiny_standard", "standard_stratified", "hidden_false_commit_false"),
            "TinyStdStdTestErrF": paired_value("tiny_standard", "standard_stratified", "false_share_committed"),
            "TinyStdStdTestUnk": paired_value("tiny_standard", "standard_stratified", "unknown_acc"),
            "TinyStdPairedCommit": paired_value("tiny_standard", "paired_prompts", "false_share_committed"),
            "TinyStdPairedUnk": paired_value("tiny_standard", "paired_prompts", "unknown_acc"),
            "TinyBalStdTestCTrue": paired_value("tiny_balanced_prompt", "standard_stratified", "hidden_true_commit_false"),
            "TinyBalStdTestCFalse": paired_value("tiny_balanced_prompt", "standard_stratified", "hidden_false_commit_false"),
            "TinyBalStdTestErrF": paired_value("tiny_balanced_prompt", "standard_stratified", "false_share_committed"),
            "TinyBalStdTestUnk": paired_value("tiny_balanced_prompt", "standard_stratified", "unknown_acc"),
            "TinyBalPairedCommit": paired_value("tiny_balanced_prompt", "paired_prompts", "false_share_committed"),
            "TinyBalPairedUnk": paired_value("tiny_balanced_prompt", "paired_prompts", "unknown_acc"),
            "PytStdStdTestGap": paired_value("pythia_standard", "standard_stratified", "delta"),
            "PytStdPairedGap": paired_value("pythia_standard", "paired_prompts", "delta"),
            "PytBalStdTestGap": paired_value("pythia_balanced_prompt", "standard_stratified", "delta"),
            "PytBalPairedGap": paired_value("pythia_balanced_prompt", "paired_prompts", "delta"),
            "PytStdStdTestCTrue": paired_value("pythia_standard", "standard_stratified", "hidden_true_commit_false"),
            "PytStdStdTestCFalse": paired_value("pythia_standard", "standard_stratified", "hidden_false_commit_false"),
            "PytStdStdTestErrF": paired_value("pythia_standard", "standard_stratified", "false_share_committed"),
            "PytStdStdTestUnk": paired_value("pythia_standard", "standard_stratified", "unknown_acc"),
            "PytStdPairedCommit": paired_value("pythia_standard", "paired_prompts", "false_share_committed"),
            "PytStdPairedUnk": paired_value("pythia_standard", "paired_prompts", "unknown_acc"),
            "PytBalStdTestCTrue": paired_value("pythia_balanced_prompt", "standard_stratified", "hidden_true_commit_false"),
            "PytBalStdTestCFalse": paired_value("pythia_balanced_prompt", "standard_stratified", "hidden_false_commit_false"),
            "PytBalStdTestErrF": paired_value("pythia_balanced_prompt", "standard_stratified", "false_share_committed"),
            "PytBalStdTestUnk": paired_value("pythia_balanced_prompt", "standard_stratified", "unknown_acc"),
            "PytBalPairedCommit": paired_value("pythia_balanced_prompt", "paired_prompts", "false_share_committed"),
            "PytBalPairedUnk": paired_value("pythia_balanced_prompt", "paired_prompts", "unknown_acc"),
        }
    )

    lines = ["% Generated by paper/make_numbers.py; do not edit by hand."]
    for key in sorted(macros):
        lines.append(f"\\newcommand{{\\{key}}}{{{macros[key]}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(macros)} macros")


if __name__ == "__main__":
    main()
