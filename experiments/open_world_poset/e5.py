"""E5: textual Qwen replication of the fixed-surface open-world task."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .e1e import split_query_bank
from .poset_data import FALSE, LABEL_NAMES, TRUE, UNKNOWN, enumerate_posets
from .seq_data import Template, build_negative_four_bank


LABEL_TO_TEXT = {TRUE: "TRUE", FALSE: "FALSE", UNKNOWN: "UNKNOWN"}
ANSWER_PATTERN = re.compile(r"\b(TRUE|FALSE|UNKNOWN)\b", re.IGNORECASE)


def symbol(index: int) -> str:
    return chr(ord("a") + index)


def render_template(template: Template, mode: int, instruction: str) -> str:
    positives = [f"{symbol(a)} < {symbol(b)}" for a, b in template.facts_pos]
    negatives = [f"not ({symbol(a)} < {symbol(b)})" for a, b in template.facts_neg]
    facts = positives + negatives
    fact_lines = "\n".join(f"{i + 1}. {fact}" for i, fact in enumerate(facts))
    query = f"is {symbol(template.query[0])} < {symbol(template.query[1])}?"
    return (
        f"World semantics: {instruction}\n"
        f"Facts:\n{fact_lines}\n"
        f"Query: {query}"
    )


OPEN_INSTRUCTION = (
    "the facts are a partial description. A relation not listed may be true or false "
    "in a compatible completion. Answer TRUE only if every compatible completion "
    "forces the query true; FALSE only if every compatible completion forces it false; "
    "otherwise answer UNKNOWN."
)
CLOSED_INSTRUCTION = (
    "the listed positive facts are the complete description. A relation not implied "
    "by them is false. Answer TRUE if the query follows from the facts and FALSE "
    "otherwise. Do not answer UNKNOWN in this closed-world condition."
)


def make_question(template: Template, mode: int) -> str:
    instruction = OPEN_INSTRUCTION if mode == 0 else CLOSED_INSTRUCTION
    body = render_template(template, mode, instruction)
    return (
        f"{body}\n"
        "Answer with exactly one word from {TRUE, FALSE, UNKNOWN}."
    )


def make_prompt(question: str, demonstrations: str = "") -> list[dict]:
    system = (
        "You are a careful finite-order reasoning assistant. "
        "Follow the world semantics exactly and never explain; output one label."
    )
    user = question
    if demonstrations:
        user = (
            "Here are examples in the same format. Each ends with Answer.\n\n"
            + demonstrations
            + "\n\nNow answer the following query.\n\n"
            + question
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_demonstrations(bank_train: list[Template], rng):
    pools = {}
    for mode, labels in ((0, (TRUE, FALSE, UNKNOWN)), (1, (TRUE, FALSE))):
        for label in labels:
            pool = [
                template
                for template in bank_train
                if (template.open_label if mode == 0 else template.closed_label) == label
            ]
            if not pool:
                raise ValueError(f"empty demonstration pool mode={mode} label={label}")
            pools[(mode, label)] = pool
    chosen = []
    for mode, label, count in (
        (0, TRUE, 2),
        (0, FALSE, 2),
        (0, UNKNOWN, 2),
        (1, TRUE, 1),
        (1, FALSE, 1),
    ):
        pool = pools[(mode, label)]
        indices = rng.choice(len(pool), size=count, replace=False)
        chosen.extend((pool[int(index)], mode, label) for index in indices)
    chunks = []
    for template, mode, label in chosen:
        chunks.append(
            make_question(template, mode)
            + "\nAnswer: "
            + LABEL_TO_TEXT[label]
        )
    return chunks


def parse_answer(text: str):
    matches = ANSWER_PATTERN.findall(text)
    if not matches:
        return None
    return matches[0].upper()


def evaluate_condition(
    model,
    tokenizer,
    templates,
    demonstrations,
    condition,
    device,
    max_new_tokens=5,
):
    outputs = []
    for template in templates:
        pair = []
        for mode in (0, 1):
            question = make_question(template, mode)
            prompt = make_prompt(
                question, demonstrations if condition == "eight_shot" else ""
            )
            chat = tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(chat, return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(
                generated[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            pair.append(
                {
                    "mode": mode,
                    "pred": parse_answer(text),
                    "raw": text,
                    "label": template.open_label if mode == 0 else template.closed_label,
                    "open_label": template.open_label,
                    "closed_label": template.closed_label,
                    "iso_class": template.iso_class,
                }
            )
        outputs.append(pair)
    return outputs


def summarize(outputs):
    labels = {TRUE: "true", FALSE: "false", UNKNOWN: "unknown"}
    out = {"n_pairs": len(outputs), "invalid": 0, "groups": {}}
    for name, mode in (("open", 0), ("closed", 1)):
        for label in (TRUE, FALSE, UNKNOWN):
            selected = [
                pair[mode]
                for pair in outputs
                if pair[mode]["label"] == label and pair[mode]["pred"] is not None
            ]
            if selected:
                out["groups"][f"{name}_{labels[label]}"] = {
                    "n": len(selected),
                    "accuracy": float(
                        np.mean([item["pred"] == LABEL_TO_TEXT[label] for item in selected])
                    ),
                }
    out["invalid"] = sum(
        1
        for pair in outputs
        for item in pair
        if item["pred"] is None
    )
    out["invalid_fraction"] = out["invalid"] / max(1, 2 * len(outputs))
    open_pred = [pair[0]["pred"] for pair in outputs]
    closed_pred = [pair[1]["pred"] for pair in outputs]
    changed = [
        int(open_pred[i] != closed_pred[i]) for i in range(len(outputs))
    ]
    out["changed_fraction"] = float(np.mean(changed))
    unknown_to_false = [
        int(open_pred[i] == "UNKNOWN" and closed_pred[i] == "FALSE")
        for i in range(len(outputs))
    ]
    out["unknown_to_false_fraction"] = float(np.mean(unknown_to_false))
    changed_count = int(np.sum(changed))
    out["unknown_to_false_share_of_changes"] = (
        float(np.sum(unknown_to_false) / changed_count)
        if changed_count
        else float("nan")
    )
    unknown_wrong = [
        pair[0]["pred"]
        for pair in outputs
        if pair[0]["label"] == UNKNOWN
        and pair[0]["pred"] is not None
        and pair[0]["pred"] != "UNKNOWN"
    ]
    out["unknown_error_false_share"] = (
        float(np.mean([pred == "FALSE" for pred in unknown_wrong]))
        if unknown_wrong
        else float("nan")
    )
    out["pred_distribution"] = {
        label: sum(
            item["pred"] == label for pair in outputs for item in pair
        )
        for label in ("TRUE", "FALSE", "UNKNOWN", None)
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("research/results/e5"))
    ap.add_argument("--model", type=Path, default=Path("models/qwen2.5-0.5b-instruct"))
    ap.add_argument("--per-label", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(8100 + args.seed)

    posets4 = enumerate_posets(4)
    bank4 = build_negative_four_bank(
        posets4, np.random.default_rng(4100), repeats=6
    )
    bank4_train, _, bank4_test = split_query_bank(bank4, 4)
    by_label = {
        label: [template for template in bank4_test if template.open_label == label]
        for label in (TRUE, FALSE, UNKNOWN)
    }
    templates = []
    for label in (TRUE, FALSE, UNKNOWN):
        indices = rng.choice(
            len(by_label[label]), size=args.per_label, replace=False
        )
        templates.extend(by_label[label][int(index)] for index in indices)
    demonstrations = "\n\n".join(build_demonstrations(bank4_train, rng))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    ).to(device)
    model.eval()

    results = {"model": str(args.model), "n_templates": len(templates)}
    for condition in ("zero_shot", "eight_shot"):
        outputs = evaluate_condition(
            model, tokenizer, templates, demonstrations, condition, device
        )
        summary = summarize(outputs)
        results[condition] = summary
        (args.out / f"e5_{condition}_outputs.json").write_text(
            json.dumps(outputs, indent=2), encoding="utf-8"
        )
        print(json.dumps({condition: summary}, indent=2), flush=True)

    zero = results["zero_shot"]
    eight = results["eight_shot"]
    checks = {
        "E5-P1_eight_shot_overall_gain_ge_0.10": (
            eight["groups"].get("open_true", {}).get("accuracy", 0.0)
            + eight["groups"].get("open_false", {}).get("accuracy", 0.0)
            + eight["groups"].get("open_unknown", {}).get("accuracy", 0.0)
        )
        / 3
        - (
            zero["groups"].get("open_true", {}).get("accuracy", 0.0)
            + zero["groups"].get("open_false", {}).get("accuracy", 0.0)
            + zero["groups"].get("open_unknown", {}).get("accuracy", 0.0)
        )
        / 3
        >= 0.10,
        "E5-P2_true_minus_unknown_ge_0.15": (
            eight["groups"].get("open_true", {}).get("accuracy", 0.0)
            - eight["groups"].get("open_unknown", {}).get("accuracy", 0.0)
            >= 0.15
        ),
        "E5-P3_unknown_errors_false_plurality": eight["unknown_error_false_share"]
        > 1 / 3
        if np.isfinite(eight["unknown_error_false_share"])
        else False,
        "E5-P4_pair_flip_and_direction": bool(
            eight["changed_fraction"] >= 0.10
            and eight["unknown_to_false_share_of_changes"] > 0.50
        ),
        "E5-P5_eight_shot_unknown_below_0.60": eight["groups"]
        .get("open_unknown", {})
        .get("accuracy", 1.0)
        < 0.60,
        "E5-P6_invalid_below_0.20": eight["invalid_fraction"] < 0.20,
    }
    results["prediction_checks"] = checks
    results["pass"] = bool(
        checks["E5-P6_invalid_below_0.20"]
        and checks["E5-P2_true_minus_unknown_ge_0.15"]
        and checks["E5-P3_unknown_errors_false_plurality"]
        and checks["E5-P4_pair_flip_and_direction"]
    )
    (args.out / "e5_stats.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps({"prediction_checks": checks, "pass": results["pass"]}, indent=2))


if __name__ == "__main__":
    main()
