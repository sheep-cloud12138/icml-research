from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load_history(name: str) -> list[dict]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))["history"]


def series(history: list[dict], key: str) -> tuple[list[int], list[float]]:
    if "." in key:
        outer, inner = key.split(".", 1)
        values = []
        for row in history:
            value = row[outer]
            for part in inner.split("."):
                value = value[part]
            values.append(value)
    else:
        values = [row[key] for row in history]
    return [row["step"] for row in history], values


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    for seed in (0, 1, 2):
        if seed == 0:
            mtp_name = "mtp_seed0_steps600_decoy6_counterfactual.json"
            ntp_name = "ntp_seed0_steps600_decoy6_counterfactual.json"
        else:
            mtp_name = f"mtp_seed{seed}_steps600_decoy6_seed{seed}.json"
            ntp_name = f"ntp_seed{seed}_steps600_decoy6_seed{seed}.json"
        steps, mtp = series(load_history(mtp_name), "first_step_acc")
        _, ntp = series(load_history(ntp_name), "first_step_acc")
        ax.plot(steps, mtp, color="#c74432", alpha=0.8, label="MTP" if seed == 0 else None)
        ax.plot(steps, ntp, color="#315f8c", linestyle="--", alpha=0.8, label="NTP" if seed == 0 else None)
    ax.axhline(0.5, color="0.4", linestyle=":", linewidth=1)
    ax.set_title("First-step accuracy (3 seeds)")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 0.65)
    ax.legend(frameon=False)

    ax = axes[1]
    history = load_history("mtp_drop_seed0_steps1000_decoy6_control.json")
    for key, label, color in (
        ("local_move_acc", "legal local move", "#2f7d6d"),
        ("first_step_acc", "goal-correct first step", "#315f8c"),
        ("paired_goal_acc", "paired counterfactual", "#c74432"),
        ("probes.layer2.step1", "block-2 step-1 probe", "#7b5aa6"),
    ):
        x, y = series(history, key)
        ax.plot(x, y, label=label, color=color)
    ax.axvline(500, color="0.2", linestyle="--", linewidth=1)
    ax.text(505, 0.04, "remove MTP", fontsize=8, rotation=90)
    ax.set_title("MTP removal: what survives")
    ax.set_xlabel("Optimizer step")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="center left")

    ax = axes[2]
    for key, label, color in (
        ("goal_sensitivity", "valid alternative endpoint", "#c74432"),
        ("random_control_sensitivity", "random out-of-graph endpoint", "#7f8c8d"),
        ("probes.layer2.step1", "block-2 local-step probe", "#7b5aa6"),
    ):
        x, y = series(history, key)
        ax.plot(x, y, label=label, color=color)
    ax.axvline(500, color="0.2", linestyle="--", linewidth=1)
    ax.set_title("Endpoint perturbation is not planning")
    ax.set_xlabel("Optimizer step")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    output = RESULTS / "summary.png"
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
