"""Generate the two main paper figures from the final result JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
OUT = ROOT / "paper" / "figures"

COLORS = {
    "blue": "#3B6FB6",
    "red": "#C44E52",
    "green": "#55A868",
    "orange": "#DD8452",
    "gray": "#7A7A7A",
    "light": "#D9D9D9",
}


def load():
    return json.loads((RESULTS / "final_metrics.json").read_text(encoding="utf-8"))


def behavior_figure(data):
    tiny = data["paired_eval"]["tiny"]
    pythia = data["paired_eval"]["pythia"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), constrained_layout=True)

    ax = axes[0]
    labels = ["tiny\nstandard", "tiny\nbalanced"]
    x = np.arange(2)
    width = 0.34
    standard_vals = [
        tiny["tiny_standard"]["standard_stratified"]["aggregate"]["delta"]["mean"],
        tiny["tiny_balanced_prompt"]["standard_stratified"]["aggregate"]["delta"]["mean"],
    ]
    paired_vals = [
        tiny["tiny_standard"]["paired_prompts"]["aggregate"]["delta"]["mean"],
        tiny["tiny_balanced_prompt"]["paired_prompts"]["aggregate"]["delta"]["mean"],
    ]
    standard_err = [
        tiny["tiny_standard"]["standard_stratified"]["aggregate"]["delta"]["std"],
        tiny["tiny_balanced_prompt"]["standard_stratified"]["aggregate"]["delta"]["std"],
    ]
    paired_err = [
        tiny["tiny_standard"]["paired_prompts"]["aggregate"]["delta"]["std"],
        tiny["tiny_balanced_prompt"]["paired_prompts"]["aggregate"]["delta"]["std"],
    ]
    ax.bar(x - width / 2, 100 * np.asarray(standard_vals), width,
           yerr=100 * np.asarray(standard_err), capsize=3,
           color=COLORS["red"], label="standard stratified", edgecolor="white")
    ax.bar(x + width / 2, 100 * np.asarray(paired_vals), width,
           yerr=100 * np.asarray(paired_err), capsize=3,
           color=COLORS["blue"], label="paired prompts", edgecolor="white")
    ax.set_xticks(x, labels)
    ax.set_ylim(-5, 42)
    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_ylabel("hidden-truth gap (pp)")
    ax.set_title("(a) Gap tracks test composition", fontsize=9)
    ax.legend(frameon=False, fontsize=6, loc="upper right")

    ax = axes[1]
    names = ["tiny\nstandard", "tiny\nbalanced", "Pythia\nstandard", "Pythia\nbalanced"]
    values = [
        tiny["tiny_standard"]["paired_prompts"]["aggregate"]["false_share_committed"]["mean"],
        tiny["tiny_balanced_prompt"]["paired_prompts"]["aggregate"]["false_share_committed"]["mean"],
        pythia["pythia_standard"]["paired_prompts"]["aggregate"]["false_share_committed"]["mean"],
        pythia["pythia_balanced_prompt"]["paired_prompts"]["aggregate"]["false_share_committed"]["mean"],
    ]
    errors = [
        tiny["tiny_standard"]["paired_prompts"]["aggregate"]["false_share_committed"]["std"],
        tiny["tiny_balanced_prompt"]["paired_prompts"]["aggregate"]["false_share_committed"]["std"],
        pythia["pythia_standard"]["paired_prompts"]["aggregate"]["false_share_committed"]["std"],
        pythia["pythia_balanced_prompt"]["paired_prompts"]["aggregate"]["false_share_committed"]["std"],
    ]
    colors = [COLORS["red"], COLORS["blue"], COLORS["orange"], COLORS["green"]]
    ax.bar(np.arange(4), values, yerr=errors, capsize=3,
           color=colors, edgecolor="white")
    ax.set_xticks(np.arange(4), names, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("false share among committed")
    ax.set_title("(b) Residual false commitment", fontsize=9)
    ax.axhline(0.5, color="black", linewidth=0.6, linestyle=":")

    fig.savefig(OUT / "fig_behavior.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_behavior.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def signal_figure(data):
    std = data["standard"]["aggregate"]
    uni = data["uniform"]["aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.25), constrained_layout=True)

    ax = axes[0]
    names = ["exact\nposterior", "linear\nprompt", "nonlinear\nprompt", "model\nprobe", "model\nP(true)"]
    values = [
        std["posterior_true_auc"]["mean"],
        std["prompt_only_linear_auc"]["test_auc"],
        std["prompt_only_auc"]["test_auc"],
        std["truth_probe_auc"]["mean"],
        std["model_prob_true_auc"]["mean"],
    ]
    errors = [
        std["posterior_true_auc"]["std"],
        0.0,
        0.0,
        std["truth_probe_auc"]["std"],
        std["model_prob_true_auc"]["std"],
    ]
    colors = [COLORS["gray"], COLORS["orange"], COLORS["green"], COLORS["blue"], COLORS["red"]]
    ax.bar(np.arange(5), values, yerr=errors, capsize=3, color=colors, edgecolor="white")
    ax.axhline(0.5, color="black", linewidth=0.6, linestyle=":")
    ax.set_xticks(np.arange(5), names, fontsize=7)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("AUC for hidden truth")
    ax.set_title("(a) Standard stratified test")

    ax = axes[1]
    names = ["exact\nposterior", "nonlinear\nprompt", "model\nprobe", "model\nP(true)"]
    values = [
        uni["posterior_true_auc"]["mean"],
        uni["prompt_only_auc"]["mean"],
        uni["truth_probe_auc"]["mean"],
        uni["model_prob_true_auc"]["mean"],
    ]
    errors = [
        uni["posterior_true_auc"]["std"],
        uni["prompt_only_auc"]["std"],
        uni["truth_probe_auc"]["std"],
        uni["model_prob_true_auc"]["std"],
    ]
    colors = [COLORS["gray"], COLORS["green"], COLORS["blue"], COLORS["red"]]
    ax.bar(np.arange(4), values, yerr=errors, capsize=3, color=colors, edgecolor="white")
    ax.axhline(0.5, color="black", linewidth=0.6, linestyle=":")
    ax.set_xticks(np.arange(4), names, fontsize=7)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("AUC for hidden truth")
    ax.set_title("(b) Prompt-balanced test")

    fig.savefig(OUT / "fig_signal.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_signal.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    behavior_figure(data)
    signal_figure(data)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
