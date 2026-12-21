"""Figures for the E49/E50 stage-decomposition paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

BLUE = "#3b6ea8"
ORANGE = "#d17a22"
GREEN = "#4b8b5a"
GRAY = "#777777"


def load(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def e50_value(e50, condition, interface):
    return float(e50["summary"][condition][interface]["mean"])


def e50_interval(e50, condition, interface):
    row = e50["summary"][condition][interface]
    return float(row["lo"]), float(row["hi"])


def structural_figure():
    e49 = load("e49_full/e49_online_augmentation.json")
    conditions = ["RR_fixed", "RR_online", "CR_online", "RC_online", "CC_fixed"]
    labels = ["RR fixed", "RR online", "CR online", "RC online", "CC fixed"]
    x = np.arange(len(conditions))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    native = [e49["summary"][c]["native"]["mean"] for c in conditions]
    canonical = [e49["summary"][c]["canonical"]["mean"] for c in conditions]
    ax.bar(x - width / 2, native, width, color=ORANGE, label="native interface", linewidth=0)
    ax.bar(x + width / 2, canonical, width, color=BLUE, label="canonical interface", linewidth=0)
    for i, v in enumerate(native):
        ax.text(i - width / 2, v + 0.018, f"{v:.2f}", ha="center", fontsize=5.6)
    for i, v in enumerate(canonical):
        ax.text(i + width / 2, v + 0.018, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.axhline(1 / 3, color=GRAY, linewidth=0.7, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0.25, 1.02)
    ax.set_ylabel("balanced accuracy")
    ax.set_title("(a) clean prompt-orbit factorial", pad=18)
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.0,
              columnspacing=0.8, fontsize=6.4, bbox_to_anchor=(0.5, 1.16))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.25, top=0.82)
    fig.savefig(OUT / "fig_stage.pdf")
    fig.savefig(OUT / "fig_stage.png", dpi=220)
    plt.close(fig)


def interface_figure():
    e50 = load("e50_full/e50_dose_response.json")
    rows = [
        ("fact0.00_symbol0.00", "CC train"),
        ("fact0.00_symbol1.00", "CR train"),
        ("fact1.00_symbol1.00", "RR train"),
    ]
    cols = ["cc", "cr", "rc", "rr"]
    mat = np.array([[e50_value(e50, c, i) for i in cols] for c, _ in rows])
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    im = ax.imshow(mat, cmap="Blues", vmin=0.30, vmax=1.0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["CC", "CR", "RC", "RR"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _, label in rows])
    ax.set_xlabel("test interface (symbols, facts)")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.78 else "black", fontsize=7)
    ax.set_title("(b) four interfaces", pad=4)
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.22, top=0.91)
    fig.savefig(OUT / "fig_interfaces.pdf")
    fig.savefig(OUT / "fig_interfaces.png", dpi=220)
    plt.close(fig)


def dose_figure():
    e50 = load("e50_full/e50_dose_response.json")
    fact_names = [f"fact{p:.2f}_symbol1.00" for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    symbol_names = [f"fact0.00_symbol{p:.2f}" for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    xs = np.arange(5)
    colors = {"cc": BLUE, "cr": GREEN, "rc": ORANGE, "rr": GRAY}
    labels = {"cc": "CC test", "cr": "CR test", "rc": "RC test", "rr": "RR test"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, names, title, xlabel in (
        (axes[0], fact_names, "(a) random fact-order fraction", "p_fact (1 = random)"),
        (axes[1], symbol_names, "(b) random symbol fraction", "p_symbol (1 = random)"),
    ):
        for interface in ("cc", "cr", "rc", "rr"):
            means = np.array([e50_value(e50, n, interface) for n in names])
            los = np.array([e50_interval(e50, n, interface)[0] for n in names])
            his = np.array([e50_interval(e50, n, interface)[1] for n in names])
            ax.plot(xs, means, marker="o", markersize=3.2, linewidth=1.5,
                    color=colors[interface], label=labels[interface])
            ax.fill_between(xs, los, his, color=colors[interface], alpha=0.10, linewidth=0)
        ax.axhline(1 / 3, color=GRAY, linewidth=0.7, linestyle=":")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:.2f}" for v in (0.0, 0.25, 0.5, 0.75, 1.0)])
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=4)
        ax.set_ylim(0.28, 1.02)
    axes[0].set_ylabel("balanced accuracy")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4,
               fontsize=6.3, bbox_to_anchor=(0.5, 0.005), handlelength=1.0,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.28, top=0.90, wspace=0.10)
    fig.savefig(OUT / "fig_dose.pdf")
    fig.savefig(OUT / "fig_dose.png", dpi=220)
    plt.close(fig)


def scope_figure():
    five = load("e33_five_element_allfolds.json")["summary"]
    five_cr = load("e39_recipe_ood_allfolds.json")["summary"]["five_balanced"]
    six = load("e42_six_element_ood.json")["summary"]
    latin = load("latin_orbit_full.json")["summary"]
    pythia_random = load("pythia_orbit.json")["rows"]
    pythia_recipe = load("pythia_recipe.json")["rows"]
    qwen = load("e43_qwen_orbit.json")["summary"]

    def pythia_mean(cond, split):
        rows = [r for r in pythia_random if r["condition"] == cond]
        return float(np.mean([r[split]["balanced"] for r in rows]))

    py_cr = float(np.mean([r["seen"]["balanced"] for r in pythia_recipe]))
    structural = {
        "5-element": [five["random_random"]["five_balanced"],
                      five["canonical_canonical"]["five_balanced"],
                      five_cr],
        "6-element": [six["random_random"]["canonical_balanced"],
                      six["canonical_canonical"]["canonical_balanced"],
                      six["random_canonical"]["canonical_balanced"]],
        "Latin": [latin["random_random"]["balanced"],
                  latin["canonical_canonical"]["balanced"], np.nan],
    }
    pretrained = {
        "Pythia": [pythia_mean("random_random", "seen"),
                   pythia_mean("random_random", "unseen"),
                   pythia_mean("canonical_canonical", "seen"), py_cr],
        "Qwen": [qwen["random_random"]["seen_balanced"],
                 qwen["random_random"]["unseen_balanced"],
                 qwen["canonical_canonical"]["seen_balanced"],
                 qwen["random_canonical"]["canonical_balanced"]],
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    names = list(structural)
    x = np.arange(len(names))
    width = 0.25
    colors = [ORANGE, BLUE, GREEN]
    leg = ["random", "full canonical", "asymmetric"]
    for j in range(3):
        vals = [structural[n][j] for n in names]
        ax.bar(x + (j - 1) * width, vals, width, color=colors[j], linewidth=0, label=leg[j])
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i + (j - 1) * width, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.25, 0.80)
    ax.axhline(1 / 3, color=GRAY, linewidth=0.7, linestyle=":")
    ax.set_ylabel("balanced accuracy")
    ax.set_title("(a) structural shifts", pad=4)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=6.2,
              handlelength=1.0, columnspacing=0.7)

    ax = axes[1]
    names = list(pretrained)
    x = np.arange(len(names))
    width = 0.19
    labels = ["random seen", "random raw-unseen", "full canonical", "asymmetric"]
    for j in range(4):
        vals = [pretrained[n][j] for n in names]
        ax.bar(x + (j - 1.5) * width, vals, width, color=colors[j % 3] if j != 1 else GRAY,
               linewidth=0, label=labels[j])
        for i, v in enumerate(vals):
            ax.text(i + (j - 1.5) * width, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.55, 1.0)
    ax.set_title("(b) pretrained boundary", pad=4)
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.8,
              handlelength=1.0, columnspacing=0.6)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.88, wspace=0.30)
    fig.savefig(OUT / "fig_scope.pdf")
    fig.savefig(OUT / "fig_scope.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    structural_figure()
    interface_figure()
    if (RESULTS / "e50_full" / "e50_dose_response.json").exists():
        dose_figure()
    scope_figure()
    print("wrote", OUT)
