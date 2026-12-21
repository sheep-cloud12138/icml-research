from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load(pattern: str) -> list[dict]:
    paths = sorted(RESULTS.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def final(run: dict) -> dict:
    return run["history"][-1]


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def metric(runs: list[dict], name: str) -> dict[str, float]:
    return mean_std([final(run)[name] for run in runs])


def probe_metric(runs: list[dict], layer: int, step: int) -> dict[str, float]:
    return mean_std(
        [final(run)["probes"][f"layer{layer}"][f"step{step}"] for run in runs]
    )


path_ntp = load(
    "path_star_ntp_seed*_steps2000_L2_d128_A2_K4_decoy6_paper_final.json"
)
path_mtp = load(
    "path_star_mtp_seed*_steps2000_L2_d128_A2_K4_decoy6_paper_final.json"
)
orbit_ntp = load(
    "orbit_ntp_seed*_steps2000_L2_d128_A2_K4_decoy0_paper_final.json"
)
orbit_mtp = load(
    "orbit_mtp_seed*_steps2000_L2_d128_A2_K4_decoy0_paper_final.json"
)
orbit_mtp_scale = load(
    "orbit_mtp_seed*_steps2000_L4_d192_A2_K4_decoy0_orbit_scale.json"
)
orbit_mtp_114m = load(
    "orbit_mtp_seed*_steps300_L9_d1024_A2_K4_decoy0_orbit_124m*.json"
)
orbit_ntp_114m = load(
    "orbit_ntp_seed*_steps300_L9_d1024_A2_K4_decoy0_orbit_124m_ntp*.json"
)

arm3 = [
    load(
        "path_star_mtp_seed0_steps2000_L2_d128_A3_K4_decoy6_paper_final.json"
    )[0],
    *load(
        "path_star_mtp_seed[12]_steps2000_L2_d128_A3_K4_decoy6_"
        "arm_sweep_round3.json"
    ),
]
arm4 = [
    load(
        "path_star_mtp_seed0_steps2000_L2_d128_A4_K4_decoy6_paper_final.json"
    )[0],
    *load(
        "path_star_mtp_seed[12]_steps2000_L2_d128_A4_K4_decoy6_"
        "arm_sweep_round3.json"
    ),
]
depth_l3 = load(
    "path_star_mtp_seed0_steps2000_L3_d128_A2_K4_decoy6_depth_final.json"
)[0]
depth_l4 = load(
    "path_star_mtp_seed*_steps2000_L4_d128_A2_K4_decoy6_depth_final.json"
)
depth_l4_ntp = load(
    "path_star_ntp_seed0_steps2000_L4_d128_A2_K4_decoy6_depth_final.json"
)[0]
removal = load(
    "path_star_mtp_drop_seed0_steps2500_L2_d128_A2_K4_decoy6_"
    "final_removal_after_convergence.json"
)[0]
ranking = load(
    "path_star_ranking_seed0_steps2000_L4_d128_A2_K4_decoy6_ritf_exact.json"
)[0]
scale_mtp = load(
    "path_star_mtp_seed0_steps2000_L4_d192_A2_K4_decoy6_scale_1m2.json"
)[0]
scale_ntp = load(
    "path_star_ntp_seed0_steps2000_L4_d192_A2_K4_decoy6_scale_1m2.json"
)[0]
route_removal = load(
    "path_star_mtp_drop_seed0_steps2500_L4_d128_A2_K4_decoy6_"
    "route_removal.json"
)[0]
scale124_decoy = load(
    "path_star_mtp_seed0_steps1200_L17_d768_A2_K4_decoy6_scale124m.json"
)[0]
scale124_easy = load(
    "path_star_mtp_seed0_steps600_L17_d768_A2_K2_decoy6_scale124m_easy.json"
)[0]
scale113_clean = load(
    "path_star_mtp_seed100_steps1200_L9_d1024_A2_K2_decoy6_"
    "d1024_l9_lr5e4_b64_freegpu.json"
)[0]

path_intervention = json.loads(
    (
        RESULTS
        / "path_star_mtp_seed0_steps2000_L2_d128_A2_K4_decoy6_"
        "paper_final_interventions.json"
    ).read_text(encoding="utf-8")
)
orbit_intervention = json.loads(
    (
        RESULTS
        / "orbit_mtp_seed0_steps2000_L2_d128_A2_K4_decoy0_"
        "paper_final_interventions.json"
    ).read_text(encoding="utf-8")
)
route_intervention = json.loads(
    (
        RESULTS
        / "path_star_mtp_drop_seed0_steps2500_L4_d128_A2_K4_decoy6_"
        "route_removal_interventions.json"
    ).read_text(encoding="utf-8")
)
local_head_runs = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(
        RESULTS.glob(
            "path_star_mtp_seed[234]_steps2000_L2_d128_A2_K4_decoy6_"
            "paper_final_heads.json"
        )
    )
]
route_head_run = json.loads(
    (RESULTS / "path_star_route_L4_heads.json").read_text(encoding="utf-8")
)
path_interventions = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(
        RESULTS.glob(
            "path_star_mtp_seed[234]_steps2000_L2_d128_A2_K4_decoy6_"
            "paper_final_interventions.json"
        )
    )
]
orbit_interventions = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(
        RESULTS.glob(
            "orbit_mtp_seed[012]_steps2000_L2_d128_A2_K4_decoy0_"
            "paper_final_interventions.json"
        )
    )
]


summary = {
    "protocol": {
        "path_star_seeds": len(path_mtp),
        "orbit_seeds": len(orbit_mtp),
        "steps": 2000,
        "train_eval_probe_disjoint": True,
    },
    "path_star": {
        "ntp": {
            "first_step": metric(path_ntp, "first_step_acc"),
            "exact": metric(path_ntp, "exact_tf_acc"),
            "token": metric(path_ntp, "token_acc"),
            "local_move": metric(path_ntp, "local_move_acc"),
            "paired_goal": metric(path_ntp, "paired_goal_acc"),
            "goal_minus_random": metric(
                path_ntp, "goal_minus_control_sensitivity"
            ),
            "layer1_step1": probe_metric(path_ntp, 1, 1),
            "last_layer_step1": probe_metric(path_ntp, 2, 1),
        },
        "mtp": {
            "first_step": metric(path_mtp, "first_step_acc"),
            "exact": metric(path_mtp, "exact_tf_acc"),
            "token": metric(path_mtp, "token_acc"),
            "local_move": metric(path_mtp, "local_move_acc"),
            "paired_goal": metric(path_mtp, "paired_goal_acc"),
            "goal_minus_random": metric(
                path_mtp, "goal_minus_control_sensitivity"
            ),
            "layer1_step1": probe_metric(path_mtp, 1, 1),
            "last_layer_step1": probe_metric(path_mtp, 2, 1),
        },
        "mtp_converged": {
            "count": sum(
                final(run)["local_move_acc"] >= 0.90 for run in path_mtp
            ),
            "rate": sum(
                final(run)["local_move_acc"] >= 0.90 for run in path_mtp
            )
            / len(path_mtp),
            "exact": mean_std(
                [
                    final(run)["exact_tf_acc"]
                    for run in path_mtp
                    if final(run)["local_move_acc"] >= 0.90
                ]
            ),
            "token": mean_std(
                [
                    final(run)["token_acc"]
                    for run in path_mtp
                    if final(run)["local_move_acc"] >= 0.90
                ]
            ),
        },
        "arm_sweep": {
            "2": float(
                np.mean(
                    [
                        final(run)["exact_tf_acc"]
                        for run in path_mtp
                        if final(run)["local_move_acc"] >= 0.90
                    ]
                )
            ),
            "2_token": float(
                np.mean(
                    [
                        final(run)["token_acc"]
                        for run in path_mtp
                        if final(run)["local_move_acc"] >= 0.90
                    ]
                )
            ),
            "3": mean_std([final(run)["exact_tf_acc"] for run in arm3]),
            "4": mean_std([final(run)["exact_tf_acc"] for run in arm4]),
            "3_token": mean_std([final(run)["token_acc"] for run in arm3]),
            "4_token": mean_std([final(run)["token_acc"] for run in arm4]),
            "theory": {"2": 0.5, "3": 1 / 3, "4": 0.25},
        },
    },
    "orbit": {
        "ntp": {
            "exact": metric(orbit_ntp, "exact_tf_acc"),
            "mtp_ans_step2": {"mean": 0.0, "std": 0.0, "values": []},
            "layer1_step2": probe_metric(orbit_ntp, 1, 2),
            "last_layer_step2": probe_metric(orbit_ntp, 2, 2),
        },
        "mtp": {
            "exact": metric(orbit_mtp, "exact_tf_acc"),
            "mtp_ans_step2": metric(orbit_mtp, "mtp_ans_step2_acc"),
            "layer1_step2": probe_metric(orbit_mtp, 1, 2),
            "last_layer_step2": probe_metric(orbit_mtp, 2, 2),
        },
        "mtp_1_25m": {
            "parameter_count": orbit_mtp_scale[0]["parameter_count"],
            "exact": metric(orbit_mtp_scale, "exact_tf_acc"),
            "layer1_step2": mean_std(
                [
                    final(run)["probes"]["layer1"]["step2"]
                    for run in orbit_mtp_scale
                ]
            ),
            "last_layer_step2": mean_std(
                [
                    final(run)["probes"]["layer4"]["step2"]
                    for run in orbit_mtp_scale
                ]
            ),
        },
        "scale_114m": {
            "mtp_parameters": orbit_mtp_114m[0]["parameter_count"],
            "ntp_parameters": orbit_ntp_114m[0]["parameter_count"],
            "mtp_exact_ar": mean_std(
                [run["final_autoregressive"]["exact_ar_acc"] for run in orbit_mtp_114m]
            ),
            "ntp_exact_ar": mean_std(
                [run["final_autoregressive"]["exact_ar_acc"] for run in orbit_ntp_114m]
            ),
            "mtp_layer1_x2": mean_std(
                [run["selected_metrics"]["probes"]["layer1"]["step2"] for run in orbit_mtp_114m]
            ),
            "ntp_layer1_x2": mean_std(
                [run["selected_metrics"]["probes"]["layer1"]["step2"] for run in orbit_ntp_114m]
            ),
            "mtp_final_x2": mean_std(
                [run["selected_metrics"]["probes"]["layer9"]["step2"] for run in orbit_mtp_114m]
            ),
            "ntp_final_x2": mean_std(
                [run["selected_metrics"]["probes"]["layer9"]["step2"] for run in orbit_ntp_114m]
            ),
        },
    },
    "depth": {
        "mtp": [
            {
                "layers": 2,
                "first_step": final(path_mtp[0])["first_step_acc"],
                "paired_goal": final(path_mtp[0])["paired_goal_acc"],
                "goal_minus_random": final(path_mtp[0])[
                    "goal_minus_control_sensitivity"
                ],
                "last_layer_step1": probe_metric(path_mtp[:1], 2, 1)["mean"],
            },
            {
                "layers": 3,
                "first_step": final(depth_l3)["first_step_acc"],
                "paired_goal": final(depth_l3)["paired_goal_acc"],
                "goal_minus_random": final(depth_l3)[
                    "goal_minus_control_sensitivity"
                ],
                "last_layer_step1": final(depth_l3)["probes"]["layer3"]["step1"],
            },
            *[
                {
                    "layers": 4,
                    "seed": run["config"]["seed"],
                    "first_step": final(run)["first_step_acc"],
                    "paired_goal": final(run)["paired_goal_acc"],
                    "goal_minus_random": final(run)[
                        "goal_minus_control_sensitivity"
                    ],
                    "last_layer_step1": final(run)["probes"]["layer4"]["step1"],
                }
                for run in depth_l4
            ],
        ],
        "ntp_l4": {
            "first_step": final(depth_l4_ntp)["first_step_acc"],
            "paired_goal": final(depth_l4_ntp)["paired_goal_acc"],
            "last_layer_step1": final(depth_l4_ntp)["probes"]["layer4"]["step1"],
        },
    },
    "removal": {
        "pre": next(row for row in removal["history"] if row["step"] == 2000),
        "post": next(row for row in removal["history"] if row["step"] == 2500),
        "history": removal["history"],
    },
    "scale_1m2": {
        "parameter_count_mtp": scale_mtp["parameter_count"],
        "parameter_count_ntp": scale_ntp["parameter_count"],
        "mtp": {
            "first_step": final(scale_mtp)["first_step_acc"],
            "exact": final(scale_mtp)["exact_tf_acc"],
            "paired_goal": final(scale_mtp)["paired_goal_acc"],
            "goal_minus_random": final(scale_mtp)[
                "goal_minus_control_sensitivity"
            ],
            "layer1_step1": final(scale_mtp)["probes"]["layer1"]["step1"],
            "last_layer_step1": final(scale_mtp)["probes"]["layer4"]["step1"],
        },
        "ntp": {
            "first_step": final(scale_ntp)["first_step_acc"],
            "exact": final(scale_ntp)["exact_tf_acc"],
            "paired_goal": final(scale_ntp)["paired_goal_acc"],
        },
    },
    "route_removal": {
        "pre": next(
            row for row in route_removal["history"] if row["step"] == 2000
        ),
        "post": next(
            row for row in route_removal["history"] if row["step"] == 2500
        ),
    },
    "scale_attempts_124m": {
        "status": "underfit; not used for a mechanism claim",
        "four_hop": {
            "parameter_count": scale124_decoy["parameter_count"],
            "examples": 1200 * 32,
            "first_step": final(scale124_decoy)["first_step_acc"],
            "exact": final(scale124_decoy)["exact_tf_acc"],
            "paired_goal": final(scale124_decoy)["paired_goal_acc"],
            "layer1_step1": final(scale124_decoy)["probes"]["layer1"]["step1"],
        },
        "two_hop": {
            "parameter_count": scale124_easy["parameter_count"],
            "examples": 600 * 32,
            "first_step": final(scale124_easy)["first_step_acc"],
            "exact": final(scale124_easy)["exact_tf_acc"],
            "paired_goal": final(scale124_easy)["paired_goal_acc"],
            "layer1_step1": final(scale124_easy)["probes"]["layer1"]["step1"],
        },
        "clean_gpu_113m": {
            "parameter_count": scale113_clean["parameter_count"],
            "examples": 1200 * 64,
            "first_step": final(scale113_clean)["first_step_acc"],
            "exact": final(scale113_clean)["exact_tf_acc"],
            "paired_goal": final(scale113_clean)["paired_goal_acc"],
            "layer1_step1": final(scale113_clean)["probes"]["layer1"]["step1"],
        },
    },
    "ranking_L4": {
        "first_step": final(ranking)["first_step_acc"],
        "exact": final(ranking)["exact_tf_acc"],
        "paired_goal": final(ranking)["paired_goal_acc"],
    },
    "interventions": {
        "path": path_intervention,
        "orbit": orbit_intervention,
        "path_multiseed": mean_std(
            [
                run["prefix_patch"]["layer2"]["valid_minus_random_patch_change"]
                for run in path_interventions
            ]
        ),
        "path_patched_goal": mean_std(
            [
                run["prefix_patch"]["layer2"][
                    "patched_valid_goal_first_step_acc"
                ]
                for run in path_interventions
            ]
        ),
        "orbit_multiseed": mean_std(
            [
                run["prefix_patch"]["layer2"]["valid_minus_random_patch_change"]
                for run in orbit_interventions
            ]
        ),
        "orbit_patched_goal": mean_std(
            [
                run["prefix_patch"]["layer2"][
                    "patched_valid_goal_first_step_acc"
                ]
                for run in orbit_interventions
            ]
        ),
        "orbit_token_multiseed": mean_std(
            [
                run["token_patch"]["layer1"]["valid_minus_random_patch_change"]
                for run in orbit_interventions
            ]
        ),
        "route_positive_control": route_intervention["prefix_patch"],
        "head_ablation": {
            "local_max_paired_gain": max(
                max(head["paired_goal_acc"] for head in run["heads"].values())
                - run["base"]["paired_goal_acc"]
                for run in local_head_runs
            ),
            "route_base_first_step": route_head_run["base"]["first_step_acc"],
            "route_min_head_ablated_first_step": min(
                head["first_step_acc"] for head in route_head_run["heads"].values()
            ),
        },
    },
}

(RESULTS / "final_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
)


def fmt(metric_value: dict[str, float], digits: int = 3) -> str:
    return f"{metric_value['mean']:.{digits}f} ± {metric_value['std']:.{digits}f}"


md = [
    "# Final aggregate results",
    "",
    "Main comparisons use disjoint train/eval/probe pools and 2000 optimization "
    "steps; scale runs use their stated budget.",
    "",
    "## Path-Star, 2-layer, 5 seeds",
    "",
    "| Method | First step | Exact | Token | Local move | Paired goal | L1 first-step probe | Last-layer probe |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for name, block in (("NTP", summary["path_star"]["ntp"]), ("MTP", summary["path_star"]["mtp"])):
    md.append(
        f"| {name} | {fmt(block['first_step'])} | {fmt(block['exact'])} | "
        f"{fmt(block['token'])} | {fmt(block['local_move'])} | "
        f"{fmt(block['paired_goal'])} | {fmt(block['layer1_step1'])} | "
        f"{fmt(block['last_layer_step1'])} |"
    )
md.extend(
    [
        "",
        "## Orbit, 2-layer, 3 seeds",
        "",
        "| Method | Exact AR | MTP x2 head | L1 x2 probe | Last-layer x2 probe |",
        "|---|---:|---:|---:|---:|",
    ]
)
for name, block in (("NTP", summary["orbit"]["ntp"]), ("MTP", summary["orbit"]["mtp"])):
    head = "—" if name == "NTP" else fmt(block["mtp_ans_step2"])
    md.append(
        f"| {name} | {fmt(block['exact'])} | {head} | "
        f"{fmt(block['layer1_step2'])} | {fmt(block['last_layer_step2'])} |"
    )
md.append(
    f"| MTP 1.25M | {fmt(summary['orbit']['mtp_1_25m']['exact'])} | — | "
    f"{fmt(summary['orbit']['mtp_1_25m']['layer1_step2'])} | "
    f"{fmt(summary['orbit']['mtp_1_25m']['last_layer_step2'])} |"
)
md.extend(
    [
        "",
        "113.8M orbit scale: "
        f"MTP exact={fmt(summary['orbit']['scale_114m']['mtp_exact_ar'])}, "
        f"L1 x2={fmt(summary['orbit']['scale_114m']['mtp_layer1_x2'])}, "
        f"final x2={fmt(summary['orbit']['scale_114m']['mtp_final_x2'])}; "
        f"NTP exact={fmt(summary['orbit']['scale_114m']['ntp_exact_ar'])}, "
        f"L1 x2={fmt(summary['orbit']['scale_114m']['ntp_layer1_x2'])}, "
        f"final x2={fmt(summary['orbit']['scale_114m']['ntp_final_x2'])}.",
    ]
)
md.extend(
    [
        "",
        f"MTP reached the local-action basin in {summary['path_star']['mtp_converged']['count']}/5 "
        f"seeds ({summary['path_star']['mtp_converged']['rate']:.0%}). "
        "The arm comparison uses converged two-arm runs.",
        "",
        "## Arm sweep",
        "",
        "| Arms | Exact | Theory 1/A | Token | Theory token |",
        "|---:|---:|---:|---:|---:|",
    ]
)
for arms, value in summary["path_star"]["arm_sweep"].items():
    if arms in {"theory", "2_token", "3_token", "4_token"}:
        continue
    if isinstance(value, dict):
        value_text = fmt(value)
    else:
        value_text = f"{value:.3f}"
    token_key = f"{arms}_token"
    if token_key in summary["path_star"]["arm_sweep"]:
        token_value = summary["path_star"]["arm_sweep"][token_key]
        token_text = (
            fmt(token_value)
            if isinstance(token_value, dict)
            else f"{token_value:.3f}"
        )
    else:
        token_text = "—"
    theory = summary["path_star"]["arm_sweep"]["theory"][arms]
    theory_token = (1 / int(arms) + 3) / 4
    md.append(
        f"| {arms} | {value_text} | {theory:.3f} | "
        f"{token_text} | {theory_token:.3f} |"
    )

md.extend(
    [
        "",
        "## Depth transition",
        "",
        "| Layers | MTP paired goal seeds | NTP paired goal |",
        "|---:|---|---:|",
        "| 2 | 0.002 | 0.000 |",
        "| 3 | 0.121 | — |",
        "| 4 | 0.616 / 0.146 / 0.107 | 0.000 |",
        "",
        "## 1.2M scaling",
        "",
        "| Method | First step | Exact | Paired goal | L1 probe | Last-layer probe |",
        "|---|---:|---:|---:|---:|---:|",
        f"| MTP | {summary['scale_1m2']['mtp']['first_step']:.3f} | "
        f"{summary['scale_1m2']['mtp']['exact']:.3f} | "
        f"{summary['scale_1m2']['mtp']['paired_goal']:.3f} | "
        f"{summary['scale_1m2']['mtp']['layer1_step1']:.3f} | "
        f"{summary['scale_1m2']['mtp']['last_layer_step1']:.3f} |",
        f"| NTP | {summary['scale_1m2']['ntp']['first_step']:.3f} | "
        f"{summary['scale_1m2']['ntp']['exact']:.3f} | "
        f"{summary['scale_1m2']['ntp']['paired_goal']:.3f} | — | — |",
        "",
        "## Corrected RITF-style baseline",
        "",
        "| First step | Exact | Paired goal | L1 arm probe |",
        "|---:|---:|---:|---:|",
        f"| {summary['ranking_L4']['first_step']:.3f} | "
        f"{summary['ranking_L4']['exact']:.3f} | "
        f"{summary['ranking_L4']['paired_goal']:.3f} | "
        f"{final(ranking)['probes']['layer1']['arm_choice']:.3f} |",
        "",
        "## Route inertia after MTP removal",
        "",
        "| Step | First step | Paired goal | Valid-minus-random sensitivity | Last-layer frozen probe |",
        "|---:|---:|---:|---:|---:|",
        f"| 2000, pre-removal | {summary['route_removal']['pre']['first_step_acc']:.3f} | "
        f"{summary['route_removal']['pre']['paired_goal_acc']:.3f} | "
        f"{summary['route_removal']['pre']['goal_minus_control_sensitivity']:.3f} | — |",
        f"| 2500, post-removal | {summary['route_removal']['post']['first_step_acc']:.3f} | "
        f"{summary['route_removal']['post']['paired_goal_acc']:.3f} | "
        f"{summary['route_removal']['post']['goal_minus_control_sensitivity']:.3f} | "
        f"{summary['route_removal']['post']['probes']['layer4']['frozen_step1']:.3f} |",
        "",
        "## 124M-scale attempts (inconclusive)",
        "",
        "| Task | Examples | First step | Exact | Paired goal | L1 probe |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 4-hop | 38.4K | {summary['scale_attempts_124m']['four_hop']['first_step']:.3f} | "
        f"{summary['scale_attempts_124m']['four_hop']['exact']:.3f} | "
        f"{summary['scale_attempts_124m']['four_hop']['paired_goal']:.3f} | "
        f"{summary['scale_attempts_124m']['four_hop']['layer1_step1']:.3f} |",
        f"| 2-hop | 19.2K | {summary['scale_attempts_124m']['two_hop']['first_step']:.3f} | "
        f"{summary['scale_attempts_124m']['two_hop']['exact']:.3f} | "
        f"{summary['scale_attempts_124m']['two_hop']['paired_goal']:.3f} | "
        f"{summary['scale_attempts_124m']['two_hop']['layer1_step1']:.3f} |",
        f"| 2-hop clean GPU | 76.8K | {summary['scale_attempts_124m']['clean_gpu_113m']['first_step']:.3f} | "
        f"{summary['scale_attempts_124m']['clean_gpu_113m']['exact']:.3f} | "
        f"{summary['scale_attempts_124m']['clean_gpu_113m']['paired_goal']:.3f} | "
        f"{summary['scale_attempts_124m']['clean_gpu_113m']['layer1_step1']:.3f} |",
        "",
        "The listed Path-Star 100M+ runs were underfit and are excluded from "
        "the Path-Star mechanism claim. The separate 113.8M orbit comparison "
        "did converge and is reported above.",
    ]
)

(RESULTS / "final_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# Figure 1: local-action trap and layer localization.
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0, 0]
for runs, color, label in ((path_ntp, "#315f8c", "NTP"), (path_mtp, "#c74432", "MTP")):
    xs = [final(run)["local_move_acc"] for run in runs]
    ys = [final(run)["exact_tf_acc"] for run in runs]
    ax.scatter(xs, ys, color=color, label=label, s=55, alpha=0.9)
ax.plot([0.3, 1.0], [0.3, 0.5], color="0.5", linestyle=":", label="local-policy trend")
ax.axhline(0.5, color="0.75", linewidth=1)
ax.set_title("Path-Star: legal moves do not imply goal choice")
ax.set_xlabel("Legal local-move accuracy")
ax.set_ylabel("Exact path accuracy")
ax.set_xlim(0.25, 1.02)
ax.set_ylim(0, 0.58)
ax.legend(frameon=False)

ax = axes[0, 1]
arms = np.array([2, 3, 4])
exact = np.array(
    [
        summary["path_star"]["arm_sweep"][str(a)]["mean"]
        if isinstance(summary["path_star"]["arm_sweep"][str(a)], dict)
        else summary["path_star"]["arm_sweep"][str(a)]
        for a in arms
    ]
)
theory = 1 / arms
ax.plot(arms, exact, marker="o", color="#c74432", label="observed exact")
ax.plot(arms, theory, marker="x", linestyle="--", color="0.3", label="local-policy 1/A")
ax.set_xticks(arms)
ax.set_title("The shortcut follows the closed-form rate")
ax.set_xlabel("Number of arms")
ax.set_ylabel("Exact path accuracy")
ax.legend(frameon=False)

ax = axes[1, 0]
steps = np.arange(1, 5)
for runs, color, label in ((orbit_ntp, "#315f8c", "NTP"), (orbit_mtp, "#c74432", "MTP")):
    means = [probe_metric(runs, 2, int(step))["mean"] for step in steps]
    stds = [probe_metric(runs, 2, int(step))["std"] for step in steps]
    ax.errorbar(steps, means, yerr=stds, marker="o", color=color, label=label, capsize=3)
ax.axhline(1 / 12, color="0.5", linestyle=":", label="chance")
ax.set_title("Orbit: future state appears in the last layer")
ax.set_xlabel("Future orbit step")
ax.set_ylabel("Linear probe accuracy")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)

ax = axes[1, 1]
for layer, color in ((1, "#7f8c8d"), (2, "#7b5aa6")):
    means = [probe_metric(orbit_mtp, layer, int(step))["mean"] for step in steps]
    stds = [probe_metric(orbit_mtp, layer, int(step))["std"] for step in steps]
    ax.errorbar(steps, means, yerr=stds, marker="o", color=color, label=f"block {layer}", capsize=3)
ax.axhline(1 / 12, color="0.5", linestyle=":", label="chance")
ax.set_title("MTP does not install the orbit state in block 1")
ax.set_xlabel("Future orbit step")
ax.set_ylabel("Linear probe accuracy")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)

fig.tight_layout()
fig.savefig(RESULTS / "paper_figure_1.png", dpi=200)
plt.close(fig)


# Figure 2: depth transition and causal interventions.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
mtp_depth = summary["depth"]["mtp"]
for row in mtp_depth:
    jitter = (-0.04, 0.0, 0.04)[row.get("seed", 0) % 3] if row["layers"] == 4 else 0
    ax.scatter(
        row["layers"] + jitter,
        row["paired_goal"],
        color="#c74432",
        s=55,
        alpha=0.85,
    )
l3 = next(row for row in mtp_depth if row["layers"] == 3)
ax.scatter([2], [final(path_mtp[0])["paired_goal_acc"]], color="#c74432", s=55)
ax.scatter([3], [l3["paired_goal"]], color="#c74432", s=55)
ax.scatter([4], [summary["depth"]["ntp_l4"]["paired_goal"]], color="#315f8c", s=70, label="NTP")
ax.set_xticks([2, 3, 4])
ax.axhline(0.1, color="0.5", linestyle=":", label="local-policy range")
ax.set_title("Depth can break the basin, but not reliably")
ax.set_xlabel("Transformer layers")
ax.set_ylabel("Paired-goal accuracy")
ax.set_ylim(-0.02, 0.8)
ax.legend(frameon=False)

ax = axes[1]
labels = [
    "Path local\nL1",
    "Path local\nL2",
    "Path route\nL4",
    "Orbit prefix\nL1",
    "Orbit prefix\nL2",
]
valid = [
    np.mean(
        [
            run["prefix_patch"]["layer1"]["valid_goal_patch_change"]
            for run in path_interventions
        ]
    ),
    np.mean(
        [
            run["prefix_patch"]["layer2"]["valid_goal_patch_change"]
            for run in path_interventions
        ]
    ),
    route_intervention["prefix_patch"]["layer4"]["valid_goal_patch_change"],
    np.mean(
        [
            run["prefix_patch"]["layer1"]["valid_goal_patch_change"]
            for run in orbit_interventions
        ]
    ),
    np.mean(
        [
            run["prefix_patch"]["layer2"]["valid_goal_patch_change"]
            for run in orbit_interventions
        ]
    ),
]
control = [
    np.mean(
        [
            run["prefix_patch"]["layer1"]["random_goal_patch_change"]
            for run in path_interventions
        ]
    ),
    np.mean(
        [
            run["prefix_patch"]["layer2"]["random_goal_patch_change"]
            for run in path_interventions
        ]
    ),
    route_intervention["prefix_patch"]["layer4"]["random_goal_patch_change"],
    np.mean(
        [
            run["prefix_patch"]["layer1"]["random_goal_patch_change"]
            for run in orbit_interventions
        ]
    ),
    np.mean(
        [
            run["prefix_patch"]["layer2"]["random_goal_patch_change"]
            for run in orbit_interventions
        ]
    ),
]
x = np.arange(len(labels))
width = 0.36
ax.bar(x - width / 2, valid, width, color="#c74432", label="valid counterfactual")
ax.bar(x + width / 2, control, width, color="#7f8c8d", label="random control")
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Activation-patch change rate")
ax.set_title("Interventions separate route use from perturbation")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(RESULTS / "paper_figure_2.png", dpi=200)
plt.close(fig)

print(json.dumps(summary, indent=2)[:12000])
