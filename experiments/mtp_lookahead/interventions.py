from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pilot import (
    Config,
    GraphData,
    TinyLM,
    build_splits,
    collect_probe_features,
    fit_ridge_weights,
)


@torch.no_grad()
def forward_with_prefix_patch(
    model: TinyLM,
    tokens: torch.Tensor,
    donor_tokens: torch.Tensor,
    layer: int,
    prefix_len: int,
) -> torch.Tensor:
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.embed(tokens) + model.pos(positions)[None]
    donor = model.embed(donor_tokens) + model.pos(positions)[None]
    for index, block in enumerate(model.blocks, start=1):
        x = block(x)
        donor = block(donor)
        if index == layer:
            x[:, :prefix_len] = donor[:, :prefix_len]
    return model.ln_f(x)


@torch.no_grad()
def forward_with_token_patch(
    model: TinyLM,
    tokens: torch.Tensor,
    donor_tokens: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.embed(tokens) + model.pos(positions)[None]
    donor = model.embed(donor_tokens) + model.pos(positions)[None]
    for index, block in enumerate(model.blocks, start=1):
        x = block(x)
        donor = block(donor)
        if index == layer:
            mask = tokens != donor_tokens
            x[mask] = donor[mask]
    return model.ln_f(x)


@torch.no_grad()
def forward_with_projection(
    model: TinyLM,
    tokens: torch.Tensor,
    layer: int,
    position: int,
    basis: torch.Tensor,
) -> torch.Tensor:
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.embed(tokens) + model.pos(positions)[None]
    for index, block in enumerate(model.blocks, start=1):
        x = block(x)
        if index == layer:
            state = x[:, position, :]
            x[:, position, :] = state - (state @ basis) @ basis.T
    return model.ln_f(x)


def load_run(path: Path) -> tuple[TinyLM, Config, GraphData, GraphData, GraphData]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**payload["config"])
    model = TinyLM(cfg)
    incompatible = model.load_state_dict(payload["state_dict"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("mtp_rank_head.")
    ]
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint mismatch; missing={missing}, unexpected={unexpected}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    _, eval_data, probe_fit, probe_test = build_splits(cfg)
    return model, cfg, eval_data.to(device), probe_fit.to(device), probe_test.to(device)


@torch.no_grad()
def task_logits(
    model: TinyLM,
    hidden: torch.Tensor,
    position: int,
    task: str,
) -> torch.Tensor:
    state = hidden[:, position, :]
    if task == "path_star":
        return model.head(state)
    return model.mtp_heads[0](state)


@torch.no_grad()
def prefix_patch_metrics(model: TinyLM, cfg: Config, data: GraphData) -> dict:
    model.eval()
    total = min(cfg.generate_size, len(data))
    output = {}
    target_index = 0 if cfg.task == "path_star" else 1
    for layer in range(1, len(model.blocks) + 1):
        changed_goal = []
        changed_control = []
        correct_goal = []
        correct_control = []
        for start in range(0, total, cfg.eval_batch_size):
            stop = start + cfg.eval_batch_size
            tokens = data.tokens[start:stop]
            goal_tokens = data.alternate_tokens[start:stop]
            control_tokens = data.control_tokens[start:stop]
            goal_targets = data.alternate_future_nodes[start:stop, target_index]

            base = forward_with_prefix_patch(
                model, tokens, tokens, layer, data.answer_start + 1
            )
            goal = forward_with_prefix_patch(
                model,
                tokens,
                goal_tokens,
                layer,
                data.answer_start + 1,
            )
            control = forward_with_prefix_patch(
                model,
                tokens,
                control_tokens,
                layer,
                data.answer_start + 1,
            )
            base_pred = task_logits(
                model, base, data.answer_start, cfg.task
            ).argmax(-1)
            goal_pred = task_logits(
                model, goal, data.answer_start, cfg.task
            ).argmax(-1)
            control_pred = task_logits(
                model, control, data.answer_start, cfg.task
            ).argmax(-1)

            changed_goal.append((goal_pred != base_pred).float())
            changed_control.append((control_pred != base_pred).float())
            correct_goal.append((goal_pred == goal_targets).float())

        goal_change = torch.cat(changed_goal).mean().item()
        control_change = torch.cat(changed_control).mean().item()
        goal_correct = torch.cat(correct_goal).mean().item()
        output[f"layer{layer}"] = {
            "valid_goal_patch_change": goal_change,
            "random_goal_patch_change": control_change,
            "valid_minus_random_patch_change": goal_change - control_change,
            "patched_valid_goal_first_step_acc": goal_correct,
        }
    return output


@torch.no_grad()
def token_patch_metrics(model: TinyLM, cfg: Config, data: GraphData) -> dict:
    model.eval()
    total = min(cfg.generate_size, len(data))
    output = {}
    target_index = 0 if cfg.task == "path_star" else 1
    for layer in range(1, len(model.blocks) + 1):
        changed_goal = []
        changed_control = []
        correct_goal = []
        for start in range(0, total, cfg.eval_batch_size):
            stop = start + cfg.eval_batch_size
            tokens = data.tokens[start:stop]
            goal_tokens = data.alternate_tokens[start:stop]
            control_tokens = data.control_tokens[start:stop]
            goal_targets = data.alternate_future_nodes[start:stop, target_index]

            base = forward_with_token_patch(model, tokens, tokens, layer)
            goal = forward_with_token_patch(
                model, tokens, goal_tokens, layer
            )
            control = forward_with_token_patch(
                model, tokens, control_tokens, layer
            )
            base_pred = task_logits(
                model, base, data.answer_start, cfg.task
            ).argmax(-1)
            goal_pred = task_logits(
                model, goal, data.answer_start, cfg.task
            ).argmax(-1)
            control_pred = task_logits(
                model, control, data.answer_start, cfg.task
            ).argmax(-1)
            changed_goal.append((goal_pred != base_pred).float())
            changed_control.append((control_pred != base_pred).float())
            correct_goal.append((goal_pred == goal_targets).float())

        goal_change = torch.cat(changed_goal).mean().item()
        control_change = torch.cat(changed_control).mean().item()
        goal_correct = torch.cat(correct_goal).mean().item()
        output[f"layer{layer}"] = {
            "valid_goal_patch_change": goal_change,
            "random_goal_patch_change": control_change,
            "valid_minus_random_patch_change": goal_change - control_change,
            "patched_valid_goal_accuracy": goal_correct,
        }
    return output


def orthogonal_basis(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    u, _, _ = torch.linalg.svd(matrix, full_matrices=False)
    return u[:, :rank]


@torch.no_grad()
def projection_metrics(
    model: TinyLM,
    cfg: Config,
    probe_fit: GraphData,
    probe_test: GraphData,
) -> dict:
    model.eval()
    output = {}
    total = min(len(probe_test), cfg.generate_size)
    layer = len(model.blocks)
    target_index = 0 if cfg.task == "path_star" else 1
    ranks = (4, 8, 16)

    features = collect_probe_features(
        model, probe_fit, (layer,), cfg.eval_batch_size
    )[layer]
    weights, _, _ = fit_ridge_weights(
        features,
        probe_fit.future_nodes[:, target_index],
        cfg.probe_alpha,
        num_classes=probe_fit.num_classes,
    )
    probe_matrix = weights[:-1]

    for rank in ranks:
        if rank > probe_matrix.shape[1]:
            continue
        probe_basis = orthogonal_basis(probe_matrix, rank)
        generator = torch.Generator(device=probe_matrix.device).manual_seed(
            1000 + rank
        )
        random_matrix = torch.randn(
            probe_matrix.shape[0],
            rank,
            device=probe_matrix.device,
            generator=generator,
        )
        random_basis = orthogonal_basis(random_matrix, rank)

        original_acc = []
        probe_acc = []
        random_acc = []
        for start in range(0, total, cfg.eval_batch_size):
            stop = start + cfg.eval_batch_size
            tokens = probe_test.tokens[start:stop]
            target = probe_test.future_nodes[start:stop, target_index]
            hidden = model.final_hidden(tokens)
            probe_hidden = forward_with_projection(
                model,
                tokens,
                layer,
                probe_test.answer_start,
                probe_basis,
            )
            random_hidden = forward_with_projection(
                model,
                tokens,
                layer,
                probe_test.answer_start,
                random_basis,
            )

            if cfg.task == "path_star":
                original_logits = model.head(hidden[:, probe_test.answer_start, :])
                probe_logits = model.head(
                    probe_hidden[:, probe_test.answer_start, :]
                )
                random_logits = model.head(
                    random_hidden[:, probe_test.answer_start, :]
                )
            else:
                original_logits = model.mtp_heads[0](
                    hidden[:, probe_test.answer_start, :]
                )
                probe_logits = model.mtp_heads[0](
                    probe_hidden[:, probe_test.answer_start, :]
                )
                random_logits = model.mtp_heads[0](
                    random_hidden[:, probe_test.answer_start, :]
                )

            original_acc.append(original_logits.argmax(-1).eq(target).float())
            probe_acc.append(probe_logits.argmax(-1).eq(target).float())
            random_acc.append(random_logits.argmax(-1).eq(target).float())

        original = torch.cat(original_acc).mean().item()
        ablated = torch.cat(probe_acc).mean().item()
        random = torch.cat(random_acc).mean().item()
        output[f"rank{rank}"] = {
            "original_accuracy": original,
            "probe_subspace_accuracy": ablated,
            "random_subspace_accuracy": random,
            "probe_minus_random_drop": (random - ablated),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model, cfg, eval_data, probe_fit, probe_test = load_run(args.checkpoint)
    output = {
        "checkpoint": str(args.checkpoint),
        "task": cfg.task,
        "projection": projection_metrics(model, cfg, probe_fit, probe_test),
    }
    output["prefix_patch"] = prefix_patch_metrics(model, cfg, eval_data)
    output["token_patch"] = token_patch_metrics(model, cfg, eval_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
