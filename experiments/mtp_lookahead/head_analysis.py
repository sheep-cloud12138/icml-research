from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from interventions import load_run
from pilot import GraphData, TinyLM


@torch.no_grad()
def forward_with_head_ablation(
    model: TinyLM,
    tokens: torch.Tensor,
    ablation: tuple[int, int] | None = None,
    capture_attention: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.embed(tokens) + model.pos(positions)[None]
    attention_maps = []

    for layer_index, block in enumerate(model.blocks, start=1):
        bsz, seq_len, d_model = x.shape
        qkv = block.qkv(block.ln_attn(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (block.head_dim**0.5)
        causal = torch.ones(seq_len, seq_len, device=tokens.device).triu(1)
        scores = scores.masked_fill(causal.bool()[None, None], float("-inf"))
        weights = scores.softmax(dim=-1)
        if capture_attention:
            attention_maps.append(weights)

        context = weights @ v
        if ablation is not None and ablation[0] == layer_index:
            context[:, ablation[1]] = 0
        context = context.transpose(1, 2).contiguous().view(
            bsz, seq_len, d_model
        )
        x = x + block.drop(block.proj(context))
        x = x + block.drop(block.mlp(block.ln_mlp(x)))

    return model.ln_f(x), attention_maps


@torch.no_grad()
def behavioral_metrics(
    model: TinyLM,
    data: GraphData,
    batch_size: int,
    ablation: tuple[int, int] | None,
) -> dict[str, float]:
    total = min(len(data), 1024)
    correct = 0
    alternate_correct = 0
    paired = 0
    endpoint_mass = 0.0
    source_mass = 0.0
    mass_count = 0
    endpoint_position = data.answer_start - 1

    for start in range(0, total, batch_size):
        stop = start + batch_size
        tokens = data.tokens[start:stop]
        alt_tokens = data.alternate_tokens[start:stop]
        target = data.future_nodes[start:stop, 0]
        alt_target = data.alternate_future_nodes[start:stop, 0]

        hidden, maps = forward_with_head_ablation(
            model,
            tokens,
            ablation=ablation,
            capture_attention=True,
        )
        alt_hidden, _ = forward_with_head_ablation(
            model,
            alt_tokens,
            ablation=ablation,
            capture_attention=False,
        )
        pred = model.head(hidden[:, data.answer_start, :]).argmax(-1)
        alt_pred = model.head(alt_hidden[:, data.answer_start, :]).argmax(-1)
        correct += int((pred == target).sum())
        alternate_correct += int((alt_pred == alt_target).sum())
        paired += int(((pred == target) & (alt_pred == alt_target)).sum())

        if ablation is None:
            for layer_maps in maps:
                row = layer_maps[:, :, data.answer_start, :]
                endpoint_mass += row[:, :, endpoint_position].sum().item()
                source_mass += row[:, :, : endpoint_position].sum().item()
            mass_count += len(tokens) * len(model.blocks) * model.blocks[0].n_heads

    return {
        "first_step_acc": correct / total,
        "alternate_first_step_acc": alternate_correct / total,
        "paired_goal_acc": paired / total,
        "endpoint_attention_mass": endpoint_mass / max(mass_count, 1),
        "source_attention_mass": source_mass / max(mass_count, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model, cfg, data, _, _ = load_run(args.checkpoint)
    model.eval()
    result = {
        "checkpoint": str(args.checkpoint),
        "base": behavioral_metrics(
            model, data, cfg.eval_batch_size, ablation=None
        ),
        "heads": {},
    }
    for layer in range(1, len(model.blocks) + 1):
        for head in range(model.blocks[0].n_heads):
            key = f"layer{layer}_head{head}"
            result["heads"][key] = behavioral_metrics(
                model,
                data,
                cfg.eval_batch_size,
                ablation=(layer, head),
            )
            print(key, json.dumps(result["heads"][key]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
