from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Special tokens.
PAD = 0
BOS = 1
EDGES = 2
EDGE_END = 3
QUERY = 4
ANSWER = 5
EOS = 6
NODE_OFFSET = 7
NODE_COUNT = 32
RULE = NODE_OFFSET + NODE_COUNT
START = RULE + 1
VOCAB_SIZE = START + 1


@dataclass
class Config:
    task: str = "path_star"
    seed: int = 0
    steps: int = 600
    drop_step: int = -1
    batch_size: int = 256
    warmup_steps: int = 0
    eval_batch_size: int = 1024
    lr: float = 3e-3
    weight_decay: float = 0.01
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.0
    mtp_k: int = 3
    mtp_weight: float = 1.0
    arms: int = 2
    arm_len: int = 4
    decoy_parents: int = 0
    train_size: int = 65536
    probe_fit_size: int = 4096
    probe_test_size: int = 4096
    probe_alpha: float = 1.0
    log_every: int = 50
    eval_size: int = 4096
    generate_size: int = 1024
    horizon: int = 4
    orbit_size: int = 12
    max_seq_len: int = 128


@dataclass
class GraphData:
    tokens: torch.Tensor
    alternate_tokens: torch.Tensor
    control_tokens: torch.Tensor
    answer_start: int
    future_nodes: torch.Tensor
    alternate_future_nodes: torch.Tensor
    chosen_arm: torch.Tensor
    alternate_chosen_arm: torch.Tensor
    candidate_first: torch.Tensor
    num_classes: int

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(
            tokens=self.tokens.to(device),
            alternate_tokens=self.alternate_tokens.to(device),
            control_tokens=self.control_tokens.to(device),
            answer_start=self.answer_start,
            future_nodes=self.future_nodes.to(device),
            alternate_future_nodes=self.alternate_future_nodes.to(device),
            chosen_arm=self.chosen_arm.to(device),
            alternate_chosen_arm=self.alternate_chosen_arm.to(device),
            candidate_first=self.candidate_first.to(device),
            num_classes=self.num_classes,
        )

    def subset(self, start: int, stop: int) -> "GraphData":
        return GraphData(
            tokens=self.tokens[start:stop],
            alternate_tokens=self.alternate_tokens[start:stop],
            control_tokens=self.control_tokens[start:stop],
            answer_start=self.answer_start,
            future_nodes=self.future_nodes[start:stop],
            alternate_future_nodes=self.alternate_future_nodes[start:stop],
            chosen_arm=self.chosen_arm[start:stop],
            alternate_chosen_arm=self.alternate_chosen_arm[start:stop],
            candidate_first=self.candidate_first[start:stop],
            num_classes=self.num_classes,
        )


def make_path_star(
    size: int,
    seed: int,
    arms: int = 2,
    arm_len: int = 4,
    decoy_parents: int = 0,
) -> GraphData:
    """Generate unique in-context Path-Star examples.

    Each arm contains `arm_len` nodes excluding the center. The answer omits
    the center and lists the three interior nodes followed by the endpoint.
    """

    if arm_len < 2:
        raise ValueError("arm_len must be at least 2")
    n_nodes = 1 + arms * arm_len
    if n_nodes > NODE_COUNT:
        raise ValueError("Graph exceeds the fixed node vocabulary")

    rng = np.random.default_rng(seed)
    token_rows: list[list[int]] = []
    alternate_token_rows: list[list[int]] = []
    control_token_rows: list[list[int]] = []
    future_rows: list[list[int]] = []
    alternate_future_rows: list[list[int]] = []
    chosen_rows: list[int] = []
    alternate_chosen_rows: list[int] = []
    candidate_rows: list[list[int]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    max_attempts = size * 20
    for _ in range(max_attempts):
        if len(token_rows) >= size:
            break
        nodes = rng.choice(NODE_COUNT, size=n_nodes, replace=False) + NODE_OFFSET
        center = int(nodes[0])
        arm_nodes = [
            nodes[1 + a * arm_len : 1 + (a + 1) * arm_len].tolist()
            for a in range(arms)
        ]
        edges: list[tuple[int, int]] = []
        for nodes_in_arm in arm_nodes:
            current = center
            for node in nodes_in_arm:
                edges.append((current, node))
                current = node
        endpoint = arm_nodes[int(rng.integers(arms))][-1]
        occupied = set(nodes.tolist())
        available = [
            NODE_OFFSET + i for i in range(NODE_COUNT) if NODE_OFFSET + i not in occupied
        ]
        decoy_nodes = rng.choice(
            available, size=min(decoy_parents, len(available)), replace=False
        ).tolist()
        edges.extend((int(node), endpoint) for node in decoy_nodes)
        control_candidates = [
            NODE_OFFSET + i
            for i in range(NODE_COUNT)
            if NODE_OFFSET + i not in occupied and NODE_OFFSET + i not in decoy_nodes
        ]
        control_endpoint = int(rng.choice(control_candidates))
        key = tuple(sorted(edges))
        if key in seen:
            continue
        seen.add(key)

        order = rng.permutation(len(edges)).tolist()
        shuffled_edges = [edges[i] for i in order]
        chosen = next(
            arm_index
            for arm_index, nodes_in_arm in enumerate(arm_nodes)
            if nodes_in_arm[-1] == endpoint
        )
        path = arm_nodes[chosen]
        if arms == 2:
            alternate = 1 - chosen
        else:
            alternatives = [i for i in range(arms) if i != chosen]
            alternate = int(rng.choice(alternatives))
        alternate_path = arm_nodes[alternate]
        alternate_endpoint = alternate_path[-1]

        row = [BOS, EDGES]
        for src, dst in shuffled_edges:
            row.extend([src, dst, EDGE_END])
        answer_start = len(row) + 3
        row.extend([QUERY, center, endpoint, ANSWER, *path, EOS])
        alternate_row = row.copy()
        alternate_row[-(arm_len + 3)] = alternate_endpoint
        control_row = row.copy()
        control_row[-(arm_len + 3)] = control_endpoint

        token_rows.append(row)
        alternate_token_rows.append(alternate_row)
        control_token_rows.append(control_row)
        future_rows.append(path)
        alternate_future_rows.append(alternate_path)
        chosen_rows.append(chosen)
        alternate_chosen_rows.append(alternate)
        candidate_rows.append([nodes_in_arm[0] for nodes_in_arm in arm_nodes])

    if len(token_rows) != size:
        raise RuntimeError(f"Could only generate {len(token_rows)} unique graphs")

    return GraphData(
        tokens=torch.tensor(token_rows, dtype=torch.long),
        alternate_tokens=torch.tensor(alternate_token_rows, dtype=torch.long),
        control_tokens=torch.tensor(control_token_rows, dtype=torch.long),
        answer_start=answer_start,
        future_nodes=torch.tensor(future_rows, dtype=torch.long),
        alternate_future_nodes=torch.tensor(
            alternate_future_rows, dtype=torch.long
        ),
        chosen_arm=torch.tensor(chosen_rows, dtype=torch.long),
        alternate_chosen_arm=torch.tensor(
            alternate_chosen_rows, dtype=torch.long
        ),
        candidate_first=torch.tensor(candidate_rows, dtype=torch.long),
        num_classes=NODE_COUNT,
    )


def make_orbit(
    size: int,
    seed: int,
    orbit_size: int = 12,
    horizon: int = 8,
) -> GraphData:
    """Generate deterministic permutation-orbit episodes.

    The rule table is a uniformly random permutation. The answer is the first
    `horizon` states of the orbit. Future states are absent from the source
    except for the initial state, so later-token prediction requires composing
    the lookup table rather than copying a visible endpoint.
    """

    if not 2 <= orbit_size <= NODE_COUNT:
        raise ValueError("orbit_size must fit the node vocabulary")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    rng = np.random.default_rng(seed)
    tokens: list[list[int]] = []
    alternate_tokens: list[list[int]] = []
    control_tokens: list[list[int]] = []
    targets: list[list[int]] = []
    alternate_targets: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    while len(tokens) < size:
        perm = rng.permutation(orbit_size)
        start = int(rng.integers(orbit_size))
        key = tuple(int(x) for x in perm)
        if key in seen:
            continue
        seen.add(key)

        def orbit_for(table: np.ndarray) -> list[int]:
            orbit = [start]
            for _ in range(horizon):
                orbit.append(int(table[orbit[-1]]))
            return [x + NODE_OFFSET for x in orbit]

        orbit_tokens = orbit_for(perm)
        first_step = orbit_tokens[1] - NODE_OFFSET
        if first_step == start:
            continue
        candidate_indices = [
            i
            for i in range(orbit_size)
            if i not in {start, first_step}
        ]
        swap_with = int(rng.choice(candidate_indices))
        alt_perm = perm.copy()
        alt_perm[first_step], alt_perm[swap_with] = (
            perm[swap_with],
            perm[first_step],
        )
        alt_tokens = orbit_for(alt_perm)

        unaffected = [
            i
            for i in range(orbit_size)
            if i not in {start, first_step}
        ]
        control_i, control_j = rng.choice(
            unaffected, size=2, replace=False
        ).tolist()
        control_perm = perm.copy()
        control_perm[control_i], control_perm[control_j] = (
            perm[control_j],
            perm[control_i],
        )
        control_orbit_tokens = orbit_for(control_perm)
        if (
            alt_tokens[:2] != orbit_tokens[:2]
            or alt_tokens[2] == orbit_tokens[2]
            or control_orbit_tokens[:3] != orbit_tokens[:3]
        ):
            raise RuntimeError("Orbit counterfactual construction is invalid")

        def row_for(table: np.ndarray, states: list[int]) -> tuple[list[int], int]:
            perm_tokens = (table + NODE_OFFSET).tolist()
            row = [BOS, RULE, *perm_tokens, START, states[0], ANSWER]
            answer_start = len(row) - 1
            row.extend([*states[1:], EOS])
            return row, answer_start

        row, answer_start = row_for(perm, orbit_tokens)
        alt_row, _ = row_for(alt_perm, alt_tokens)
        control_row, _ = row_for(control_perm, control_orbit_tokens)

        tokens.append(row)
        alternate_tokens.append(alt_row)
        control_tokens.append(control_row)
        targets.append(orbit_tokens[1:])
        alternate_targets.append(alt_tokens[1:])

    token_tensor = torch.tensor(tokens, dtype=torch.long)
    target_tensor = torch.tensor(targets, dtype=torch.long)
    return GraphData(
        tokens=token_tensor,
        alternate_tokens=torch.tensor(alternate_tokens, dtype=torch.long),
        control_tokens=torch.tensor(control_tokens, dtype=torch.long),
        answer_start=answer_start,
        future_nodes=target_tensor,
        alternate_future_nodes=torch.tensor(alternate_targets, dtype=torch.long),
        chosen_arm=torch.zeros(size, dtype=torch.long),
        alternate_chosen_arm=torch.zeros(size, dtype=torch.long),
        candidate_first=torch.zeros(size, 1, dtype=torch.long),
        num_classes=orbit_size,
    )


def build_episode_data(cfg: Config, size: int) -> GraphData:
    if cfg.task == "orbit":
        return make_orbit(size, 10_000 + cfg.seed, cfg.orbit_size, cfg.horizon)
    return make_path_star(
        size,
        10_000 + cfg.seed,
        cfg.arms,
        cfg.arm_len,
        cfg.decoy_parents,
    )


def build_splits(
    cfg: Config,
) -> tuple[GraphData, GraphData, GraphData, GraphData]:
    total = (
        cfg.train_size
        + cfg.eval_size
        + cfg.probe_fit_size
        + cfg.probe_test_size
    )
    pool = build_episode_data(cfg, total)
    cursor = 0
    train = pool.subset(cursor, cursor + cfg.train_size)
    cursor += cfg.train_size
    eval_data = pool.subset(cursor, cursor + cfg.eval_size)
    cursor += cfg.eval_size
    probe_fit = pool.subset(cursor, cursor + cfg.probe_fit_size)
    cursor += cfg.probe_fit_size
    probe_test = pool.subset(cursor, cursor + cfg.probe_test_size)
    return train, eval_data, probe_fit, probe_test


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(self.ln_attn(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.mlp(self.ln_mlp(x)))
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Block(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, VOCAB_SIZE)
        self.mtp_rank_head = nn.Linear(cfg.d_model, VOCAB_SIZE)
        self.mtp_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, VOCAB_SIZE) for _ in range(cfg.mtp_k)]
        )

    def hidden_states(self, tokens: torch.Tensor) -> list[torch.Tensor]:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.pos(positions)[None]
        states = [x]
        for block in self.blocks:
            x = block(x)
            states.append(x)
        return states

    def final_hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.ln_f(self.hidden_states(tokens)[-1])


def path_star_losses(
    model: TinyLM,
    batch: GraphData,
    objective: str,
    mtp_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = batch.tokens
    start = batch.answer_start
    states = model.hidden_states(tokens)
    hidden = model.ln_f(states[-1])
    logits = model.head(hidden)
    horizon = batch.future_nodes.shape[1]

    # One next-token loss per answer position. EOS is excluded from scoring.
    positions = torch.arange(start, start + horizon, device=tokens.device)
    ntp_targets = tokens[:, start + 1 : start + horizon + 1]
    ntp_logits = logits[:, positions, :]
    ntp_loss = F.cross_entropy(
        ntp_logits.reshape(-1, VOCAB_SIZE), ntp_targets.reshape(-1)
    )

    aux_loss = tokens.new_zeros((), dtype=torch.float32)
    if objective in {"marginal", "mtp_paired"} and len(model.mtp_heads) > 0:
        aux_terms = []
        for depth, head in enumerate(model.mtp_heads):
            offset = depth + 2
            target_positions = positions[positions + offset < tokens.shape[1]]
            aux_logits = head(hidden[:, target_positions, :])
            aux_targets = tokens[:, target_positions + offset]
            aux_terms.append(
                F.cross_entropy(
                    aux_logits.reshape(-1, VOCAB_SIZE), aux_targets.reshape(-1)
                )
            )
        aux_loss = torch.stack(aux_terms).mean()
    elif objective == "ranking":
        # Ranking-into-the-Future (Plackett-Luce): a single shared head must
        # rank the ordered future suffix from each target-side prefix. Masking
        # previously ranked nodes makes the normalizer exclude earlier targets.
        rank_logits = model.mtp_rank_head(states[-2])
        rank_terms = []
        max_rank = horizon
        for pos in range(start, start + horizon):
            for rank in range(max_rank):
                target_index = pos + 1 + rank
                if target_index >= start + horizon + 1:
                    break
                usable = pos + 1 + rank < tokens.shape[1]
                if not usable:
                    break
                current = rank_logits[:, pos, :].clone()
                for prev_rank in range(rank):
                    prev_target = tokens[:, pos + 1 + prev_rank]
                    current.scatter_(1, prev_target[:, None], -1e9)
                rank_terms.append(
                    F.cross_entropy(current, tokens[:, target_index])
                )
        aux_loss = torch.stack(rank_terms).mean()

    if objective in {"paired", "mtp_paired"}:
        candidates = batch.candidate_first
        candidate_logits = logits[:, start, :].gather(1, candidates)
        alternate_hidden = model.final_hidden(batch.alternate_tokens)
        alternate_logits = model.head(alternate_hidden[:, start, :])
        alternate_candidate_logits = alternate_logits.gather(1, candidates)
        paired_loss = 0.5 * (
            F.cross_entropy(candidate_logits, batch.chosen_arm)
            + F.cross_entropy(
                alternate_candidate_logits, batch.alternate_chosen_arm
            )
        )
        aux_loss = aux_loss + paired_loss

    total = ntp_loss + mtp_weight * aux_loss
    return total, ntp_loss.detach(), aux_loss.detach()


@torch.no_grad()
def collect_probe_features(
    model: TinyLM,
    data: GraphData,
    layers: tuple[int, ...],
    batch_size: int,
) -> dict[int, torch.Tensor]:
    outputs = {layer: [] for layer in layers}
    for start in range(0, len(data), batch_size):
        tokens = data.tokens[start : start + batch_size]
        states = model.hidden_states(tokens)
        for layer in layers:
            outputs[layer].append(states[layer][:, data.answer_start, :])
    return {layer: torch.cat(parts) for layer, parts in outputs.items()}


def ridge_accuracy(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    alpha: float,
    shuffle_train_labels: bool = False,
    num_classes: int = NODE_COUNT,
) -> float:
    if shuffle_train_labels:
        y_train = y_train[torch.randperm(len(y_train), device=y_train.device)]

    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    x_train = torch.cat(
        [x_train, torch.ones(len(x_train), 1, device=x_train.device)], dim=1
    )
    x_test = torch.cat(
        [x_test, torch.ones(len(x_test), 1, device=x_test.device)], dim=1
    )

    y_one_hot = F.one_hot(y_train - NODE_OFFSET, num_classes=num_classes).float()
    gram = x_train.T @ x_train
    reg = alpha * torch.eye(gram.shape[0], device=gram.device)
    weights = torch.linalg.solve(gram + reg, x_train.T @ y_one_hot)
    pred = (x_test @ weights).argmax(dim=1) + NODE_OFFSET
    return float((pred == y_test).float().mean())


def ridge_binary_accuracy(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    alpha: float,
) -> float:
    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    x_train = torch.cat(
        [x_train, torch.ones(len(x_train), 1, device=x_train.device)], dim=1
    )
    x_test = torch.cat(
        [x_test, torch.ones(len(x_test), 1, device=x_test.device)], dim=1
    )
    target = F.one_hot(y_train.long(), num_classes=2).float()
    gram = x_train.T @ x_train
    reg = alpha * torch.eye(gram.shape[0], device=gram.device)
    weights = torch.linalg.solve(gram + reg, x_train.T @ target)
    pred = (x_test @ weights).argmax(dim=1)
    return float((pred == y_test).float().mean())


def ridge_class_accuracy(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    alpha: float,
    num_classes: int,
) -> float:
    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    x_train = torch.cat(
        [x_train, torch.ones(len(x_train), 1, device=x_train.device)], dim=1
    )
    x_test = torch.cat(
        [x_test, torch.ones(len(x_test), 1, device=x_test.device)], dim=1
    )
    target = F.one_hot(y_train.long(), num_classes=num_classes).float()
    gram = x_train.T @ x_train
    reg = alpha * torch.eye(gram.shape[0], device=gram.device)
    weights = torch.linalg.solve(gram + reg, x_train.T @ target)
    pred = (x_test @ weights).argmax(dim=1)
    return float((pred == y_test).float().mean())


@torch.no_grad()
def path_metrics(
    model: TinyLM,
    data: GraphData,
    batch_size: int,
    generate_size: int,
    task: str = "path_star",
) -> dict[str, float]:
    model.eval()
    first_correct = 0
    alternate_first_correct = 0
    paired_first_correct = 0
    goal_sensitive = 0
    control_sensitive = 0
    local_move_correct = 0
    mtp_head_correct = torch.zeros(
        len(model.mtp_heads), dtype=torch.long, device=data.tokens.device
    )
    token_correct = 0
    token_total = 0
    exact_tf = 0
    arm_count = data.candidate_first.shape[1]
    correct_by_arm = torch.zeros(
        arm_count, dtype=torch.long, device=data.tokens.device
    )
    total_by_arm = torch.zeros(
        arm_count, dtype=torch.long, device=data.tokens.device
    )
    counterfactual_column = 1 if task == "orbit" else 0
    total = min(generate_size, len(data))
    for start in range(0, total, batch_size):
        tokens = data.tokens[start : start + batch_size]
        alternate_tokens = data.alternate_tokens[start : start + batch_size]
        control_tokens = data.control_tokens[start : start + batch_size]
        targets = data.future_nodes[start : start + batch_size]
        alternate_targets = data.alternate_future_nodes[start : start + batch_size]
        chosen = data.chosen_arm[start : start + batch_size]
        candidates = data.candidate_first[start : start + batch_size]
        hidden = model.final_hidden(tokens)
        logits = model.head(hidden[:, data.answer_start, :])
        pred = logits.argmax(dim=-1)
        alternate_logits = model.head(
            model.final_hidden(alternate_tokens)[:, data.answer_start, :]
        )
        alternate_pred = alternate_logits.argmax(dim=-1)
        control_logits = model.head(
            model.final_hidden(control_tokens)[:, data.answer_start, :]
        )
        control_pred = control_logits.argmax(dim=-1)
        if len(model.mtp_heads) > 0:
            for depth, head in enumerate(model.mtp_heads):
                column = depth + 1
                if column < targets.shape[1]:
                    depth_pred = head(
                        hidden[:, data.answer_start, :]
                    ).argmax(dim=-1)
                    mtp_head_correct[depth] += int(
                        (depth_pred == targets[:, column]).sum()
                    )
        first_correct += int((pred == targets[:, 0]).sum())
        alternate_first_correct += int(
            (
                alternate_pred
                == alternate_targets[:, counterfactual_column]
            ).sum()
        )
        paired_first_correct += int(
            (
                (pred == targets[:, counterfactual_column])
                & (
                    alternate_pred
                    == alternate_targets[:, counterfactual_column]
                )
            ).sum()
        )
        goal_sensitive += int((pred != alternate_pred).sum())
        control_sensitive += int((pred != control_pred).sum())
        local_move_correct += int(
            (pred[:, None] == candidates).any(dim=1).sum()
        )
        if task == "path_star":
            correct_by_arm.scatter_add_(
                0, chosen, (pred == targets[:, 0]).long()
            )
            total_by_arm.scatter_add_(0, chosen, torch.ones_like(chosen))

        # Teacher-forced token accuracy for every supervised future node.
        start_pos = data.answer_start
        horizon = targets.shape[1]
        all_logits = model.head(hidden[:, start_pos : start_pos + horizon, :])
        all_pred = all_logits.argmax(dim=-1)
        correct = all_pred == targets
        token_correct += int(correct.sum())
        token_total += correct.numel()
        exact_tf += int(correct.all(dim=1).sum())

    result = {
        "first_step_acc": first_correct / total,
        "counterfactual_step": counterfactual_column + 1,
        "alternate_counterfactual_acc": alternate_first_correct / total,
        "paired_goal_acc": paired_first_correct / total,
        "goal_sensitivity": goal_sensitive / total,
        "random_control_sensitivity": control_sensitive / total,
        "goal_minus_control_sensitivity": (
            goal_sensitive - control_sensitive
        )
        / total,
        "token_acc": token_correct / token_total,
        "exact_tf_acc": exact_tf / total,
    }
    if task == "path_star":
        result["local_move_acc"] = local_move_correct / total
        result["goal_correct_given_local"] = (
            first_correct / max(local_move_correct, 1)
        )
        result["first_step_by_arm"] = (
            correct_by_arm / total_by_arm.clamp_min(1)
        ).tolist()
    for depth, correct in enumerate(mtp_head_correct.tolist()):
        result[f"mtp_ans_step{depth + 2}_acc"] = correct / total
    return result


@torch.no_grad()
def autoregressive_metrics(
    model: TinyLM,
    data: GraphData,
    batch_size: int,
    generate_size: int,
) -> dict[str, float]:
    model.eval()
    total = min(generate_size, len(data))
    first_correct = 0
    exact_correct = 0
    for start in range(0, total, batch_size):
        tokens = data.tokens[start : start + batch_size].clone()
        targets = data.future_nodes[start : start + batch_size]
        prefix = tokens[:, : data.answer_start + 1]
        preds = []
        horizon = targets.shape[1]
        for _ in range(horizon):
            logits = model.head(model.final_hidden(prefix)[:, -1, :])
            next_token = logits.argmax(dim=-1)
            preds.append(next_token)
            prefix = torch.cat([prefix, next_token[:, None]], dim=1)
        generated = torch.stack(preds, dim=1)
        first_correct += int((generated[:, 0] == targets[:, 0]).sum())
        exact_correct += int((generated == targets).all(dim=1).sum())
    return {
        "first_step_ar_acc": first_correct / total,
        "exact_ar_acc": exact_correct / total,
    }


def evaluate(
    model: TinyLM,
    cfg: Config,
    eval_data: GraphData,
    probe_fit: GraphData,
    probe_test: GraphData,
    fit_frozen: dict[int, torch.Tensor] | None = None,
) -> dict[str, object]:
    model.eval()
    result: dict[str, object] = {}
    result.update(
        path_metrics(
            model,
            eval_data,
            cfg.eval_batch_size,
            cfg.eval_size,
            task=cfg.task,
        )
    )

    layers = tuple(range(1, len(model.blocks) + 1))
    fit_features = collect_probe_features(
        model, probe_fit, layers, cfg.eval_batch_size
    )
    test_features = collect_probe_features(
        model, probe_test, layers, cfg.eval_batch_size
    )
    probes: dict[str, object] = {}
    horizon = probe_fit.future_nodes.shape[1]
    for layer in layers:
        horizon_results = {}
        for step in range(horizon):
            horizon_results[f"step{step + 1}"] = ridge_accuracy(
                fit_features[layer],
                probe_fit.future_nodes[:, step],
                test_features[layer],
                probe_test.future_nodes[:, step],
                cfg.probe_alpha,
                num_classes=probe_fit.num_classes,
            )
        if cfg.task == "path_star":
            horizon_results["endpoint_control"] = horizon_results[
                f"step{horizon}"
            ]
            arm_count = probe_fit.candidate_first.shape[1]
            horizon_results["arm_choice"] = ridge_class_accuracy(
                fit_features[layer],
                probe_fit.chosen_arm,
                test_features[layer],
                probe_test.chosen_arm,
                cfg.probe_alpha,
                num_classes=arm_count,
            )
        horizon_results["shuffled_label"] = ridge_accuracy(
            fit_features[layer],
            probe_fit.future_nodes[:, min(1, horizon - 1)],
            test_features[layer],
            probe_test.future_nodes[:, min(1, horizon - 1)],
            cfg.probe_alpha,
            shuffle_train_labels=True,
            num_classes=probe_fit.num_classes,
        )
        if fit_frozen is not None:
            horizon_results["frozen_step1"] = frozen_probe_accuracy(
                fit_frozen[layer],
                probe_fit.future_nodes[:, 0],
                test_features[layer],
                probe_test.future_nodes[:, 0],
                cfg.probe_alpha,
                num_classes=probe_fit.num_classes,
            )
            if cfg.task == "path_star":
                horizon_results["frozen_arm_choice"] = ridge_class_accuracy(
                    fit_frozen[layer],
                    probe_fit.chosen_arm,
                    test_features[layer],
                    probe_test.chosen_arm,
                    cfg.probe_alpha,
                    num_classes=probe_fit.candidate_first.shape[1],
                )
            for step in range(1, min(3, horizon)):
                horizon_results[f"frozen_step{step + 1}"] = (
                    frozen_probe_accuracy(
                        fit_frozen[layer],
                        probe_fit.future_nodes[:, step],
                        test_features[layer],
                        probe_test.future_nodes[:, step],
                        cfg.probe_alpha,
                        num_classes=probe_fit.num_classes,
                    )
                )
        probes[f"layer{layer}"] = horizon_results
    result["probes"] = probes
    return result


def fit_ridge_weights(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    alpha: float,
    num_classes: int = NODE_COUNT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, keepdim=True).clamp_min(1e-5)
    standardized = (x_train - mean) / scale
    standardized = torch.cat(
        [standardized, torch.ones(len(standardized), 1, device=x_train.device)],
        dim=1,
    )
    target = F.one_hot(y_train - NODE_OFFSET, num_classes=num_classes).float()
    gram = standardized.T @ standardized
    reg = alpha * torch.eye(gram.shape[0], device=gram.device)
    weights = torch.linalg.solve(gram + reg, standardized.T @ target)
    return weights, mean, scale


def frozen_probe_accuracy(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    alpha: float,
    num_classes: int = NODE_COUNT,
) -> float:
    weights, mean, scale = fit_ridge_weights(
        x_train, y_train, alpha, num_classes=num_classes
    )
    standardized = (x_test - mean) / scale
    standardized = torch.cat(
        [standardized, torch.ones(len(standardized), 1, device=x_test.device)],
        dim=1,
    )
    pred = (standardized @ weights).argmax(dim=1) + NODE_OFFSET
    return float((pred == y_test).float().mean())


def model_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_prediction_file(path: Path, prediction_id: str) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if prediction_id not in payload:
        raise ValueError(f"{prediction_id!r} is not frozen in {path}")
    required = {"hypothesis", "quantitative_prediction", "failure_meaning"}
    if not required.issubset(payload[prediction_id]):
        raise ValueError("Prediction record is missing a required field")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        choices=(
            "ntp",
            "paired",
            "mtp",
            "mtp_paired",
            "ranking",
            "mtp_drop",
            "ranking_drop",
        ),
        default="mtp",
    )
    parser.add_argument("--prediction-id", default="H1")
    parser.add_argument("--task", choices=("path_star", "orbit"), default="path_star")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--drop-step", type=int, default=300)
    parser.add_argument("--tag", default="")
    parser.add_argument("--decoy-parents", type=int, default=0)
    parser.add_argument("--arms", type=int, default=2)
    parser.add_argument("--arm-len", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-size", type=int, default=4096)
    parser.add_argument("--probe-size", type=int, default=4096)
    parser.add_argument("--orbit-size", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument(
        "--select-best-by",
        choices=("none", "exact"),
        default="none",
    )
    parser.add_argument(
        "--prediction-file", type=Path, default=Path("predictions.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    prediction_path = root / args.prediction_file
    validate_prediction_file(prediction_path, args.prediction_id)

    cfg = Config(
        task=args.task,
        seed=args.seed,
        steps=args.steps,
        decoy_parents=args.decoy_parents,
        arms=args.arms,
        arm_len=args.arm_len,
        n_layers=args.n_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        lr=args.lr,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        log_every=args.log_every,
        eval_size=args.eval_size,
        probe_fit_size=args.probe_size,
        probe_test_size=args.probe_size,
        orbit_size=args.orbit_size,
        horizon=args.horizon if args.task == "orbit" else 4,
    )
    if args.arm in {"ntp", "paired"}:
        cfg.mtp_k = 0
    elif args.arm in {"mtp_drop", "ranking_drop"}:
        cfg.drop_step = args.drop_step

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_start = time.perf_counter()
    train, eval_data, probe_fit, probe_test = build_splits(cfg)
    train = train.to(device)
    eval_data = eval_data.to(device)
    probe_fit = probe_fit.to(device)
    probe_test = probe_test.to(device)
    data_seconds = time.perf_counter() - data_start

    model = TinyLM(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    print(
        f"device={device} arm={args.arm} params={model_parameter_count(model):,} "
        f"data_seconds={data_seconds:.2f}"
    )

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = (
        f"{cfg.task}_{args.arm}_seed{cfg.seed}_steps{cfg.steps}"
        f"_L{cfg.n_layers}_d{cfg.d_model}_A{cfg.arms}"
        f"_K{cfg.arm_len}_decoy{cfg.decoy_parents}"
    )
    if args.tag:
        run_name += f"_{args.tag}"
    result_path = output_dir / f"{run_name}.json"
    checkpoint_path = output_dir / f"{run_name}.pt"
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite observed result: {result_path}")
    if checkpoint_path.exists() and not args.no_checkpoint:
        raise FileExistsError(
            f"Refusing to overwrite observed checkpoint: {checkpoint_path}"
        )

    history: list[dict[str, object]] = []
    frozen_features: dict[int, torch.Tensor] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_exact = float("-inf")
    best_step = -1
    train_start = time.perf_counter()
    model.train()

    for step in range(cfg.steps + 1):
        eval_now = step == 0 or step == cfg.steps or step % cfg.log_every == 0
        if eval_now:
            metrics = evaluate(
                model,
                cfg,
                eval_data,
                probe_fit,
                probe_test,
                fit_frozen=frozen_features,
            )
            metrics["step"] = step
            metrics["elapsed_seconds"] = time.perf_counter() - train_start
            metrics["mtp_active"] = (
                args.arm in {"mtp", "mtp_paired", "ranking"}
                or (
                    args.arm in {"mtp_drop", "ranking_drop"}
                    and step < cfg.drop_step
                )
            )
            if (
                args.select_best_by == "exact"
                and metrics["exact_tf_acc"] > best_exact
            ):
                best_exact = float(metrics["exact_tf_acc"])
                best_step = step
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            history.append(metrics)
            l1 = metrics["probes"]["layer1"]
            step2_text = (
                f"L1_s2={l1['step2']:.3f}" if "step2" in l1 else "L1_s2=NA"
            )
            last_step = cfg.horizon if cfg.task == "orbit" else cfg.arm_len
            last_text = (
                f"L1_last={l1[f'step{last_step}']:.3f}"
                if f"step{last_step}" in l1
                else "L1_last=NA"
            )
            print(
                f"step={step:4d} first={metrics['first_step_acc']:.3f} "
                f"exact_tf={metrics['exact_tf_acc']:.3f} "
                f"{step2_text} {last_text} "
                f"time={metrics['elapsed_seconds']:.2f}s"
            )

        if step == cfg.drop_step and args.arm in {"mtp_drop", "ranking_drop"}:
            # Preserve the exact probe coordinates at the intervention point.
            model.eval()
            frozen_features = collect_probe_features(
                model,
                probe_fit,
                tuple(range(1, len(model.blocks) + 1)),
                cfg.eval_batch_size,
            )
            model.train()
            print(f"step={step} removed MTP auxiliary loss")

        if step == cfg.steps:
            break

        indices = torch.randint(len(train), (cfg.batch_size,), device=device)
        batch = GraphData(
            tokens=train.tokens[indices],
            alternate_tokens=train.alternate_tokens[indices],
            control_tokens=train.control_tokens[indices],
            answer_start=train.answer_start,
            future_nodes=train.future_nodes[indices],
            alternate_future_nodes=train.alternate_future_nodes[indices],
            chosen_arm=train.chosen_arm[indices],
            alternate_chosen_arm=train.alternate_chosen_arm[indices],
            candidate_first=train.candidate_first[indices],
            num_classes=train.num_classes,
        )
        if args.arm == "ntp":
            objective = "ntp"
        elif args.arm == "mtp":
            objective = "marginal"
        elif args.arm == "paired":
            objective = "paired"
        elif args.arm == "mtp_paired":
            objective = "mtp_paired"
        elif args.arm == "ranking":
            objective = "ranking"
        elif args.arm == "mtp_drop":
            objective = "marginal" if step < cfg.drop_step else "ntp"
        else:
            objective = "ranking" if step < cfg.drop_step else "ntp"
        loss, ntp_loss, aux_loss = path_star_losses(
            model, batch, objective=objective, mtp_weight=cfg.mtp_weight
        )
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            warmup_scale = (step + 1) / cfg.warmup_steps
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * warmup_scale
        elif cfg.warmup_steps > 0:
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    total_seconds = time.perf_counter() - train_start
    selected_metrics = None
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best exact checkpoint from step={best_step}")
        selected_metrics = evaluate(
            model,
            cfg,
            eval_data,
            probe_fit,
            probe_test,
            fit_frozen=None,
        )
        selected_metrics["step"] = best_step
    final_ar = autoregressive_metrics(
        model, eval_data, cfg.eval_batch_size, cfg.generate_size
    )
    record = {
        "arm": args.arm,
        "prediction_id": args.prediction_id,
        "config": asdict(cfg),
        "device": str(device),
        "parameter_count": model_parameter_count(model),
        "data_seconds": data_seconds,
        "train_seconds": total_seconds,
        "final_autoregressive": final_ar,
        "selected_step": best_step if best_state is not None else cfg.steps,
        "selected_metrics": selected_metrics,
        "history": history,
    }
    result_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.no_checkpoint:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": asdict(cfg),
                "answer_start": eval_data.answer_start,
            },
            checkpoint_path,
        )
    append_jsonl(
        output_dir / "runs.jsonl",
        {
            "run": run_name,
            "arm": args.arm,
            "seed": cfg.seed,
            "steps": cfg.steps,
            "parameter_count": model_parameter_count(model),
            "train_seconds": total_seconds,
            "final": history[-1],
            "final_autoregressive": final_ar,
            "result_file": str(result_path),
            "checkpoint_file": None if args.no_checkpoint else str(checkpoint_path),
        },
    )
    print(json.dumps({"result_file": str(result_path), "final": history[-1]}, indent=2))


if __name__ == "__main__":
    main()

