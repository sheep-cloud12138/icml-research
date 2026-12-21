"""Tiny matrix-completion pilot for compositional generalization.

The model sees a subset of (row, column) -> value cells and is tested on held-out cells.
This is deliberately small: a 2-layer decoder-only transformer, 16x16 tables, and 800
steps per run.  The preregistered predictions are in PREREGISTRATION.md.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    n: int = 16
    k: int = 16
    steps: int = 800
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: int = 50
    width: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ln1(x)
        t = y.shape[1]
        mask = torch.ones(t, t, dtype=torch.bool, device=y.device).triu(1)
        y, _ = self.attn(y, y, y, need_weights=False, attn_mask=mask)
        x = x + y
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, cfg: Config):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, cfg.width)
        self.pos = nn.Embedding(seq_len, cfg.width)
        self.blocks = nn.ModuleList(
            [Block(cfg.width, cfg.heads, cfg.dropout) for _ in range(cfg.layers)]
        )
        self.ln = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        h = self.tok(x) + self.pos(torch.arange(t, device=x.device))[None]
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h[:, -1]))


def make_table(kind: str, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "random":
        return rng.integers(0, k, size=(n, n), dtype=np.int64)
    if kind == "additive":
        a = rng.integers(0, k, size=n, dtype=np.int64)
        b = rng.integers(0, k, size=n, dtype=np.int64)
        return (a[:, None] + b[None, :]) % k
    if kind == "structured_additive":
        i = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        return (i + j) % k
    raise ValueError(kind)


def make_split(
    n: int, p: float, coverage: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    total = n * n
    m = max(1, min(total - 1, int(round(p * total))))
    if coverage == "random":
        idx = rng.choice(total, size=m, replace=False)
    elif coverage == "balanced":
        # A random permutation gives every row and every column at least one cell.
        ordered = rng.permutation(n)
        chosen = {int(r * n + ordered[r]) for r in range(n)}
        remaining = np.array([i for i in range(total) if i not in chosen])
        extra = rng.choice(remaining, size=max(0, m - n), replace=False)
        idx = np.array(sorted(chosen | set(int(i) for i in extra)))
    else:
        raise ValueError(coverage)
    train = idx.astype(np.int64)
    mask = np.ones(total, dtype=bool)
    mask[train] = False
    test = np.flatnonzero(mask).astype(np.int64)
    return train, test


def tensorize(
    cells: np.ndarray, table: np.ndarray, n: int, k: int, cfg: Config
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = cells // n
    cols = cells % n
    bos, sep = 0, 1
    row_base = 2
    col_base = row_base + n
    value_base = col_base + n
    x = np.stack(
        [
            np.full_like(rows, bos),
            rows + row_base,
            cols + col_base,
            np.full_like(rows, sep),
        ],
        axis=1,
    )
    y = table[rows, cols] + value_base
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=-1)
        return float((pred == y).float().mean().item())


def train_one(
    table: np.ndarray,
    train_cells: np.ndarray,
    test_cells: np.ndarray,
    cfg: Config,
    seed: int,
) -> tuple[float, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 2 + 2 * cfg.n + cfg.k
    model = TinyLM(vocab_size, 4, cfg).to(device)
    x_train, y_train = tensorize(train_cells, table, cfg.n, cfg.k, cfg)
    x_test, y_test = tensorize(test_cells, table, cfg.n, cfg.k, cfg)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    for step in range(cfg.steps):
        if step < cfg.warmup:
            lr = cfg.lr * (step + 1) / cfg.warmup
        else:
            progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
            lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.randint(0, x_train.shape[0], (cfg.batch_size,), device=device)
        logits = model(x_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return accuracy(model, x_train, y_train), accuracy(model, x_test, y_test)


def run_grid(out_path: Path) -> None:
    cfg = Config()
    ps = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80]
    tables = ["random", "additive", "structured_additive"]
    seeds = [0, 1, 2]
    jobs: list[tuple[str, float, str, int, int]] = []
    for table_kind in tables:
        for p in ps:
            for seed in seeds:
                jobs.append((table_kind, p, "random", cfg.width, seed))
    # Coverage intervention at matched p.
    for table_kind in tables:
        for p in [0.25, 0.35, 0.50, 0.65]:
            for seed in seeds:
                jobs.append((table_kind, p, "balanced", cfg.width, seed))
    # Width ablation at the low-data and high-data ends.
    for table_kind in ["random", "additive"]:
        for p in [0.25, 0.80]:
            for seed in [0, 1]:
                jobs.append((table_kind, p, "random", 128, seed))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.time()
    for n_job, (table_kind, p, coverage, width, seed) in enumerate(jobs, 1):
        rng = np.random.default_rng(10_000 + seed + int(p * 1000))
        table = make_table(table_kind, cfg.n, cfg.k, rng)
        split_rng = np.random.default_rng(20_000 + seed + int(p * 1000))
        train_cells, test_cells = make_split(cfg.n, p, coverage, split_rng)
        local_cfg = Config(width=width)
        t0 = time.time()
        train_acc, test_acc = train_one(
            table, train_cells, test_cells, local_cfg, seed
        )
        elapsed = time.time() - t0
        row = {
            "table": table_kind,
            "p": p,
            "coverage": coverage,
            "width": width,
            "seed": seed,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "n_train": len(train_cells),
            "n_test": len(test_cells),
            "seconds": elapsed,
        }
        rows.append(row)
        print(
            f"[{n_job:03d}/{len(jobs)}] {table_kind:18s} p={p:.2f} "
            f"cov={coverage:8s} w={width:3d} seed={seed} "
            f"train={train_acc:.3f} test={test_acc:.3f} ({elapsed:.1f}s)",
            flush=True,
        )

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path} in {time.time() - start:.1f}s")


def run_smoke() -> None:
    cfg = Config(steps=60)
    rng = np.random.default_rng(0)
    table = make_table("additive", cfg.n, cfg.k, rng)
    train_cells, test_cells = make_split(cfg.n, 0.5, "random", rng)
    print(train_one(table, train_cells, test_cells, cfg, seed=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("results.csv")
    )
    args = parser.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_grid(args.out)


if __name__ == "__main__":
    main()
