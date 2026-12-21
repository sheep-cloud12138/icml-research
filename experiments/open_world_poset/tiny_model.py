"""A compact encoder-style Transformer used for controlled mechanism experiments."""

from __future__ import annotations

import torch
from torch import nn


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        width: int = 128,
        layers: int = 4,
        heads: int = 4,
        ff_width: int = 512,
        dropout: float = 0.0,
        max_len: int = 96,
        n_classes: int = 3,
        position_mode: str = "learned",
    ):
        super().__init__()
        if position_mode not in ("learned", "none"):
            raise ValueError(f"unknown position_mode: {position_mode}")
        self.position_mode = position_mode
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = (
            nn.Embedding(max_len, width) if position_mode == "learned" else None
        )
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=ff_width,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.final_norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, n_classes)

    def forward(
        self, tokens: torch.Tensor, padding_mask: torch.Tensor, return_hidden: bool = False
    ):
        h = self.token_embedding(tokens)
        if self.position_embedding is not None:
            positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
            h = h + self.position_embedding(positions)
        hidden = [h]
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=padding_mask)
            hidden.append(h)
        h = self.final_norm(h)
        lengths = (~padding_mask).sum(dim=1) - 1
        pooled = h[torch.arange(h.shape[0], device=h.device), lengths]
        logits = self.classifier(pooled)
        if return_hidden:
            return logits, hidden, pooled
        return logits
