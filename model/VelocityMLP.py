"""Velocity-field parameterizations for flow matching on fixed TCCIP vectors."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        half = dimension // 2
        frequencies = torch.exp(-math.log(10_000.0) * torch.arange(half) / max(half - 1, 1))
        self.register_buffer("frequencies", frequencies)
        self.projection = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))

    def forward(self, time: Tensor) -> Tensor:
        angles = time * self.frequencies[None]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.projection(embedding)


class ResidualMLPBlock(nn.Module):
    def __init__(self, dimension: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.layers = nn.Sequential(
            nn.Linear(dimension, dimension * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension * 2, dimension),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(self.norm(x))


class VelocityMLP(nn.Module):
    """Global MLP velocity field on the fixed 1,412-cell TCCIP discretization."""

    def __init__(self, field_size: int, hidden_size: int, depth: int, dropout: float, condition_channels: int = 0) -> None:
        super().__init__()
        self.condition_channels = condition_channels
        self.time_embedding = TimeEmbedding(hidden_size)
        if condition_channels:
            self.condition_projection = nn.Linear(condition_channels * field_size, hidden_size)
        self.input_projection = nn.Linear(field_size, hidden_size)
        self.blocks = nn.ModuleList(ResidualMLPBlock(hidden_size, dropout) for _ in range(depth))
        self.output_norm = nn.LayerNorm(hidden_size)
        self.output_projection = nn.Linear(hidden_size, field_size)

    def forward(self, x_t: Tensor, time: Tensor, condition: Tensor | None = None) -> Tensor:
        hidden = self.input_projection(x_t) + self.time_embedding(time)
        if self.condition_channels:
            if condition is None or condition.shape != (x_t.shape[0], self.condition_channels, x_t.shape[1]):
                raise ValueError("WRF condition must match batch, configured channels, and valid cells")
            hidden = hidden + self.condition_projection(condition.flatten(1))
        elif condition is not None:
            raise ValueError("This velocity model is unconditioned")
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_projection(F.gelu(self.output_norm(hidden)))
