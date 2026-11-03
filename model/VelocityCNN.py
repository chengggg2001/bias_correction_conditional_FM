"""Spatial CNN velocity field on the 80x60 TCCIP grid."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class VelocityCNN(nn.Module):
    """Velocity from state/time/mask, optionally conditioned on WRF channels."""

    def __init__(self, base_channels: int = 64, depth: int = 4, dropout: float = 0.1, condition_channels: int = 0) -> None:
        super().__init__()
        self.condition_channels = condition_channels
        self.stem = nn.Sequential(nn.Conv2d(2 + condition_channels, base_channels, kernel_size=3, padding=1), nn.GELU())
        self.time_projection = nn.Sequential(nn.Linear(1, base_channels), nn.GELU(), nn.Linear(base_channels, base_channels))
        layers: list[nn.Module] = []
        for _ in range(depth - 1):
            layers.extend((nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1), nn.GroupNorm(8 if base_channels % 8 == 0 else 1, base_channels), nn.GELU(), nn.Dropout2d(dropout)))
        layers.append(nn.Conv2d(base_channels, 1, kernel_size=1))
        self.network = nn.Sequential(*layers)

    def forward(self, x_t: Tensor, time: Tensor, land_mask: Tensor, condition: Tensor | None = None) -> Tensor:
        if land_mask.shape[0] == 1:
            land_mask = land_mask.expand(x_t.shape[0], -1, -1, -1)
        inputs = [x_t, land_mask]
        if self.condition_channels:
            if condition is None or condition.shape != (x_t.shape[0], self.condition_channels, *x_t.shape[-2:]):
                raise ValueError("WRF condition must match batch, configured channels, and state grid")
            inputs.append(condition)
        elif condition is not None:
            raise ValueError("This velocity model is unconditioned")
        features = self.stem(torch.cat(inputs, dim=1))
        features = features + self.time_projection(time)[:, :, None, None]
        return self.network(features)
