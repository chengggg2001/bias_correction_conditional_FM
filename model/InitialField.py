"""Parameter-free initial means for the WRF and pure-noise baselines."""
from __future__ import annotations

import torch
from torch import nn, Tensor


class InitialField(nn.Module):
    """A deterministic initial mean; contains no trainable encoder parameters.

    WRF inputs must use the target grid. Channel zero can contain log-rain
    directly, or standardized RAINNC for compatibility with older checkpoints.
    """

    def __init__(self, initial: str, rain_mean: float = 0.0,
                 rain_std: float = 1.0, rain_transform: str = "standard") -> None:
        super().__init__()
        if initial not in ("wrf", "noise"):
            raise ValueError("InitialField supports only wrf and noise")
        if rain_transform not in ("standard", "log"):
            raise ValueError("rain_transform must be standard or log")
        self.rain_transform = rain_transform
        self.initial = initial
        self.register_buffer("rain_mean", torch.tensor(float(rain_mean)))
        self.register_buffer("rain_std", torch.tensor(float(rain_std)))

    def forward(self, wrf: Tensor) -> Tensor:
        if self.initial == "noise":
            return wrf.new_zeros((wrf.shape[0], 1, *wrf.shape[-2:]))
        if self.rain_transform == "log":
            return wrf[:, :1].float()
        rain = wrf[:, :1].float() * self.rain_std + self.rain_mean
        return torch.log(rain.clamp_min(0.0) + 0.1)
