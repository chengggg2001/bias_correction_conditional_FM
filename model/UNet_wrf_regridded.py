"""Skip-connected WRF encoders on the 80 x 60 TCCIP grid."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset
import numpy as np


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two same-resolution 3x3 convolutions with GroupNorm and GELU."""

    def __init__(self, input_channels: int, output_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class DownBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, dropout: float) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block = ConvBlock(input_channels, output_channels, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(self.pool(x))


class UpBlock(nn.Module):
    """Learned 2x expansion, concatenation with its encoder skip, then refinement."""

    def __init__(self, input_channels: int, skip_channels: int, output_channels: int, dropout: float) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(input_channels, output_channels, kernel_size=2, stride=2)
        self.block = ConvBlock(output_channels + skip_channels, output_channels, dropout)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(f"Skip spatial shape {skip.shape[-2:]} does not match upsampled shape {x.shape[-2:]}")
        return self.block(torch.cat((x, skip), dim=1))


class UNetWRFRegridded(nn.Module):
    """21x80x60 regridded WRF to one 80x60 raw log-rainfall field."""

    def __init__(self, input_channels: int = 21, base_channels: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        b = base_channels
        self.encoder1 = ConvBlock(input_channels, b, dropout)       # 80 x 60
        self.encoder2 = DownBlock(b, b * 2, dropout)                # 40 x 30
        self.bottleneck = DownBlock(b * 2, b * 4, dropout)          # 20 x 15
        self.decoder2 = UpBlock(b * 4, b * 2, b * 2, dropout)       # 40 x 30
        self.decoder1 = UpBlock(b * 2, b, b, dropout)               # 80 x 60
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(skip1)
        latent = self.bottleneck(skip2)
        x = self.decoder2(latent, skip2)
        x = self.decoder1(x, skip1)
        return self.head(x)


class GroupedUNetWRFRegridded(nn.Module):
    """Small U-Net with separate physical-process spatial feature extractors.

    Input channels 0--20 are raw regridded WRF variables. Channels 21--34 are
    the U, V, and Z finite-value masks appended by
    ``build_wrf_xesmf_with_na_masks.py``. Each physical group passes through
    its own one-level U-Net and produces four spatial feature channels before
    cross-process information is merged.
    """

    # [RAINNC, W_850], U + U masks, V + V masks, Z + Z masks,
    # [T2, TC_925, TC_850, TC_700, TC_500].
    GROUP_CHANNELS = (
        (0, 16),
        (6, 7, 8, 9, 10, 21, 22, 23, 24, 25),
        (11, 12, 13, 14, 15, 26, 27, 28, 29, 30),
        (17, 18, 19, 20, 31, 32, 33, 34),
        (1, 2, 3, 4, 5),
    )

    def __init__(self, input_channels: int = 35, base_channels: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        if input_channels != 35:
            raise ValueError(f"GroupedUNetWRFRegridded requires 35 input channels, received {input_channels}")
        b = base_channels
        self.group_encoders = nn.ModuleList(GroupFeatureUNet(len(channels), dropout) for channels in self.GROUP_CHANNELS)
        self.fusion = nn.Sequential(
            nn.Conv2d(4 * len(self.GROUP_CHANNELS), 8, kernel_size=1),
            nn.GroupNorm(group_count(8), 8),
            nn.GELU(),
        )
        self.encoder1 = ConvBlock(8, b, dropout)                   # 80 x 60
        self.encoder2 = DownBlock(b, b * 2, dropout)               # 40 x 30
        self.bottleneck = DownBlock(b * 2, b * 4, dropout)         # 20 x 15
        self.decoder2 = UpBlock(b * 4, b * 2, b * 2, dropout)      # 40 x 30
        self.decoder1 = UpBlock(b * 2, b, b, dropout)              # 80 x 60
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != 35:
            raise ValueError(f"Expected 35 channels, received {x.shape[1]}")
        groups = [encoder(x[:, channels]) for channels, encoder in zip(self.GROUP_CHANNELS, self.group_encoders)]
        merged = self.fusion(torch.cat(groups, dim=1))
        skip1 = self.encoder1(merged)
        skip2 = self.encoder2(skip1)
        latent = self.bottleneck(skip2)
        x = self.decoder2(latent, skip2)
        x = self.decoder1(x, skip1)
        return self.head(x)


class GroupFeatureUNet(nn.Module):
    """One-level U-Net that maps one physical WRF group to four feature maps."""

    def __init__(self, input_channels: int, dropout: float) -> None:
        super().__init__()
        # First mix only the variables (and masks when present) at each grid cell.
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, 4, kernel_size=1),
            nn.GroupNorm(group_count(4), 4),
            nn.GELU(),
        )
        self.input_block = ConvBlock(4, 4, dropout)                # 80 x 60
        self.down_block = DownBlock(4, 8, dropout)                 # 40 x 30
        self.upsample = nn.ConvTranspose2d(8, 4, kernel_size=2, stride=2)
        self.output_block = ConvBlock(8, 4, dropout)               # 80 x 60 after skip concat

    def forward(self, x: Tensor) -> Tensor:
        skip = self.input_block(self.input_projection(x))
        latent = self.down_block(skip)
        upsampled = self.upsample(latent)
        return self.output_block(torch.cat((upsampled, skip), dim=1))


class RegriddedRainDataset(Dataset[tuple[Tensor, Tensor]]):
    """Normalized xESMF WRF fields paired with valid TCCIP rainfall vectors."""

    def __init__(self, arrays_dir: str, indices: np.ndarray, mean: np.ndarray, std: np.ndarray, *, grouped_na_masks: bool = False, preprocessed: bool = False, rain_transform: str = "standard") -> None:
        from pathlib import Path

        directory = Path(arrays_dir)
        self.indices = np.asarray(indices, dtype=np.int64)
        if rain_transform not in ("standard", "log"):
            raise ValueError("rain_transform must be standard or log")
        self.rain_transform = rain_transform
        if preprocessed and not grouped_na_masks:
            raise ValueError("The preprocessed regridded dataset is available only for grouped_na_masks=True")
        filename = "wrf_35ch_xesmf_bilinear_zero_normalized_float16.npy" if preprocessed else ("wrf_35ch_xesmf_bilinear_na_masks_float16.npy" if grouped_na_masks else "wrf_21ch_xesmf_bilinear_float16.npy")
        self.wrf = np.load(directory / filename, mmap_mode="r")
        self.grouped_na_masks = grouped_na_masks
        self.preprocessed = preprocessed
        self.rain = np.load(directory / "tccip_005_vector.npy", mmap_mode="r")
        self.mean, self.std = mean[:, None, None], std[:, None, None]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor]:
        index = int(self.indices[item])
        # Keep ready-to-train fields in float16 until the training loop moves
        # them to the GPU and promotes them to float32. This avoids a CPU cast
        # for every sample in the DataLoader.
        wrf = np.array(self.wrf[index], dtype=np.float16 if self.preprocessed else np.float32, copy=True)
        if not self.preprocessed:
            raw = wrf[:21]
            valid = np.isfinite(raw) & (raw > -900.0)
            normalized = np.where(valid, (raw - self.mean) / self.std, 0.0).astype(np.float32)
            if self.rain_transform == "log":
                normalized[0] = np.where(valid[0], np.log(np.maximum(raw[0], 0.0) + 0.1), 0.0)
            wrf = np.concatenate((normalized, wrf[21:]), axis=0) if self.grouped_na_masks else normalized
        elif self.rain_transform == "log":
            # Prepared arrays store standardized rain; undo that affine transform.
            raw_rain = wrf[0].astype(np.float32) * self.std[0] + self.mean[0]
            wrf[0] = np.log(np.maximum(raw_rain, 0.0) + 0.1)
        rain = np.array(self.rain[index], dtype=np.float32, copy=True)
        rain[~np.isfinite(rain) | (rain <= -90.0)] = 0.0
        return torch.from_numpy(wrf), torch.from_numpy(rain)
