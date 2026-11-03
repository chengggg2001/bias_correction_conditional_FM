#!/usr/bin/env python3
"""Prototype deterministic WRF-to-TCCIP mapping with full cross-attention.

Each physical WRF variable group is encoded into an 8-channel latent field on
the native 280 x 220 WRF grid.  A coordinate-only TCCIP query then attends to
every WRF latent token.  The default target set is a fixed sample of 1,412
valid TCCIP cells, so this script is intended to validate the architecture
before attempting the full TCCIP mask.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


PROCESS_GROUPS: dict[str, tuple[int, ...]] = {
    "surface": (0, 1),
    "thermal": (2, 3, 4, 5),
    "zonal_wind": (6, 7, 8, 9, 10),
    "meridional_wind": (11, 12, 13, 14, 15),
    "vertical_geopotential": (16, 17, 18, 19, 20),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class GroupUNet(nn.Module):
    """Small U-Net preserving the native WRF spatial resolution."""

    def __init__(self, in_channels: int, base_channels: int, latent_channels: int) -> None:
        super().__init__()
        self.encoder = ConvBlock(in_channels, base_channels)
        self.bottleneck = ConvBlock(base_channels, base_channels * 2)
        self.decoder = ConvBlock(base_channels * 2 + base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, latent_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        skip = self.encoder(x)
        low = self.bottleneck(F.max_pool2d(skip, kernel_size=2, stride=2))
        low = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decoder(torch.cat((low, skip), dim=1)))


def fourier_coordinates(lat: Tensor, lon: Tensor, frequencies: int = 4) -> Tensor:
    """Create normalized coordinate and Fourier features for arbitrary points."""
    lat_norm = (lat - 23.75) / 2.5
    lon_norm = (lon - 120.75) / 2.5
    features = [lat_norm, lon_norm]
    for level in range(frequencies):
        scale = (2.0**level) * torch.pi
        features.extend((torch.sin(scale * lat_norm), torch.cos(scale * lat_norm)))
        features.extend((torch.sin(scale * lon_norm), torch.cos(scale * lon_norm)))
    return torch.stack(features, dim=-1)


class FullCrossAttentionRain(nn.Module):
    """Process U-Nets followed by target-coordinate to all-source attention."""

    def __init__(
        self,
        source_lat: np.ndarray,
        source_lon: np.ndarray,
        target_lat: np.ndarray,
        target_lon: np.ndarray,
        group_base_channels: int = 16,
        latent_channels: int = 8,
        embedding_dim: int = 128,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if embedding_dim % heads != 0:
            raise ValueError("embedding_dim must be divisible by heads")
        self.group_encoders = nn.ModuleDict(
            {
                # Each weather field is paired with an NA indicator. Low-level
                # pressure fields are unavailable below terrain; that pattern is signal.
                name: GroupUNet(2 * len(indices), group_base_channels, latent_channels)
                for name, indices in PROCESS_GROUPS.items()
            }
        )
        source_position = fourier_coordinates(
            torch.from_numpy(source_lat.reshape(-1).copy()),
            torch.from_numpy(source_lon.reshape(-1).copy()),
        )
        target_position = fourier_coordinates(
            torch.from_numpy(target_lat.copy()), torch.from_numpy(target_lon.copy())
        )
        self.register_buffer("source_position", source_position)
        self.register_buffer("target_position", target_position)
        self.heads = heads
        self.head_dim = embedding_dim // heads
        source_dim = latent_channels * len(PROCESS_GROUPS) + source_position.shape[-1]
        self.key = nn.Sequential(nn.Linear(source_dim, embedding_dim), nn.GELU(), nn.Linear(embedding_dim, embedding_dim))
        self.value = nn.Sequential(nn.Linear(source_dim, embedding_dim), nn.GELU(), nn.Linear(embedding_dim, embedding_dim))
        self.query = nn.Sequential(
            nn.Linear(target_position.shape[-1], embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.rain_head = nn.Sequential(
            nn.Linear(embedding_dim + target_position.shape[-1], embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, wrf: Tensor, missing: Tensor) -> Tensor:
        group_latents = [
            self.group_encoders[name](torch.cat((wrf[:, indices, :, :], missing[:, indices, :, :]), dim=1))
            for name, indices in PROCESS_GROUPS.items()
        ]
        # (B, 8 * number_of_groups, H, W) -> (B, |S|, 8 * number_of_groups)
        source_latent = torch.cat(group_latents, dim=1).flatten(2).transpose(1, 2)
        source_position = self.source_position.unsqueeze(0).expand(wrf.shape[0], -1, -1)
        source_features = torch.cat((source_latent, source_position), dim=-1)
        key = self.key(source_features)
        value = self.value(source_features)
        query = self.query(self.target_position).unsqueeze(0).expand(wrf.shape[0], -1, -1)

        def split_heads(x: Tensor) -> Tensor:
            return x.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

        attended = F.scaled_dot_product_attention(split_heads(query), split_heads(key), split_heads(value))
        attended = attended.transpose(1, 2).reshape(wrf.shape[0], -1, self.heads * self.head_dim)
        target_position = self.target_position.unsqueeze(0).expand(wrf.shape[0], -1, -1)
        return F.softplus(self.rain_head(torch.cat((attended, target_position), dim=-1)).squeeze(-1))


class PointRainDataset(Dataset):
    def __init__(
        self, arrays_dir: Path, indices: np.ndarray, mean: np.ndarray, std: np.ndarray, target_rows: np.ndarray, target_cols: np.ndarray
    ) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.wrf = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
        self.tccip = np.load(arrays_dir / "tccip_001_1980_2022.npy", mmap_mode="r")
        self.mean = mean[:, None, None]
        self.std = std[:, None, None]
        self.target_rows = target_rows
        self.target_cols = target_cols

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor, Tensor]:
        index = int(self.indices[item])
        wrf = np.array(self.wrf[index], dtype=np.float32, copy=True)
        valid_wrf = np.isfinite(wrf) & (wrf > -900.0)
        # Mean imputation maps missing values to normalized zero; the indicator
        # keeps below-terrain pressure-level missingness available to the model.
        wrf = np.where(valid_wrf, wrf, self.mean)
        wrf = (wrf - self.mean) / self.std
        missing = (~valid_wrf).astype(np.float32)
        rain = np.array(self.tccip[index, 0, self.target_rows, self.target_cols], dtype=np.float32, copy=True)
        rain[~np.isfinite(rain) | (rain <= -90.0)] = 0.0
        return torch.from_numpy(wrf), torch.from_numpy(missing), torch.from_numpy(rain)


def estimate_wrf_normalization(wrf: np.ndarray, indices: np.ndarray, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    selected = np.linspace(0, len(indices) - 1, min(sample_count, len(indices)), dtype=np.int64)
    channel_sum = np.zeros(wrf.shape[1], dtype=np.float64)
    channel_sum_sq = np.zeros(wrf.shape[1], dtype=np.float64)
    channel_count = np.zeros(wrf.shape[1], dtype=np.int64)
    for position in selected:
        values = np.asarray(wrf[int(indices[position])], dtype=np.float32)
        valid = np.isfinite(values) & (values > -900.0)
        clean = np.where(valid, values, 0.0)
        channel_sum += clean.sum(axis=(1, 2), dtype=np.float64)
        channel_sum_sq += np.square(clean, dtype=np.float64).sum(axis=(1, 2), dtype=np.float64)
        channel_count += valid.sum(axis=(1, 2))
    mean = channel_sum / channel_count
    variance = channel_sum_sq / channel_count - np.square(mean)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None) -> float:
    model.eval()
    losses: list[float] = []
    for batch_index, (wrf, missing, rain) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prediction = model(wrf.to(device, non_blocking=True), missing.to(device, non_blocking=True))
            loss = F.mse_loss(prediction, rain.to(device, non_blocking=True))
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def choose_target_points(mask: np.ndarray, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.where(mask[0, 0].astype(bool))
    if count > len(rows):
        raise ValueError(f"target_points={count} exceeds the {len(rows)} valid TCCIP cells")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(rows), size=count, replace=False)
    return rows[selected].astype(np.int64), cols[selected].astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/group_unet_full_cross_attention_1412"))
    parser.add_argument("--target-points", type=int, default=1412)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--group-base-channels", type=int, default=16)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--stats-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    arrays_dir = args.arrays_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    train_indices = np.flatnonzero(dates <= np.datetime64("2018-12-31"))
    val_indices = np.flatnonzero((dates >= np.datetime64("2019-01-01")) & (dates <= np.datetime64("2020-12-31")))
    wrf = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    if wrf.shape[1] != sum(len(group) for group in PROCESS_GROUPS.values()):
        raise RuntimeError("PROCESS_GROUPS does not cover every WRF input channel")

    mean, std = estimate_wrf_normalization(wrf, train_indices, args.stats_samples)
    mask = np.load(arrays_dir / "tccip_001_mask.npy", mmap_mode="r")
    rows, cols = choose_target_points(mask, args.target_points, args.seed)
    target_lat_grid = np.load(arrays_dir / "tccip_001_lat.npy", mmap_mode="r")
    target_lon_grid = np.load(arrays_dir / "tccip_001_lon.npy", mmap_mode="r")
    target_lat, target_lon = target_lat_grid[rows].astype(np.float32), target_lon_grid[cols].astype(np.float32)
    np.savez(args.output_dir / "target_points.npz", rows=rows, cols=cols, lat=target_lat, lon=target_lon)
    np.savez(args.output_dir / "wrf_normalization.npz", mean=mean, std=std)

    train_dataset = PointRainDataset(arrays_dir, train_indices, mean, std, rows, cols)
    val_dataset = PointRainDataset(arrays_dir, val_indices, mean, std, rows, cols)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FullCrossAttentionRain(
        np.load(arrays_dir / "wrf_lat.npy", mmap_mode="r"),
        np.load(arrays_dir / "wrf_lon.npy", mmap_mode="r"),
        target_lat,
        target_lon,
        args.group_base_channels,
        args.latent_channels,
        args.embedding_dim,
        args.heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_val_mse = float("inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_index, (wrf_batch, missing_batch, rain_batch) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                prediction = model(
                    wrf_batch.to(device, non_blocking=True),
                    missing_batch.to(device, non_blocking=True),
                )
                loss = F.mse_loss(prediction, rain_batch.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        train_mse = float(np.mean(train_losses)) if train_losses else float("nan")
        val_mse = evaluate(model, val_loader, device, args.max_val_batches)
        row = {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "model_config": vars(args),
                    "process_groups": PROCESS_GROUPS,
                    "best_val_mse": best_val_mse,
                },
                args.output_dir / "best.pt",
            )

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best validation MSE: {best_val_mse:.6f}")


if __name__ == "__main__":
    main()
