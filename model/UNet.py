#!/usr/bin/env python3
"""No-skip CNN encoder/decoder and shared WRF-to-TCCIP data utilities."""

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
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    """Learned two-stage expansion from the 35 x 27 latent grid to 80 x 60."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        hidden_channels = input_channels // 2
        self.layers = nn.Sequential(
            # (35, 27) -> (39, 29)
            nn.ConvTranspose2d(input_channels, hidden_channels, kernel_size=(5, 3), stride=1),
            nn.GroupNorm(group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            # (39, 29) -> (80, 60)
            nn.ConvTranspose2d(hidden_channels, output_channels, kernel_size=(4, 4), stride=2),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class NoSkipCNN(nn.Module):
    """Encoder/decoder with no lateral skip connections."""

    def __init__(self, input_channels: int = 21, base_channels: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        b = base_channels
        self.encoder1 = ConvBlock(input_channels, b, dropout)
        self.encoder2 = ConvBlock(b, b * 2, dropout)
        self.encoder3 = ConvBlock(b * 2, b * 4, dropout)
        self.bottleneck = ConvBlock(b * 4, b * 8, dropout)
        self.decoder = DecoderBlock(b * 8, b)
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.encoder1(x)
        x = self.encoder2(F.max_pool2d(x, kernel_size=2, stride=2))
        x = self.encoder3(F.max_pool2d(x, kernel_size=2, stride=2))
        x = self.bottleneck(F.max_pool2d(x, kernel_size=2, stride=2))
        x = self.decoder(x)
        return self.head(x)


class RainDataset(Dataset):
    def __init__(
        self,
        arrays_dir: Path,
        indices: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        na_handler: str = "zero",
        rain_transform: str = "standard",
    ) -> None:
        if na_handler != "zero":
            raise ValueError(f"Unsupported na_handler: {na_handler}")
        self.indices = np.asarray(indices, dtype=np.int64)
        prepared_path = arrays_dir / "wrf_21ch_zero_normalized_float16.npy"
        self.preprocessed = prepared_path.exists()
        self.wrf = np.load(prepared_path if self.preprocessed else arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
        self.tccip_vector = np.load(arrays_dir / "tccip_005_vector.npy", mmap_mode="r")
        self.mean = mean[:, None, None]
        self.std = std[:, None, None]
        self.na_handler = na_handler
        if rain_transform not in ("standard", "log"):
            raise ValueError("rain_transform must be standard or log")
        self.rain_transform = rain_transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor]:
        index = int(self.indices[item])
        if self.preprocessed:
            wrf = np.array(self.wrf[index], dtype=np.float16, copy=True)
            if self.rain_transform == "log":
                raw_rain = wrf[0].astype(np.float32) * self.std[0] + self.mean[0]
                wrf[0] = np.log(np.maximum(raw_rain, 0.0) + 0.1)
            rain = np.array(self.tccip_vector[index], dtype=np.float32, copy=True)
            rain[~np.isfinite(rain) | (rain <= -90.0)] = 0.0
            return torch.from_numpy(wrf), torch.from_numpy(rain)
        wrf = np.array(self.wrf[index], dtype=np.float32, copy=True)
        valid_wrf = np.isfinite(wrf) & (wrf > -900.0)
        # Normalize valid weather values only. The basic zero handler represents
        # missing pressure-level values with an exact zero model input.
        raw_rain = wrf[0].copy() if self.rain_transform == "log" else None
        wrf = np.where(valid_wrf, (wrf - self.mean) / self.std, 0.0)
        if raw_rain is not None:
            wrf[0] = np.where(valid_wrf[0], np.log(np.maximum(raw_rain, 0.0) + 0.1), 0.0)
        rain = np.array(self.tccip_vector[index], dtype=np.float32, copy=True)
        rain[~np.isfinite(rain) | (rain <= -90.0)] = 0.0
        return torch.from_numpy(wrf), torch.from_numpy(rain)


def estimate_wrf_normalization(wrf: np.ndarray, indices: np.ndarray, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    positions = np.linspace(0, len(indices) - 1, min(sample_count, len(indices)), dtype=np.int64)
    total = np.zeros(wrf.shape[1], dtype=np.float64)
    total_sq = np.zeros(wrf.shape[1], dtype=np.float64)
    count = np.zeros(wrf.shape[1], dtype=np.int64)
    for position in positions:
        values = np.asarray(wrf[int(indices[position])], dtype=np.float32)
        valid = np.isfinite(values) & (values > -900.0)
        clean = np.where(valid, values, 0.0)
        total += clean.sum(axis=(1, 2), dtype=np.float64)
        total_sq += np.square(clean, dtype=np.float64).sum(axis=(1, 2), dtype=np.float64)
        count += valid.sum(axis=(1, 2))
    mean = total / count
    variance = total_sq / count - np.square(mean)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32)


def coarse_target_and_mask(rain: Tensor, fine_mask: Tensor, output_size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Area-average rain over valid cells, then retain cells with >=50% land coverage."""
    coverage = F.interpolate(fine_mask, size=output_size, mode="area")
    rainfall_sum = F.interpolate(rain * fine_mask, size=output_size, mode="area")
    target = rainfall_sum / coverage.clamp_min(1e-6)
    coarse_mask = (coverage >= 0.5).to(rain.dtype)
    return target, coarse_mask


def masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return ((prediction - target).square() * mask).sum() / (mask.sum() * prediction.shape[0]).clamp_min(1.0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, fine_mask: Tensor, device: torch.device, max_batches: int | None) -> float:
    model.eval()
    losses: list[float] = []
    for batch_index, (wrf, rain) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        wrf, rain = wrf.to(device, non_blocking=True), rain.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            target, coarse_mask = coarse_target_and_mask(rain, fine_mask, (80, 60))
            losses.append(float(masked_mse(model(wrf), target, coarse_mask).item()))
    return float(np.mean(losses)) if losses else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/unet_coarse_80x60"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--stats-samples", type=int, default=128)
    parser.add_argument("--na-handler", choices=("zero",), default="zero")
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
    mean, std = estimate_wrf_normalization(wrf, train_indices, args.stats_samples)
    np.savez(args.output_dir / "wrf_normalization.npz", mean=mean, std=std)

    train_dataset = RainDataset(arrays_dir, train_indices, mean, std, args.na_handler)
    val_dataset = RainDataset(arrays_dir, val_indices, mean, std, args.na_handler)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fine_mask = torch.from_numpy(np.load(arrays_dir / "tccip_001_mask.npy").astype(np.float32)).to(device)
    model = NoSkipCNN(input_channels=wrf.shape[1], base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_val_mse = float("inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_index, (wrf_batch, rain_batch) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            wrf_batch, rain_batch = wrf_batch.to(device, non_blocking=True), rain_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                target, coarse_mask = coarse_target_and_mask(rain_batch, fine_mask, (80, 60))
                loss = masked_mse(model(wrf_batch), target, coarse_mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        train_mse = float(np.mean(train_losses)) if train_losses else float("nan")
        val_mse = evaluate(model, val_loader, fine_mask, device, args.max_val_batches)
        row = {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "best_val_mse": best_val_mse, "model_config": vars(args)}, args.output_dir / "best.pt")

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best validation MSE: {best_val_mse:.6f}")


if __name__ == "__main__":
    main()
