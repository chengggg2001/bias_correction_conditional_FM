#!/usr/bin/env python3
"""Train an encoder-decoder that predicts TCCIP rain from WRF meteorology."""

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


class WRFToTCCIPRain(nn.Module):
    """U-Net-like encoder-decoder from the WRF grid to the TCCIP rain grid."""

    def __init__(self, input_channels: int = 21, base_channels: int = 32) -> None:
        super().__init__()
        b = base_channels
        self.encoder1 = ConvBlock(input_channels, b)
        self.encoder2 = ConvBlock(b, b * 2)
        self.encoder3 = ConvBlock(b * 2, b * 4)
        self.bottleneck = ConvBlock(b * 4, b * 8)
        self.decoder3 = ConvBlock(b * 8 + b * 4, b * 4)
        self.decoder2 = ConvBlock(b * 4 + b * 2, b * 2)
        self.decoder1 = ConvBlock(b * 2 + b, b)
        self.head = nn.Sequential(
            nn.Conv2d(b, b, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(b, 1, kernel_size=1),
        )

    @staticmethod
    def downsample(x: Tensor) -> Tensor:
        return F.max_pool2d(x, kernel_size=2, stride=2)

    @staticmethod
    def upsample_to(x: Tensor, skip: Tensor) -> Tensor:
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: Tensor) -> Tensor:
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.downsample(enc1))
        enc3 = self.encoder3(self.downsample(enc2))
        latent = self.bottleneck(self.downsample(enc3))

        dec3 = self.decoder3(torch.cat((self.upsample_to(latent, enc3), enc3), dim=1))
        dec2 = self.decoder2(torch.cat((self.upsample_to(dec3, enc2), enc2), dim=1))
        dec1 = self.decoder1(torch.cat((self.upsample_to(dec2, enc1), enc1), dim=1))
        rain_grid = F.interpolate(dec1, size=(401, 301), mode="bilinear", align_corners=False)
        return F.softplus(self.head(rain_grid))


class RainDataset(Dataset):
    def __init__(self, arrays_dir: Path, indices: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.wrf = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
        self.tccip = np.load(arrays_dir / "tccip_001_1980_2022.npy", mmap_mode="r")
        self.mean = mean[:, None, None]
        self.std = std[:, None, None]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor]:
        index = int(self.indices[item])
        wrf = np.array(self.wrf[index], dtype=np.float32, copy=True)
        # Channel-mean imputation yields normalized zero instead of an
        # artificial extreme. The cross-attention prototype also adds NA masks.
        wrf = np.where(np.isfinite(wrf) & (wrf > -900.0), wrf, self.mean)
        wrf = (wrf - self.mean) / self.std
        rain = np.array(self.tccip[index, 0], dtype=np.float32, copy=True)
        rain[~np.isfinite(rain) | (rain <= -90.0)] = 0.0
        return torch.from_numpy(wrf), torch.from_numpy(rain[None])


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
    std = np.sqrt(np.maximum(variance, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def masked_mse(prediction: Tensor, target: Tensor, valid_mask: Tensor) -> Tensor:
    squared_error = (prediction - target).square() * valid_mask
    return squared_error.sum() / (valid_mask.sum() * prediction.shape[0])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, mask: Tensor, device: torch.device, max_batches: int | None) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for wrf, rain in loader:
        if max_batches is not None and batches >= max_batches:
            break
        wrf, rain = wrf.to(device, non_blocking=True), rain.to(device, non_blocking=True)
        prediction = model(wrf)
        total_loss += float(masked_mse(prediction, rain, mask).item())
        batches += 1
    return total_loss / max(batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/wrf_to_tccip_rain_mse"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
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
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise RuntimeError("Expected non-empty 1980-2018 train and 2019-2020 validation splits")

    wrf = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    mean, std = estimate_wrf_normalization(wrf, train_indices, args.stats_samples)
    np.savez(args.output_dir / "wrf_normalization.npz", mean=mean, std=std)
    feature_names = np.load(arrays_dir / "wrf_feature_names.npy").tolist()

    train_dataset = RainDataset(arrays_dir, train_indices, mean, std)
    val_dataset = RainDataset(arrays_dir, val_indices, mean, std)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask = torch.from_numpy(np.load(arrays_dir / "tccip_001_mask.npy").astype(np.float32)).to(device)
    model = WRFToTCCIPRain(input_channels=wrf.shape[1], base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_val_mse = float("inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        for wrf_batch, rain_batch in train_loader:
            if args.max_train_batches is not None and batches >= args.max_train_batches:
                break
            wrf_batch = wrf_batch.to(device, non_blocking=True)
            rain_batch = rain_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                prediction = model(wrf_batch)
                loss = masked_mse(prediction, rain_batch, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())
            batches += 1

        train_mse = train_loss / max(batches, 1)
        val_mse = evaluate(model, val_loader, mask, device, args.max_val_batches)
        row = {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "model_config": {"input_channels": int(wrf.shape[1]), "base_channels": args.base_channels},
                    "feature_names": feature_names,
                    "best_val_mse": best_val_mse,
                },
                args.output_dir / "best.pt",
            )

    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best validation MSE: {best_val_mse:.6f}")


if __name__ == "__main__":
    main()
