#!/usr/bin/env python3
"""Train the coarse no-skip U-Net and run best-checkpoint test inference."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.UNet import (
    NoSkipCNN,
    RainDataset,
    estimate_wrf_normalization,
    set_seed,
)


def masked_vector_mse(prediction: Tensor, target: Tensor, valid_mask: Tensor) -> Tensor:
    """MSE over the valid 0.05-degree TCCIP cells only."""
    prediction_vector = prediction[:, 0][:, valid_mask]
    return (prediction_vector - target).square().mean()


def vectors_to_fields(vectors: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Restore valid-cell vectors to 80 x 60 maps for output and plotting."""
    fields = np.full((len(vectors), *valid_mask.shape), np.nan, dtype=np.float32)
    fields[:, valid_mask] = vectors
    return fields


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    valid_mask: Tensor,
    device: torch.device,
    max_batches: int | None,
) -> float:
    model.eval()
    losses: list[float] = []
    for batch_index, (wrf, target) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        wrf = wrf.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            losses.append(float(masked_vector_mse(model(wrf), target, valid_mask).item()))
    return float(np.mean(losses)) if losses else float("nan")


def save_loss_curve(history: list[dict[str, float | int]], total_seconds: float, output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_mse"]) for row in history]
    val_loss = [float(row["val_mse"]) for row in history]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(epochs, train_loss, label="training MSE", linewidth=2)
    ax.plot(epochs, val_loss, label="validation MSE", linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Masked MSE", title="WRF to TCCIP Coarse-Rain Training")
    ax.grid(alpha=0.25)
    ax.legend()
    ax.text(
        0.98,
        0.97,
        f"Total training time: {format_duration(total_seconds)}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def run_test_inference(
    model: nn.Module,
    checkpoint_path: Path,
    test_loader: DataLoader,
    test_indices: np.ndarray,
    dates: np.ndarray,
    valid_mask: Tensor,
    device: torch.device,
    output_dir: Path,
    max_batches: int | None,
) -> dict[str, float | int | str]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    saved_dates: list[np.ndarray] = []
    squared_error_sum = 0.0
    valid_count = 0
    offset = 0
    valid_mask_np = valid_mask.cpu().numpy().astype(bool)

    for batch_index, (wrf, target) in enumerate(test_loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch_size = wrf.shape[0]
        wrf = wrf.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prediction = model(wrf)
            prediction_vector = prediction[:, 0][:, valid_mask]
            squared_error_sum += float((prediction_vector - target).square().sum().item())
            valid_count += int(target.numel())

        predictions.append(vectors_to_fields(prediction_vector.float().cpu().numpy(), valid_mask_np))
        targets.append(vectors_to_fields(target.float().cpu().numpy(), valid_mask_np))
        batch_indices = test_indices[offset : offset + batch_size]
        saved_dates.append(np.asarray(dates[batch_indices]))
        offset += batch_size

    if not predictions:
        raise RuntimeError("No test batches were evaluated")
    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    date_array = np.concatenate(saved_dates, axis=0)
    np.save(output_dir / "test_prediction_rain.npy", prediction_array)
    np.save(output_dir / "test_target_rain.npy", target_array)
    np.save(output_dir / "test_dates.npy", date_array)
    np.save(output_dir / "test_coarse_land_mask.npy", valid_mask_np.astype(np.uint8)[None, None])
    metrics: dict[str, float | int | str] = {
        "checkpoint": str(checkpoint_path),
        "test_samples": int(prediction_array.shape[0]),
        "test_masked_mse": squared_error_sum / max(valid_count, 1),
        "prediction_shape": list(prediction_array.shape),
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def cwa_rainfall_colormap() -> tuple[ListedColormap, BoundaryNorm, np.ndarray]:
    """Discrete cumulative-rainfall palette following CWA-style thresholds."""
    # Values above the final 300 mm/day boundary use the over color.
    boundaries = np.array([0, 1, 2, 6, 10, 15, 20, 30, 40, 50, 70, 90, 110, 130, 150, 200, 300])
    colors = [
        "#f4f4f4", "#bce7f7", "#76c8ee", "#2d9ed5", "#28b77c", "#79ca43",
        "#cae143", "#ffe144", "#ffbb32", "#ff8b26", "#f65a24", "#e52f21",
        "#ce2175", "#9b35a6", "#6e2ca0", "#4b1d78",
    ]
    cmap = ListedColormap(colors, name="cwa_rainfall")
    # Keep extreme rainfall visually distinct from the white 0 mm/day bin.
    cmap.set_over("#d8c4ed")
    return cmap, BoundaryNorm(boundaries, len(colors)), boundaries


def save_test_comparison_plot(
    wrf_rain: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    date: np.datetime64,
    lat: np.ndarray,
    lon: np.ndarray,
    output_path: Path,
) -> None:
    """Save target, prediction, and absolute-error maps over Taiwan."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    rainfall_cmap, rainfall_norm, rainfall_boundaries = cwa_rainfall_colormap()
    error = np.abs(prediction - target)
    error_vmax = 20.0
    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), subplot_kw={"projection": projection}, constrained_layout=True)
    panels = (
        (wrf_rain, "WRF rainfall forecast", rainfall_cmap, rainfall_norm, None),
        (target, "TCCIP target", rainfall_cmap, rainfall_norm, None),
        (prediction, "Model prediction", rainfall_cmap, rainfall_norm, None),
        (error, "Absolute error", "magma", None, error_vmax),
    )
    for axis, (field, title, cmap, norm, vmax) in zip(axes, panels):
        image = axis.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, norm=norm, vmin=None if norm else 0.0, vmax=vmax, transform=projection)
        axis.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())], crs=projection)
        axis.coastlines(resolution="10m", linewidth=0.8)
        axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.45, edgecolor="0.3")
        gridlines = axis.gridlines(draw_labels=True, linewidth=0.3, color="0.4", alpha=0.5)
        gridlines.top_labels = False
        gridlines.right_labels = False
        axis.set_title(title)
        colorbar = fig.colorbar(
            image,
            ax=axis,
            orientation="horizontal",
            pad=0.06,
            label="mm day-1",
            extend="max" if norm is not None else "neither",
        )
        if norm is not None:
            colorbar.set_ticks(rainfall_boundaries)
            colorbar.set_ticklabels([str(int(value)) for value in rainfall_boundaries[:-1]] + ["300+"])
    fig.suptitle(f"WRF to TCCIP coarse-rain inference: {np.datetime_as_string(date, unit='D')}")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_daily_test_comparisons(
    wrf_rain: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    output_dir: Path,
) -> None:
    """Render every saved testing-set prediction as a Cartopy comparison."""
    output_dir.mkdir(exist_ok=True)
    for index, date in enumerate(dates, start=1):
        date_text = np.datetime_as_string(date, unit="D")
        save_test_comparison_plot(wrf_rain[index - 1], predictions[index - 1], targets[index - 1], date, lat, lon, output_dir / f"comparison_{date_text}.png")
        print(f"[output] test map {index}/{len(dates)}: {date_text}", flush=True)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/unet_coarse_80x60"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout2d probability in each encoder block.")
    parser.add_argument("--num-workers", type=int, default=0, help="Use 0 to avoid this system's unstable multiprocessing DataLoader workers.")
    parser.add_argument("--stats-samples", type=int, default=128)
    parser.add_argument("--na-handler", choices=("zero",), default="zero")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--plot-test-index", type=int, default=0, help="Index within saved test inference to plot.")
    args = parser.parse_args()
    print("[setup] starting WRF-to-TCCIP training", flush=True)
    set_seed(args.seed)
    arrays_dir = args.arrays_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("[setup] loading dates and creating data splits", flush=True)
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    train_indices = np.flatnonzero(dates <= np.datetime64("2020-12-31"))
    val_indices = np.flatnonzero((dates >= np.datetime64("2021-01-01")) & (dates <= np.datetime64("2021-12-31")))
    test_indices = np.flatnonzero((dates >= np.datetime64("2022-01-01")) & (dates <= np.datetime64("2022-12-31")))
    if not (len(train_indices) and len(val_indices) and len(test_indices)):
        raise RuntimeError("Expected non-empty 1980-2020 train, 2021 validation, and 2022 test splits")

    print(f"[setup] splits: train={len(train_indices)}, validation={len(val_indices)}, test={len(test_indices)}", flush=True)
    prepared_wrf_path = arrays_dir / "wrf_21ch_zero_normalized_float16.npy"
    wrf = np.load(prepared_wrf_path if prepared_wrf_path.exists() else arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    if prepared_wrf_path.exists():
        print(f"[setup] using preprocessed WRF: {prepared_wrf_path.name}", flush=True)
        normalization = np.load(arrays_dir / "wrf_21ch_zero_normalized_stats.npz")
        mean, std = normalization["mean"], normalization["std"]
    else:
        print(f"[setup] estimating normalization from {args.stats_samples} samples", flush=True)
        mean, std = estimate_wrf_normalization(wrf, train_indices, args.stats_samples)
        print("[setup] normalization complete", flush=True)
    np.savez(args.output_dir / "wrf_normalization.npz", mean=mean, std=std)
    train_dataset = RainDataset(arrays_dir, train_indices, mean, std, args.na_handler)
    val_dataset = RainDataset(arrays_dir, val_indices, mean, std, args.na_handler)
    test_dataset = RainDataset(arrays_dir, test_indices, mean, std, args.na_handler)
    # CUDA pinned-memory allocation fails in this environment's DataLoader
    # worker thread. Disable it rather than failing a long training run.
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers, "pin_memory": False}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    print(f"[setup] DataLoaders ready: train={len(train_loader)}, validation={len(val_loader)}, test={len(test_loader)} batches", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    valid_mask = torch.from_numpy(np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)).to(device)
    model = NoSkipCNN(input_channels=wrf.shape[1], base_channels=args.base_channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    print(f"[setup] model ready on {device}; batch_size={args.batch_size}", flush=True)
    best_val_mse = float("inf")
    history: list[dict[str, float | int]] = []
    training_start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_index, (wrf_batch, target_batch) in enumerate(train_loader):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            wrf_batch = wrf_batch.to(device, non_blocking=True)
            target_batch = target_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = masked_vector_mse(model(wrf_batch), target_batch, valid_mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))
        train_mse = float(np.mean(train_losses)) if train_losses else float("nan")
        val_mse = evaluate(model, val_loader, valid_mask, device, args.max_val_batches)
        elapsed_seconds = time.perf_counter() - training_start_time
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "elapsed_seconds": elapsed_seconds,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} | train_mse={train_mse:.6f} | "
            f"val_mse={val_mse:.6f} | elapsed={format_duration(elapsed_seconds)}",
            flush=True,
        )
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "best_val_mse": best_val_mse,
                    "model_config": {"input_channels": int(wrf.shape[1]), "base_channels": args.base_channels, "dropout": args.dropout},
                    "training_args": vars(args),
                },
                args.output_dir / "best.pt",
            )

    training_seconds = time.perf_counter() - training_start_time
    print("[output] writing history and loss curve", flush=True)
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_loss_curve(history, training_seconds, args.output_dir / "loss_curve.png")
    print("[test] running best-checkpoint inference", flush=True)
    metrics = run_test_inference(
        model,
        args.output_dir / "best.pt",
        test_loader,
        test_indices,
        dates,
        valid_mask,
        device,
        args.output_dir,
        args.max_test_batches,
    )
    saved_prediction = np.load(args.output_dir / "test_prediction_rain.npy", mmap_mode="r")
    saved_target = np.load(args.output_dir / "test_target_rain.npy", mmap_mode="r")
    saved_dates = np.load(args.output_dir / "test_dates.npy", mmap_mode="r")
    all_wrf_rain = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")
    saved_indices = np.searchsorted(dates, saved_dates)
    saved_wrf_rain = np.asarray(all_wrf_rain[saved_indices], dtype=np.float32)
    np.save(args.output_dir / "test_wrf_rain.npy", saved_wrf_rain)
    if not 0 <= args.plot_test_index < len(saved_dates):
        raise ValueError(f"plot_test_index must be in [0, {len(saved_dates) - 1}]")
    coarse_lat = np.load(arrays_dir / "tccip_005_lat.npy")
    coarse_lon = np.load(arrays_dir / "tccip_005_lon.npy")
    daily_plot_dir = args.output_dir / "test_comparisons"
    print(f"[output] rendering {len(saved_dates)} daily Cartopy comparison maps", flush=True)
    save_daily_test_comparisons(saved_wrf_rain, saved_prediction, saved_target, saved_dates, coarse_lat, coarse_lon, daily_plot_dir)
    print(f"Training complete | total_time={format_duration(training_seconds)}")
    print(f"Best validation MSE: {best_val_mse:.6f}")
    print(f"Test masked MSE: {float(metrics['test_masked_mse']):.6f}")
    print(f"Saved: {args.output_dir / 'loss_curve.png'}")
    print(f"Saved: {args.output_dir / 'test_prediction_rain.npy'}")
    print(f"Saved: {daily_plot_dir}")


if __name__ == "__main__":
    main()
