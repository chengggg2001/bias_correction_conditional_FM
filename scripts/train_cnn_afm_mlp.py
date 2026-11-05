#!/usr/bin/env python3
"""Train flow matching with selectable initial field and WRF conditioning."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

SOURCE_PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_PROJECT_DIR))
from lr_schedule import make_lr_scheduler, learning_rates, save_learning_rate_curve

from model.UNet import NoSkipCNN, RainDataset, estimate_wrf_normalization, set_seed
from model.UNet_wrf_regridded import GroupedUNetWRFRegridded, RegriddedRainDataset, UNetWRFRegridded
from model.VelocityMLP import VelocityMLP
from model.VelocityCNN import VelocityCNN
from model.InitialField import InitialField


class StepTimings:
    """Opt-in synchronized wall timing; intentionally disables async overlap."""

    def __init__(self, enabled: bool, device: torch.device):
        self.enabled, self.device = enabled, device
        self.rows = {}

    def sync(self):
        if self.enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            row = self.rows.setdefault(name, {"seconds": 0.0, "calls": 0})
            row["seconds"] += time.perf_counter() - start
            row["calls"] += 1

    def batches(self, loader, prefix):
        with self.measure(prefix + ".iterator_start"):
            iterator = iter(loader)
        while True:
            # Do not count the terminal StopIteration as a batch.
            self.sync()
            start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if self.enabled:
                row = self.rows.setdefault(prefix + ".data_wait", {"seconds": 0.0, "calls": 0})
                row["seconds"] += time.perf_counter() - start
                row["calls"] += 1
            yield batch

    def report(self, path, epoch):
        if not self.enabled:
            return
        result = {name: {**row, "mean_ms": row["seconds"] * 1000 / row["calls"]}
                  for name, row in self.rows.items()}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"epoch": epoch, "mode": "synchronized_wall", "stages": result}) + "\n")
        for name, row in result.items():
            print(f"[timing] {name}: {row['seconds']:.3f}s / {row['calls']} calls = {row['mean_ms']:.3f}ms/call", flush=True)
        self.rows.clear()


RAIN_LOG_OFFSET = 0.1


def rainfall_to_log_scale(rainfall: Tensor) -> Tensor:
    return torch.log(rainfall.clamp_min(0.0) + RAIN_LOG_OFFSET)


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def write_history(history: list[dict[str, object]], output_path: Path) -> None:
    """Atomically persist epoch history so it can be plotted during training."""
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temporary_path.replace(output_path)


def save_loss_curve(history: list[dict[str, object]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_total_loss"]) for row in history]
    validation_loss = [float(row["val_total_loss"]) for row in history]
    total_seconds = float(history[-1]["elapsed_seconds"])
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.plot(epochs, train_loss, label="training total loss", linewidth=2)
    axis.plot(epochs, validation_loss, label="validation total loss", linewidth=2)
    axis.set(xlabel="Epoch", ylabel="Flow-matching total loss")
    axis.set_title("AFM training history", fontsize=16)
    axis.grid(alpha=0.25)
    axis.legend()
    axis.text(0.98, 0.97, f"Training time: {format_duration(total_seconds)}", transform=axis.transAxes, ha="right", va="top", bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9})
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_fair_evaluation_curve(history: list[dict[str, object]], output_path: Path) -> None:
    """Plot Monte Carlo train/validation scores with dropout disabled."""
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    panels = (
        ("Total loss", "fair_train_total_loss", "fair_val_total_loss"),
        ("Velocity MSE", "fair_train_velocity_mse", "fair_val_velocity_mse"),
        ("Encoder penalty", "fair_train_encoder_penalty", "fair_val_encoder_penalty"),
    )
    for axis, (title, train_key, validation_key) in zip(axes, panels):
        axis.plot(epochs, [float(row[train_key]) for row in history], label="training (eval mode)", linewidth=2)
        axis.plot(epochs, [float(row[validation_key]) for row in history], label="validation (eval mode)", linewidth=2)
        axis.set(xlabel="Epoch", ylabel=title)
        axis.set_title(title, fontsize=16)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Monte Carlo train/validation evaluation: dropout off", fontsize=17)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_component_loss_curve(history: list[dict[str, object]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    axes = axes.ravel()
    panels = (
        (r"Total objective ($\mathrm{velocity\ MSE}+\lambda\,\mathrm{penalty}$)", "fair_train_total_loss", "fair_val_total_loss"),
        (r"Velocity difference $\|u_\phi(x_t,t)-(x_1-x_0)\|^2$", "fair_train_velocity_mse", "fair_val_velocity_mse"),
        (r"Encoder penalty $\|e\|^2$", "fair_train_encoder_penalty", "fair_val_encoder_penalty"),
    )
    for axis, (title, train_key, validation_key) in zip(axes, panels):
        axis.plot(epochs, [float(row[train_key]) for row in history], label="training", linewidth=2)
        axis.plot(epochs, [float(row[validation_key]) for row in history], label="validation", linewidth=2)
        axis.set(xlabel="Epoch", ylabel=title)
        axis.set_title(title, fontsize=14)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[2].axhline(1.0, color="tab:red", linestyle="--", linewidth=1.5, label=r"$\mathbb{E}[e^2]=1$")
    axes[2].legend()
    sigma_axis = axes[3]
    sigma_axis.plot(epochs, [float(row["sigma_z"]) for row in history], color="tab:green", linewidth=2, label=r"$\sigma_z$")
    sigma_axis.set(xlabel="Epoch", ylabel=r"$\sigma_z$ (log-rain units)")
    sigma_axis.set_title(r"Noise scheduler ($\sigma_z$)", fontsize=14)
    sigma_axis.grid(alpha=0.25)
    sigma_axis.legend()
    raw_axis = axes[4]
    sigma_squared = np.square([float(row["sigma_z"]) for row in history])
    raw_axis.plot(epochs, np.asarray([float(row["fair_train_encoder_penalty"]) for row in history]) * sigma_squared, label="training", linewidth=2)
    raw_axis.plot(epochs, np.asarray([float(row["fair_val_encoder_penalty"]) for row in history]) * sigma_squared, label="validation", linewidth=2)
    raw_axis.set(xlabel="Epoch", ylabel=r"$\|x_1-z\|^2$ (log-rain MSE)")
    raw_axis.set_title(r"Exact difference ($\mathrm{penalty}\times\sigma_z^2$)", fontsize=14)
    raw_axis.grid(alpha=0.25)
    raw_axis.legend()
    duration_axis = axes[5]
    duration_axis.plot(epochs, np.asarray([float(row["elapsed_seconds"]) for row in history]) / 3600.0, color="tab:purple", linewidth=2)
    duration_axis.set(xlabel="Epoch", ylabel="Cumulative hours")
    duration_axis.set_title("Training duration", fontsize=14)
    duration_axis.grid(alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def cnn_base(encoder: nn.Module, wrf: Tensor, valid_mask: Tensor, fixed: bool) -> Tensor:
    if fixed:
        with torch.no_grad():
            field = encoder(wrf)
    else:
        field = encoder(wrf)
    return field[:, 0][:, valid_mask]


def vectors_to_field(vectors: Tensor, valid_mask: Tensor) -> Tensor:
    field = torch.zeros((vectors.shape[0], 1, *valid_mask.shape), dtype=vectors.dtype, device=vectors.device)
    field[:, 0][:, valid_mask] = vectors
    return field


def velocity_on_grid(velocity, x_t, time, valid_mask, wrf=None):
    land_mask = valid_mask[None, None].to(dtype=x_t.dtype)
    if getattr(velocity, "condition_channels", 0):
        if wrf is None:
            raise ValueError("Conditioned velocity requires WRF inputs")
        return velocity(x_t, time, land_mask, torch.where(valid_mask, wrf, 0.0))
    return velocity(x_t, time, land_mask)


def velocity_prediction(velocity: nn.Module, velocity_model: str, x_t: Tensor, time: Tensor, valid_mask: Tensor, wrf: Tensor | None = None) -> Tensor:
    if velocity_model == "mlp":
        if getattr(velocity, "condition_channels", 0):
            if wrf is None:
                raise ValueError("Conditioned velocity requires WRF inputs")
            return velocity(x_t, time, wrf[:, :, valid_mask])
        return velocity(x_t, time)
    return velocity_on_grid(velocity, vectors_to_field(x_t, valid_mask), time, valid_mask, wrf)[:, 0][:, valid_mask]


def masked_grid_mse(prediction: Tensor, target: Tensor, valid_mask: Tensor) -> Tensor:
    """Mean over valid cells and all leading dimensions; discard NA before subtraction."""
    difference = torch.where(valid_mask, prediction, 0.0) - torch.where(valid_mask, target, 0.0)
    fields = difference.numel() // valid_mask.numel()
    return difference.square().sum() / (valid_mask.sum() * fields)


def encoder_grid(encoder: nn.Module, wrf: Tensor, fixed: bool) -> Tensor:
    if fixed:
        with torch.no_grad():
            return encoder(wrf)
    return encoder(wrf)


def grid_fm_loss(velocity, encoder, wrf, target, valid_mask, fixed, time,
                 base_noise_std, encoder_penalty_lambda, noise_generator, timings):
    with timings.measure("train.target_log"):
        target = vectors_to_field(rainfall_to_log_scale(target), valid_mask)
    with timings.measure("train.encoder"):
        base = encoder_grid(encoder, wrf, fixed)
    with timings.measure("train.build_flow"):
        penalty = target.new_zeros(()) if isinstance(encoder, InitialField) else masked_grid_mse(target, base, valid_mask) / max(base_noise_std, 1e-6)**2
        noise = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=noise_generator) if base_noise_std > 0 else 0.0
        start = torch.where(valid_mask, base + base_noise_std * noise, 0.0)
        if time.ndim == 2:
            time = time[:, None, :]
        spatial_time = time[..., None, None]
        intermediate = torch.where(valid_mask, spatial_time * target[:, None] + (1 - spatial_time) * start[:, None], 0.0)
        direction = (target - start)[:, None].expand(-1, time.shape[1], -1, -1, -1)
    with timings.measure("train.velocity_including_grid_conversion"):
        condition = wrf.repeat_interleave(time.shape[1], dim=0) if getattr(velocity, "condition_channels", 0) else None
        prediction = velocity_on_grid(velocity, intermediate.flatten(0, 1), time.flatten(0, 1), valid_mask, condition)
    with timings.measure("train.loss"):
        velocity_loss = masked_grid_mse(prediction, direction.flatten(0, 1), valid_mask)
        total = velocity_loss + encoder_penalty_lambda * penalty
    return total, velocity_loss, penalty


def fm_loss(
    velocity: nn.Module,
    encoder: nn.Module,
    wrf: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    fixed: bool,
    time: Tensor,
    base_noise_std: float,
    encoder_penalty_lambda: float,
    velocity_model: str,
    noise_generator: torch.Generator | None = None,
    timings: StepTimings | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    timings = timings or StepTimings(False, wrf.device)
    if velocity_model == "cnn":
        return grid_fm_loss(velocity, encoder, wrf, target, valid_mask, fixed, time,
                            base_noise_std, encoder_penalty_lambda, noise_generator, timings)
    with timings.measure("train.target_log"):
        target = rainfall_to_log_scale(target)
    with timings.measure("train.encoder"):
        base = cnn_base(encoder, wrf, valid_mask, fixed)
    with timings.measure("train.build_flow"):
        residual = (target - base) / max(base_noise_std, 1e-6)
        encoder_penalty = target.new_zeros(()) if isinstance(encoder, InitialField) else residual.square().mean()
        if base_noise_std > 0.0:
            noise = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=noise_generator)
            base = base + base_noise_std * noise
        # B x K x 1 times share one encoder evaluation and one noisy start per pair.
        if time.ndim == 2:
            time = time[:, None, :]
        count = time.shape[1]
        x_t = time * target[:, None, :] + (1.0 - time) * base[:, None, :]
        direction = (target - base)[:, None, :].expand(-1, count, -1)
    with timings.measure("train.velocity_including_grid_conversion"):
        condition = wrf.repeat_interleave(count, dim=0) if getattr(velocity, "condition_channels", 0) else None
        prediction = velocity_prediction(velocity, velocity_model, x_t.flatten(0, 1), time.flatten(0, 1), valid_mask, condition)
    with timings.measure("train.loss"):
        velocity_loss = F.mse_loss(prediction, direction.flatten(0, 1))
        total_loss = velocity_loss + encoder_penalty_lambda * encoder_penalty
    return total_loss, velocity_loss, encoder_penalty


@torch.no_grad()
def evaluate(velocity: nn.Module, encoder: nn.Module, loader: DataLoader, valid_mask: Tensor, device: torch.device, fixed: bool, base_noise_std: float, encoder_penalty_lambda: float, velocity_model: str, max_batches: int = 0, mc_samples: int = 8, timings: StepTimings | None = None, timing_prefix: str = "eval") -> tuple[float, float, float]:
    """Monte Carlo estimate over independent t and noise samples for each field."""
    timings = timings or StepTimings(False, device)
    velocity.eval()
    encoder.eval()
    sums = torch.zeros(3, device=device)
    field_count = 0
    for batch_index, (wrf, target) in enumerate(timings.batches(loader, timing_prefix), start=1):
        with timings.measure(timing_prefix + ".transfer"):
            wrf = wrf.to(device, dtype=torch.float32, non_blocking=True)
            target = target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            with timings.measure(timing_prefix + ".target_log"):
                target_log = rainfall_to_log_scale(target)
                if velocity_model == "cnn":
                    target_log = vectors_to_field(target_log, valid_mask)
            with timings.measure(timing_prefix + ".encoder"):
                z = encoder_grid(encoder, wrf, fixed) if velocity_model == "cnn" else cnn_base(encoder, wrf, valid_mask, fixed)
            with timings.measure(timing_prefix + ".encoder_penalty"):
                encoder_penalty = target_log.new_zeros(()) if isinstance(encoder, InitialField) else (masked_grid_mse(target_log, z, valid_mask) if velocity_model == "cnn" else (target_log - z).square().mean()) / max(base_noise_std, 1e-6)**2
            for draw in range(mc_samples):
                # Independent uniform times and Gaussian perturbations per field.
                with timings.measure(timing_prefix + ".build_flow"):
                    time = torch.rand((len(target), 1), device=device)
                    x_0 = z if base_noise_std == 0.0 else z + base_noise_std * torch.randn_like(z)
                    if velocity_model == "cnn":
                        time_grid = time[..., None, None]
                        x_0 = torch.where(valid_mask, x_0, 0.0)
                        x_t = torch.where(valid_mask, time_grid * target_log + (1.0 - time_grid) * x_0, 0.0)
                    else:
                        x_t = time * target_log + (1.0 - time) * x_0
                with timings.measure(timing_prefix + ".velocity_including_grid_conversion"):
                    prediction = velocity_on_grid(velocity, x_t, time, valid_mask, wrf) if velocity_model == "cnn" else velocity_prediction(velocity, velocity_model, x_t, time, valid_mask, wrf)
                with timings.measure(timing_prefix + ".loss_and_accumulate"):
                    velocity_loss = masked_grid_mse(prediction, target_log - x_0, valid_mask) if velocity_model == "cnn" else F.mse_loss(prediction, target_log - x_0)
                    sums += torch.stack((velocity_loss + encoder_penalty_lambda * encoder_penalty, velocity_loss, encoder_penalty)).float() * len(target)
                field_count += len(target)
        if max_batches and batch_index >= max_batches:
            break
    return tuple((sums / field_count).tolist())


@torch.no_grad()
def estimate_cnn_rmse(encoder: nn.Module, loader: DataLoader, valid_mask: Tensor, device: torch.device) -> float:
    """Evaluate sqrt(mean((x - CNN(y))**2)) over the complete training set."""
    was_training = encoder.training
    encoder.eval()
    squared_error_sum = torch.zeros((), device=device, dtype=torch.float64)
    value_count = 0
    for wrf, target in loader:
        wrf = wrf.to(device, dtype=torch.float32, non_blocking=True)
        target = target.to(device, non_blocking=True)
        base = cnn_base(encoder, wrf, valid_mask, fixed=True)
        squared_error_sum += (rainfall_to_log_scale(target) - base).square().sum().double()
        value_count += target.numel()
    encoder.train(was_training)
    return math.sqrt((squared_error_sum / value_count).item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-project-dir", type=Path, default=SOURCE_PROJECT_DIR)
    parser.add_argument("--lr-decay", choices=("none", "cosine"), default="cosine")
    parser.add_argument("--lr-min-ratio", type=float, default=0.01,
                        help="Final learning rate as a fraction of each parameter group's starting rate.")
    parser.add_argument("--lr-decay-epochs", type=int,
                        help="Cosine horizon; defaults to epochs for a new run and the saved horizon on resume.")
    parser.add_argument("--initial", type=str.lower, choices=("wrf", "wrf_encoder", "noise"), default="wrf_encoder",
                        help="Initial mean: WRF log-rain, learned encoder, or zero (pure noise).")
    parser.add_argument("--wrf-rain-transform", choices=("log", "standard"), default="log",
                        help="WRF RAINNC input: log(0.1+rain), or legacy standardization; other channels remain standardized.")
    parser.add_argument("--velocity-condition", type=str.lower, choices=("none", "wrf"), default="none",
                        help="Optional multivariable WRF conditioning of the velocity network.")
    parser.add_argument("--cnn-checkpoint", type=Path, help="Required only when encoder-weight is fixed.")
    parser.add_argument("--resume-checkpoint", type=Path, help="AFM best.pt or lowest_sigma.pt from which to continue. Restores model, optimizer, scheduler sigma, and available history.")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder-weight", choices=("fixed", "trained"), default="trained")
    parser.add_argument("--wrf-input", "--encoder-model", dest="encoder_model", help="WRF input representation; also selects the learned encoder when initial=wrf_encoder.", choices=("raw", "wrf_regridded", "wrf_regridded_grouped"), default="raw")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum epoch safety cap; training can stop earlier at a sigma plateau.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--profile-timing", action="store_true", help="Synchronize and time detailed stages; diagnostic runs only. Writes timings.jsonl.")
    parser.add_argument("--train-time-samples", type=int, default=8, help="Independent Uniform(0,1) times per (WRF, rain) pair, sharing one noisy start. Velocity batch scales by this factor.")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--sampler", type=str.lower, choices=("euler", "rk4"), default="rk4", help="Sampler for --inference-next.")
    parser.add_argument("--steps", type=int, default=100, help="Integration steps for --inference-next.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--encoder-learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--velocity-dropout", dest="velocity_dropout", type=float, default=0.1, help="Dropout2d probability in the velocity network.")
    parser.add_argument("--velocity-model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--velocity-base-channels", type=int, default=64)
    parser.add_argument("--encoder-base-channels", type=int, help="U-Net base width; defaults to 8 for the grouped encoder and 32 otherwise.")
    parser.add_argument("--encoder-dropout", dest="encoder_dropout", type=float, default=0.2, help="Dropout2d probability in the encoder UNet.")
    parser.add_argument("--encoder-penalty-lambda", type=float, default=0.0, help="Weight for ||(log(0.1+x) - encoder(WRF)) / sigma_z||^2; active only for trained encoders.")
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--base-noise-std", type=float, default=None, help="Optional manual initial sigma_z in log-rain units; omit to initialize from the full training-set initial-mean RMSE.")
    parser.add_argument("--sigma-update-interval", type=int, default=10_000, help="Optimizer-step interval for initial-mean RMSE/EMA updates; fixed means reuse their cached RMSE. Set 0 to disable.")
    parser.add_argument("--sigma-ema-beta", type=float, default=0.1, help="EMA update weight: sigma_z <- (1-beta) sigma_z + beta sigma_current.")
    parser.add_argument("--stop-on-sigma-plateau", action=argparse.BooleanOptionalAction, default=False, help="Stop when sigma_z does not achieve a meaningful new minimum for the requested number of scheduler updates.")
    parser.add_argument("--sigma-plateau-relative-threshold", type=float, default=0.005, help="Minimum relative reduction from the best scheduler sigma required to count as an improvement; 0.005 means 0.5%%.")
    parser.add_argument("--sigma-plateau-patience", type=int, default=3, help="Scheduler updates without a meaningful new sigma minimum tolerated before stopping.")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Limit train batches per epoch for a smoke test; 0 uses all batches.")
    parser.add_argument("--max-val-batches", type=int, default=0, help="Limit validation batches for a smoke test; 0 uses all batches.")
    parser.add_argument("--fair-eval-samples", type=int, help="Fixed random training fields used for MC evaluation each epoch; overrides --fair-eval-fraction. Set 0 for all training samples.")
    parser.add_argument("--fair-eval-fraction", type=float, default=0.25, help="Training-split fraction used for MC evaluation when --fair-eval-samples is omitted.")
    parser.add_argument("--mc-eval-samples", type=int, default=8, help="Independent uniform t and Gaussian noise samples per field during MC evaluation.")
    parser.add_argument("--fair-eval-interval", type=int, default=1, help="Run train/validation Monte Carlo evaluation every N epochs; default recomputes every epoch.")
    parser.add_argument("--use-preprocessed-wrf", action=argparse.BooleanOptionalAction, default=True, help="For grouped regridded encoders, directly load the normalized zero-filled 35-channel training array.")
    parser.add_argument("--inference-next", action=argparse.BooleanOptionalAction, default=False, help="Run full 2022 heavy-rain inference from lowest_sigma.pt after training or early stopping.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.learning_rate, args.encoder_learning_rate)):
        parser.error("learning rates must be finite and positive")
    if not math.isfinite(args.lr_min_ratio) or not 0 <= args.lr_min_ratio <= 1:
        parser.error("--lr-min-ratio must be in [0, 1]")
    if args.lr_decay_epochs is not None and args.lr_decay_epochs < 1:
        parser.error("--lr-decay-epochs must be positive")

    if args.train_time_samples < 1 or args.steps < 1 or args.prefetch_factor < 1 or args.num_workers < 0 or args.batch_size < 1:
        parser.error("time samples, steps, prefetch factor and batch size must be positive; workers must be non-negative")
    if args.base_noise_std is not None and args.base_noise_std < 0.0:
        parser.error("--base-noise-std must be non-negative")
    if args.sigma_update_interval < 0:
        parser.error("--sigma-update-interval must be non-negative")
    if args.max_train_batches < 0 or args.max_val_batches < 0 or (args.fair_eval_samples is not None and args.fair_eval_samples < 0):
        parser.error("--max-train-batches, --max-val-batches, and --fair-eval-samples must be non-negative")
    if args.mc_eval_samples < 1:
        parser.error("--mc-eval-samples must be positive")
    if args.fair_eval_interval < 1:
        parser.error("--fair-eval-interval must be positive")
    if not 0.0 < args.fair_eval_fraction <= 1.0:
        parser.error("--fair-eval-fraction must be in (0, 1]")
    if not 0.0 <= args.sigma_ema_beta <= 1.0:
        parser.error("--sigma-ema-beta must be in [0, 1]")
    if args.sigma_plateau_relative_threshold < 0.0:
        parser.error("--sigma-plateau-relative-threshold must be non-negative")
    if args.sigma_plateau_patience < 1:
        parser.error("--sigma-plateau-patience must be positive")
    if args.patience < 1 or args.min_delta < 0.0:
        parser.error("--patience must be positive and --min-delta non-negative")
    if args.encoder_penalty_lambda < 0.0:
        parser.error("--encoder-penalty-lambda must be non-negative")
    if args.initial == "noise" and args.velocity_condition == "none":
        parser.error("initial=noise requires --velocity-condition wrf (noise+none is excluded)")
    if (args.initial != "wrf_encoder" or args.velocity_condition == "wrf") and args.encoder_model == "raw":
        parser.error("WRF/noise initials and WRF conditioning require a target-grid input: --encoder-model wrf_regridded or wrf_regridded_grouped")
    if args.initial != "wrf_encoder":
        if args.cnn_checkpoint or args.encoder_weight == "fixed" or args.encoder_penalty_lambda:
            parser.error("CNN checkpoint, fixed encoder and encoder penalty apply only to initial=wrf_encoder")
    if args.initial == "noise" and args.base_noise_std is not None and args.base_noise_std <= 0:
        parser.error("pure noise initial requires positive --base-noise-std")
    if args.encoder_weight == "fixed" and args.cnn_checkpoint is None and args.resume_checkpoint is None:
        parser.error("--cnn-checkpoint is required when encoder-weight=fixed")

    if args.resume_checkpoint is not None and args.cnn_checkpoint is not None:
        parser.error("--resume-checkpoint and --cnn-checkpoint cannot be used together")

    set_seed(args.seed)
    arrays_dir, output_dir = args.arrays_dir.resolve(), args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.resume_checkpoint.resolve() if args.resume_checkpoint else None
    resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    if resume_payload:
        for key, default in (("initial", "wrf_encoder"), ("velocity_condition", "none"), ("wrf_rain_transform", "standard")):
            if getattr(args, key) != resume_payload.get(key, default):
                parser.error(f"--{key.replace('_', '-')} does not match resumed checkpoint")
        saved_encoder_model = resume_payload.get("encoder_model")
        saved_velocity_model = resume_payload.get("velocity_model")
        if saved_encoder_model and saved_encoder_model != args.encoder_model:
            parser.error(f"--encoder-model={args.encoder_model} does not match resumed checkpoint ({saved_encoder_model})")
        if saved_velocity_model and saved_velocity_model != args.velocity_model:
            parser.error(f"--velocity-model={args.velocity_model} does not match resumed checkpoint ({saved_velocity_model})")
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    train_indices = np.flatnonzero(dates <= np.datetime64("2020-12-31"))
    val_indices = np.flatnonzero((dates >= np.datetime64("2021-01-01")) & (dates <= np.datetime64("2021-12-31")))
    uses_regridded = args.encoder_model in ("wrf_regridded", "wrf_regridded_grouped")
    if uses_regridded:
        use_preprocessed = args.encoder_model == "wrf_regridded_grouped" and args.use_preprocessed_wrf
        if use_preprocessed:
            prepared_stats = np.load(arrays_dir / "wrf_35ch_xesmf_bilinear_zero_normalized_stats.npz")
            mean, std = prepared_stats["mean"], prepared_stats["std"]
            print("[data] using preprocessed zero-filled normalized 35-channel WRF array", flush=True)
        else:
            regridded = np.load(arrays_dir / "wrf_21ch_xesmf_bilinear_float16.npy", mmap_mode="r")
            mean, std = estimate_wrf_normalization(regridded, train_indices, sample_count=128)
        if resume_payload and "wrf_normalization" in resume_payload:
            saved_stats = resume_payload["wrf_normalization"]
            mean, std = np.asarray(saved_stats["mean"], dtype=np.float32), np.asarray(saved_stats["std"], dtype=np.float32)
            if use_preprocessed and (not np.array_equal(mean, prepared_stats["mean"]) or not np.array_equal(std, prepared_stats["std"])):
                parser.error("Preprocessed WRF normalization differs from resumed checkpoint")
        np.savez(output_dir / "wrf_regridded_normalization.npz", mean=mean, std=std)
        datasets = [RegriddedRainDataset(str(arrays_dir), indices, mean, std, grouped_na_masks=args.encoder_model == "wrf_regridded_grouped", preprocessed=use_preprocessed, rain_transform=args.wrf_rain_transform) for indices in (train_indices, val_indices)]
    else:
        stats = np.load(arrays_dir / "wrf_21ch_zero_normalized_stats.npz")
        mean, std = stats["mean"], stats["std"]
        datasets = [RainDataset(arrays_dir, indices, stats["mean"], stats["std"], "zero", rain_transform=args.wrf_rain_transform) for indices in (train_indices, val_indices)]
    loader_options = {"num_workers": args.num_workers, "pin_memory": args.pin_memory and torch.cuda.is_available()}
    if args.num_workers:
        loader_options.update(persistent_workers=args.persistent_workers, prefetch_factor=args.prefetch_factor)
    loaders = [DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, **loader_options) for dataset, shuffle in zip(datasets, (True, False))]
    sigma_loader = DataLoader(datasets[0], batch_size=args.batch_size, shuffle=False, **loader_options)
    if args.fair_eval_samples is None:
        fair_count = math.ceil(len(datasets[0]) * args.fair_eval_fraction)
    else:
        fair_count = len(datasets[0]) if args.fair_eval_samples == 0 else min(args.fair_eval_samples, len(datasets[0]))
    fair_indices = np.random.default_rng(args.seed).choice(len(datasets[0]), size=fair_count, replace=False)
    fair_train_loader = DataLoader(Subset(datasets[0], fair_indices.tolist()), batch_size=args.batch_size, shuffle=False, **loader_options)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timings = StepTimings(args.profile_timing, device)
    checkpoint = torch.load(args.cnn_checkpoint.resolve(), map_location="cpu", weights_only=False) if args.cnn_checkpoint else None
    if resume_payload:
        config = resume_payload["cnn_config"]
    else:
        input_channels = 35 if args.encoder_model == "wrf_regridded_grouped" else 21
        default_base_channels = 8 if args.encoder_model == "wrf_regridded_grouped" else 32
        config = checkpoint["model_config"] if checkpoint else {"input_channels": input_channels, "base_channels": args.encoder_base_channels if args.encoder_base_channels is not None else default_base_channels, "dropout": args.encoder_dropout}
    initial_config = {"initial": args.initial, "rain_mean": float(mean[0]), "rain_std": float(std[0]), "rain_transform": args.wrf_rain_transform}
    if args.initial != "wrf_encoder":
        config = None
        initial_config = resume_payload.get("initial_config", initial_config) if resume_payload else initial_config
        encoder = InitialField(**initial_config).to(device)
    elif args.encoder_model == "wrf_regridded_grouped":
        encoder = GroupedUNetWRFRegridded(**config).to(device)
    elif args.encoder_model == "wrf_regridded":
        encoder = UNetWRFRegridded(**config).to(device)
    else:
        encoder = NoSkipCNN(**config).to(device)
    if checkpoint:
        saved_transform = checkpoint.get("wrf_rain_transform", "standard")
        if saved_transform != args.wrf_rain_transform:
            parser.error("CNN checkpoint WRF rain transform differs; use --wrf-rain-transform standard for legacy CNN weights")
        encoder.load_state_dict(checkpoint["model_state"])
    if resume_payload and args.initial == "wrf_encoder":
        encoder.load_state_dict(resume_payload["encoder_state"])
    encoder.eval()
    fixed = args.initial != "wrf_encoder" or args.encoder_weight == "fixed"
    if fixed:
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        if args.encoder_penalty_lambda:
            print("[penalty] encoder is fixed; encoder penalty has no gradient and is disabled", flush=True)
            args.encoder_penalty_lambda = 0.0
    valid_mask = torch.from_numpy(np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)).to(device)
    velocity_config = resume_payload["velocity_config"] if resume_payload else ({"field_size": int(valid_mask.sum()), "hidden_size": args.hidden_size, "depth": args.depth, "dropout": args.velocity_dropout} if args.velocity_model == "mlp" else {"base_channels": args.velocity_base_channels, "depth": args.depth, "dropout": args.velocity_dropout})
    condition_channels = (35 if args.encoder_model == "wrf_regridded_grouped" else 21) if args.velocity_condition == "wrf" else 0
    if resume_payload and velocity_config.get("condition_channels", 0) != condition_channels:
        parser.error("Velocity conditioning channels do not match resumed checkpoint")
    velocity_config["condition_channels"] = condition_channels
    velocity = (VelocityMLP(**velocity_config) if args.velocity_model == "mlp" else VelocityCNN(**velocity_config)).to(device)
    if resume_payload:
        velocity.load_state_dict(resume_payload["velocity_state"])
    parameters: list[dict[str, object]] = [{"params": velocity.parameters(), "lr": args.learning_rate, "name": "velocity"}]
    if not fixed:
        parameters.append({"params": encoder.parameters(), "lr": args.encoder_learning_rate, "name": "encoder"})
    optimizer = torch.optim.AdamW(parameters, weight_decay=1e-5)
    saved_lr_config = (resume_payload or {}).get("lr_scheduler_config")
    if (args.lr_decay_epochs is not None and saved_lr_config is not None
            and args.lr_decay_epochs != saved_lr_config["epochs"]):
        parser.error("--lr-decay-epochs differs from resumed checkpoint")
    lr_scheduler, lr_scheduler_config = make_lr_scheduler(
        optimizer, args.lr_decay, args.lr_decay_epochs or args.epochs,
        args.lr_min_ratio, resume_payload,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    if resume_payload and "optimizer_state" in resume_payload:
        optimizer.load_state_dict(resume_payload["optimizer_state"])
    if resume_payload and "scaler_state" in resume_payload:
        scaler.load_state_dict(resume_payload["scaler_state"])
    if lr_scheduler is not None and resume_payload:
        lr_scheduler.load_state_dict(resume_payload["lr_scheduler_state"])
    history_path = output_dir / "history.json"
    if resume_payload and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = []
    start_epoch = int(resume_payload.get("epoch", 0)) if resume_payload else 0
    # A selected checkpoint can predate the final history row; resume its own epoch and LR state.
    if resume_payload:
        history = [row for row in history if int(row["epoch"]) <= start_epoch]
    elapsed_offset = float(resume_payload.get("elapsed_seconds", 0.0)) if resume_payload else 0.0
    global_step = int(resume_payload.get("global_step", 0)) if resume_payload else 0
    best_val = min((float(row["val_total_loss"]) for row in history), default=float("inf"))
    start, stale_epochs = time.perf_counter(), 0
    if resume_payload:
        sigma_z = float(resume_payload["base_noise_std"])
        initial_sigma_source = f"resumed:{resume_path}"
    elif args.base_noise_std is None:
        print("[sigma] computing initial-mean RMSE over the complete training set...", flush=True)
        with timings.measure("setup.initial_sigma_total"):
            sigma_z = estimate_cnn_rmse(encoder, sigma_loader, valid_mask, device)
        initial_sigma_source = {"wrf_encoder": "full_training_cnn_rmse", "wrf": "full_training_wrf_rmse", "noise": "full_training_zero_mean_rmse"}[args.initial]
    else:
        sigma_z = args.base_noise_std
        initial_sigma_source = "manual"

    # Fixed means have a constant full-training-set MSE. Reuse that exact RMSE
    # at scheduled EMA updates instead of rereading all data each time.
    static_mean_rmse = sigma_z if args.initial != "wrf_encoder" and not resume_payload and args.base_noise_std is None else None

    def save_checkpoint(path: Path, selection: str, validation_total: float | None = None) -> None:
        """Persist model weights paired with the current scheduler value."""
        payload: dict[str, object] = {
            "initial": args.initial,
            "velocity_condition": args.velocity_condition,
            "wrf_rain_transform": args.wrf_rain_transform,
            "initial_config": initial_config if args.initial != "wrf_encoder" else None,
            "wrf_normalization": {"mean": mean.tolist(), "std": std.tolist()},
            "encoder_state": encoder.state_dict() if args.initial == "wrf_encoder" else None,
            "velocity_state": velocity.state_dict(),
            "cnn_config": config,
            "encoder_model": args.encoder_model,
            "velocity_model": args.velocity_model,
            "velocity_config": velocity_config,
            "base_noise_std": sigma_z,
            "rain_transform": "log(0.1+x)",
            "rain_log_offset": RAIN_LOG_OFFSET,
            "initial_sigma_source": initial_sigma_source,
            "sigma_updates": sigma_updates,
            "encoder_weight": args.encoder_weight,
            "checkpoint_selection": selection,
            "training_args": vars(args),
            "optimizer_state": optimizer.state_dict(),
            "lr_scheduler_state": lr_scheduler.state_dict() if lr_scheduler is not None else None,
            "lr_scheduler_config": lr_scheduler_config,
            "learning_rates_next_epoch": learning_rates(optimizer),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "elapsed_seconds": elapsed_offset + (time.perf_counter() - start),
        }
        if validation_total is not None:
            payload["selection_val_total"] = validation_total
            if selection == "lowest_validation_total":
                payload["best_val_fm_mse"] = validation_total
            elif selection == "lowest_sigma_then_validation_total":
                payload["lowest_sigma_val_total"] = validation_total
        with timings.measure("checkpoint.write"):
            torch.save(payload, path)

    print(f"[setup] device={device} initial={args.initial} velocity_condition={args.velocity_condition} encoder_weight={args.encoder_weight} train={len(datasets[0])} val={len(datasets[1])} mc_train_eval={fair_count} mc_draws_per_field={args.mc_eval_samples} fair_eval_interval={args.fair_eval_interval}", flush=True)
    if resume_payload:
        optimizer_status = "restored" if "optimizer_state" in resume_payload else "reinitialized (legacy checkpoint)"
        print(f"[resume] checkpoint={resume_path} | completed_epoch={start_epoch} | global_step={global_step} | optimizer={optimizer_status} | new_epochs={args.epochs}", flush=True)
    print(f"[sigma] initial={sigma_z:.4f} log-rain units source={initial_sigma_source} | update_interval={args.sigma_update_interval} steps | beta={args.sigma_ema_beta:.3f}", flush=True)

    print(f"[lr] mode={args.lr_decay} rates={learning_rates(optimizer)} config={lr_scheduler_config}", flush=True)
    sigma_updates: list[dict[str, float | int]] = list(resume_payload.get("sigma_updates", []) if resume_payload else [])
    sigma_plateau_streak = 0
    sigma_plateau_reached = False
    best_scheduler_sigma = min([sigma_z, *(float(update["sigma_z"]) for update in sigma_updates if "sigma_z" in update)])
    lowest_sigma = min((float(row["sigma_z"]) for row in history), default=float("inf"))
    lowest_sigma_val = min((float(row["val_total_loss"]) for row in history if abs(float(row["sigma_z"]) - lowest_sigma) <= 1e-12), default=float("inf"))
    last_fair_metrics: tuple[float, float, float, float, float, float] | None = None
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        epoch_learning_rates = learning_rates(optimizer)
        velocity.train()
        encoder.train(not fixed)
        train_sums = torch.zeros(3, device=device)
        train_batches = 0
        for batch_index, (wrf, target) in enumerate(timings.batches(loaders[0], "train"), start=1):
            with timings.measure("train.transfer"):
                wrf = wrf.to(device, dtype=torch.float32, non_blocking=True)
                target = target.to(device, non_blocking=True)
            with timings.measure("train.sample_t_and_zero_grad"):
                flow_time = torch.rand((len(target), args.train_time_samples, 1), device=device)
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss, velocity_loss, encoder_penalty = fm_loss(velocity, encoder, wrf, target, valid_mask, fixed, flow_time, sigma_z, args.encoder_penalty_lambda, args.velocity_model, timings=timings)
            with timings.measure("train.backward"):
                scaler.scale(loss).backward()
            with timings.measure("train.optimizer"):
                scaler.step(optimizer)
                scaler.update()
            with timings.measure("train.accumulate_metrics"):
                train_sums += torch.stack((loss.detach(), velocity_loss.detach(), encoder_penalty.detach())).float()
            train_batches += 1
            global_step += 1
            if args.sigma_update_interval and global_step % args.sigma_update_interval == 0:
                with timings.measure("sigma.full_pass"):
                    if args.initial != "wrf_encoder" and static_mean_rmse is not None:
                        sigma_current = static_mean_rmse
                    else:
                        sigma_current = estimate_cnn_rmse(encoder, sigma_loader, valid_mask, device)
                        if args.initial != "wrf_encoder":
                            static_mean_rmse = sigma_current
                previous_sigma = sigma_z
                sigma_z = (1.0 - args.sigma_ema_beta) * sigma_z + args.sigma_ema_beta * sigma_current
                scheduler_relative_change = abs(sigma_z - previous_sigma) / max(abs(previous_sigma), 1e-6)
                improvement_cutoff = best_scheduler_sigma * (1.0 - args.sigma_plateau_relative_threshold)
                improved_scheduler = sigma_z < improvement_cutoff
                if improved_scheduler:
                    best_scheduler_sigma = sigma_z
                    sigma_plateau_streak = 0
                else:
                    sigma_plateau_streak += 1
                if sigma_plateau_streak >= args.sigma_plateau_patience:
                    sigma_plateau_reached = True
                sigma_updates.append({"step": global_step, "sigma_current": sigma_current, "sigma_z": sigma_z, "scheduler_relative_change": scheduler_relative_change, "best_scheduler_sigma": best_scheduler_sigma, "improved_scheduler": improved_scheduler, "no_improvement_streak": sigma_plateau_streak})
                status = "improved" if improved_scheduler else "no_improvement"
                print(f"[sigma] step={global_step} | cnn_rmse={sigma_current:.4f} | sigma_z={previous_sigma:.4f} -> {sigma_z:.4f} | delta_scheduler={scheduler_relative_change:.3%} | best_sigma={best_scheduler_sigma:.4f} | {status}={sigma_plateau_streak}/{args.sigma_plateau_patience}", flush=True)
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
        train_loss, train_velocity_loss, train_encoder_penalty = (train_sums / train_batches).tolist()
        fair_evaluated = epoch == start_epoch + 1 or epoch % args.fair_eval_interval == 0
        if fair_evaluated:
            fair_train_loss, fair_train_velocity_loss, fair_train_encoder_penalty = evaluate(velocity, encoder, fair_train_loader, valid_mask, device, fixed, sigma_z, args.encoder_penalty_lambda, args.velocity_model, mc_samples=args.mc_eval_samples, timings=timings, timing_prefix="eval_train")
            val_loss, val_velocity_loss, val_encoder_penalty = evaluate(velocity, encoder, loaders[1], valid_mask, device, fixed, sigma_z, args.encoder_penalty_lambda, args.velocity_model, args.max_val_batches, args.mc_eval_samples, timings=timings, timing_prefix="eval_val")
            last_fair_metrics = (fair_train_loss, fair_train_velocity_loss, fair_train_encoder_penalty, val_loss, val_velocity_loss, val_encoder_penalty)
        elif last_fair_metrics is not None:
            fair_train_loss, fair_train_velocity_loss, fair_train_encoder_penalty, val_loss, val_velocity_loss, val_encoder_penalty = last_fair_metrics
        else:
            raise RuntimeError("No fair evaluation is available for this epoch")
        # Step once after the epoch's optimizer updates; checkpoints store next-epoch rates.
        if lr_scheduler is not None:
            lr_scheduler.step()
        elapsed = elapsed_offset + (time.perf_counter() - start)
        history.append({"epoch": epoch, "step": global_step, "train_total_loss": train_loss, "val_total_loss": val_loss, "train_velocity_mse": train_velocity_loss, "val_velocity_mse": val_velocity_loss, "train_encoder_penalty": train_encoder_penalty, "val_encoder_penalty": val_encoder_penalty, "fair_train_total_loss": fair_train_loss, "fair_train_velocity_mse": fair_train_velocity_loss, "fair_train_encoder_penalty": fair_train_encoder_penalty, "fair_val_total_loss": val_loss, "fair_val_velocity_mse": val_velocity_loss, "fair_val_encoder_penalty": val_encoder_penalty, "fair_evaluated": fair_evaluated, "sigma_z": sigma_z, "elapsed_seconds": elapsed})
        history[-1].update({
            "learning_rate": epoch_learning_rates["velocity"],
            "encoder_learning_rate": epoch_learning_rates.get("encoder"),
            "learning_rates_next_epoch": learning_rates(optimizer),
        })
        print(f"[lr] epoch={epoch} used={epoch_learning_rates} next={learning_rates(optimizer)}", flush=True)
        with timings.measure("history.write"):
            write_history(history, output_dir / "history.json")
        evaluation_note = "fresh" if fair_evaluated else "cached"
        print(f"Epoch {epoch}/{start_epoch + args.epochs} | train_total={train_loss:.6f} | val_total_mc={val_loss:.6f} ({evaluation_note}) | train_total_mc={fair_train_loss:.6f} | draws={args.mc_eval_samples} | train_velocity={train_velocity_loss:.6f} | val_velocity_mc={val_velocity_loss:.6f} | train_encoder={train_encoder_penalty:.6f} | val_encoder_mc={val_encoder_penalty:.6f} | sigma_z={sigma_z:.4f} | elapsed={format_duration(elapsed)}", flush=True)
        if fair_evaluated and val_loss < best_val - args.min_delta:
            best_val = val_loss
            stale_epochs = 0
            save_checkpoint(output_dir / "best.pt", "lowest_validation_total", best_val)
        elif fair_evaluated:
            stale_epochs += 1
        # Within the globally lowest scheduler value, select the model with the
        # smallest validation total loss. sigma_z remains identical between
        # scheduler updates, so this evaluates every epoch in that interval.
        if fair_evaluated and sigma_z < lowest_sigma - 1e-12:
            lowest_sigma, lowest_sigma_val = sigma_z, val_loss
            save_checkpoint(output_dir / "lowest_sigma.pt", "lowest_sigma_then_validation_total", val_loss)
            print(f"[checkpoint] lowest_sigma.pt reset | sigma_z={lowest_sigma:.4f} | val_total={lowest_sigma_val:.6f}", flush=True)
        elif fair_evaluated and abs(sigma_z - lowest_sigma) <= 1e-12 and val_loss < lowest_sigma_val:
            lowest_sigma_val = val_loss
            save_checkpoint(output_dir / "lowest_sigma.pt", "lowest_sigma_then_validation_total", val_loss)
            print(f"[checkpoint] lowest_sigma.pt improved | sigma_z={lowest_sigma:.4f} | val_total={lowest_sigma_val:.6f}", flush=True)
        timings.report(output_dir / "timings.jsonl", epoch)
        if args.stop_on_sigma_plateau and sigma_plateau_reached:
            print(f"[sigma-plateau] no scheduler improvement of at least {args.sigma_plateau_relative_threshold:.3%} for {sigma_plateau_streak} updates; stopping at epoch {epoch}", flush=True)
            break
        if stale_epochs >= args.patience:
            print(f"[early-stop] patience={args.patience} reached; using best.pt", flush=True)
            break
    write_history(history, output_dir / "history.json")
    save_loss_curve(history, output_dir / "loss_curve.png")
    save_fair_evaluation_curve(history, output_dir / "fair_evaluation_curve.png")
    save_component_loss_curve(history, output_dir / "component_loss_curve.png")
    save_learning_rate_curve(history, output_dir / "learning_rate_curve.png")
    print(f"Training complete | best_val_fm_mse={best_val:.6f} | lowest_sigma_z={lowest_sigma:.4f} | lowest_sigma_val_total={lowest_sigma_val:.6f}")
    if args.inference_next:
        inference_script = SOURCE_PROJECT_DIR / "scripts/infer_cnn_afm_mlp.py"
        checkpoint_path = output_dir / "lowest_sigma.pt"
        inference_dir = output_dir / "heavy_rain_inference_lowest_sigma"
        command = [
            sys.executable,
            str(inference_script),
            "--checkpoint",
            str(checkpoint_path),
            "--arrays-dir", str(arrays_dir),
            "--output-dir",
            str(inference_dir),
            "--samples",
            "1000",
            "--sampler", args.sampler,
            "--steps", str(args.steps),
            "--sample-batch-size",
            "128",
            "--heavy-rain-threshold",
            "30",
        ]
        print(f"[inference] starting lowest_sigma: {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
