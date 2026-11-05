#!/usr/bin/env python3
"""Generate AFM ensembles for all 2022 test dates and evaluate probabilistic scores."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.UNet import NoSkipCNN, RainDataset
from model.UNet_wrf_regridded import GroupedUNetWRFRegridded, RegriddedRainDataset, UNetWRFRegridded
from model.VelocityMLP import VelocityMLP
from model.VelocityCNN import VelocityCNN
from model.InitialField import InitialField
from train_Unet import cwa_rainfall_colormap
from train_cnn_afm_mlp import cnn_base, velocity_on_grid, velocity_prediction


def fields(vectors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = np.full((len(vectors), *mask.shape), np.nan, dtype=np.float32)
    output[:, mask] = vectors
    return output


def log_rainfall_to_mm_day(values: np.ndarray, offset: float) -> np.ndarray:
    """Invert r = log(offset + rainfall) and keep rainfall non-negative."""
    return np.maximum(np.exp(values) - offset, 0.0).astype(np.float32)


def select_split_indices(dates, target, split, date_selection="all", heavy_rain_threshold=30.0):
    """Select the whole split, including dry days, unless heavy filtering is explicit."""
    bounds = {
        "train": ("1980-01-01", "2020-12-31"),
        "validation": ("2021-01-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-12-31"),
    }
    if split not in bounds or date_selection not in ("all", "heavy"):
        raise ValueError("Unknown inference split or date selection")
    start, end = (np.datetime64(value) for value in bounds[split])
    indices = np.flatnonzero((dates >= start) & (dates <= end))
    if date_selection == "heavy":
        indices = indices[np.max(target[indices], axis=1) > heavy_rain_threshold]
    return indices


@torch.no_grad()
def flow_samples(encoder: NoSkipCNN, velocity: torch.nn.Module, velocity_model: str, wrf: Tensor, mask: Tensor, samples: int, steps: int, noise_std: float, chunk: int, sampler: str = "euler") -> np.ndarray:
    if sampler not in ("euler", "rk4") or min(samples, steps, chunk) < 1:
        raise ValueError("Unknown sampler or non-positive samples/steps/chunk")
    base = encoder(wrf)
    if velocity_model == "cnn":
        base = torch.where(mask, base, 0.0)
    else:
        base = base[:, 0][:, mask]
    generated: list[np.ndarray] = []
    for start in range(0, samples, chunk):
        size = min(chunk, samples - start)
        state = base.expand(size, *base.shape[1:]) + noise_std * torch.randn((size, *base.shape[1:]), device=base.device)
        if velocity_model == "cnn":
            state = torch.where(mask, state, 0.0)
        dt = 1.0 / steps
        def derivative(value: Tensor, flow_time: float) -> Tensor:
            time = torch.full((size, 1), flow_time, device=value.device)
            if velocity_model == "cnn":
                value = torch.where(mask, value, 0.0)
                return torch.where(mask, velocity_on_grid(velocity, value, time, mask, wrf.expand(size, -1, -1, -1)), 0.0)
            return velocity_prediction(velocity, velocity_model, value, time, mask, wrf.expand(size, -1, -1, -1))

        for step in range(steps):
            t = step / steps
            k1 = derivative(state, t)
            if sampler == "euler":
                state = state + dt * k1
            else:
                k2 = derivative(state + dt * k1 / 2, t + dt / 2)
                k3 = derivative(state + dt * k2 / 2, t + dt / 2)
                k4 = derivative(state + dt * k3, t + dt)
                state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if velocity_model == "cnn":
            state = state[:, 0][:, mask]
        generated.append(state.float().cpu().numpy())
    return np.concatenate(generated, axis=0)


# Preserve the old helper API for external callers.
euler_samples = flow_samples


def save_distribution_plot(wrf_rain: np.ndarray, valid_mask: np.ndarray, target: np.ndarray, mean: np.ndarray, std: np.ndarray, encoder_base: np.ndarray, sample_predictors: np.ndarray, member_mse: np.ndarray, lat: np.ndarray, lon: np.ndarray, date: str, path: Path, initial_label: str = "Encoder output (no noise)") -> None:
    """Render spatial fields and the ensemble-member spatial-MSE distribution."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    cmap, norm, boundaries = cwa_rainfall_colormap()
    std_cmap = LinearSegmentedColormap.from_list(
        "ensemble_standard_deviation",
        (
            (0.00, "#ffffff"),
            (0.05, "#f2f8ff"),
            (0.12, "#dceeff"),
            (0.25, "#b7d9f2"),
            (0.50, "#6baed6"),
            (0.75, "#2171b5"),
            (1.00, "#08306b"),
        ),
    )
    std_cmap.set_over("#08306b")
    std_norm = Normalize(vmin=0.0, vmax=20.0)
    projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(24, 20), constrained_layout=True)
    grid = fig.add_gridspec(3, 5, height_ratios=(1.0, 1.0, 1.0), hspace=0.16)
    map_axes = [fig.add_subplot(grid[row, column], projection=projection) for row in range(2) for column in range(5)]
    std_axis = fig.add_subplot(grid[2, 0], projection=projection)
    histogram_axis = fig.add_subplot(grid[2, 1:3])
    rainfall_colorbar_anchor = fig.add_subplot(grid[2, 3:5])
    rainfall_colorbar_anchor.set_axis_off()
    wrf_masked = np.where(valid_mask, wrf_rain, np.nan)
    wrf_masked_mse = float(np.nanmean((wrf_rain[valid_mask] - target[valid_mask]) ** 2))
    encoder_mse = float(np.nanmean((encoder_base[valid_mask] - target[valid_mask]) ** 2))
    panels = (
        (target, "TCCIP true", cmap, norm, None, True, None),
        (wrf_masked, r"WRF on TCCIP grid $\odot M$", cmap, norm, None, True, wrf_masked_mse),
        (wrf_rain, "WRF on TCCIP grid", cmap, norm, None, True, None),
        (sample_predictors[0], "Sample predictor 1", cmap, norm, None, True, float(member_mse[0])),
        (sample_predictors[1], "Sample predictor 2", cmap, norm, None, True, float(member_mse[1])),
        (encoder_base, initial_label, cmap, norm, None, True, encoder_mse),
        (mean, "Ensemble mean", cmap, norm, None, True, None),
        (sample_predictors[4], "Sample predictor 5", cmap, norm, None, True, float(member_mse[4])),
        (sample_predictors[2], "Sample predictor 3", cmap, norm, None, True, float(member_mse[2])),
        (sample_predictors[3], "Sample predictor 4", cmap, norm, None, True, float(member_mse[3])),
        (std, "Ensemble standard deviation", std_cmap, std_norm, None, False, None),
    )
    rain_image = std_image = None
    all_map_axes = map_axes + [std_axis]
    for axis, (field, title, panel_cmap, panel_norm, vmax, is_rainfall, panel_mse) in zip(all_map_axes, panels):
        image = axis.pcolormesh(lon, lat, field, shading="auto", cmap=panel_cmap, norm=panel_norm, vmin=None if panel_norm else 0.0, vmax=vmax, transform=projection)
        axis.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())], crs=projection)
        axis.coastlines(resolution="10m", linewidth=0.8)
        axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.45, edgecolor="0.3")
        axis.set_title(title, fontsize=23, pad=12)
        axis.tick_params(labelsize=13)
        if panel_mse is not None:
            axis.text(0.03, 0.97, f"MSE = {panel_mse:.1f}", transform=axis.transAxes, ha="left", va="top", fontsize=11, bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "0.35", "alpha": 0.9})
        if is_rainfall:
            rain_image = image
        else:
            std_image = image
    std_colorbar_axis = inset_axes(rainfall_colorbar_anchor, width="90%", height="10%", loc="upper center", borderpad=2.2)
    rain_colorbar_axis = inset_axes(rainfall_colorbar_anchor, width="90%", height="10%", loc="lower center", borderpad=2.2)
    rain_colorbar = fig.colorbar(rain_image, cax=rain_colorbar_axis, orientation="horizontal", label="Rainfall (mm day-1)", extend="max")
    rain_colorbar.set_ticks(boundaries)
    rain_colorbar.set_ticklabels([str(int(value)) for value in boundaries[:-1]] + ["300+"])
    rain_colorbar.ax.tick_params(labelsize=13)
    rain_colorbar.set_label("Rainfall (mm day-1)", fontsize=16)
    std_colorbar = fig.colorbar(std_image, cax=std_colorbar_axis, orientation="horizontal", label="Standard deviation (mm day-1)", extend="max")
    std_colorbar.ax.tick_params(labelsize=13)
    std_colorbar.set_label("Standard deviation (mm day-1)", fontsize=16)
    median_mse = float(np.median(member_mse))
    histogram_axis.hist(member_mse, bins=40, color="#8ecae6", edgecolor="white", linewidth=0.45)
    histogram_axis.axvline(median_mse, color="#c62828", linestyle="--", linewidth=2.5, label=f"Median = {median_mse:.2f}")
    histogram_axis.axvline(wrf_masked_mse, color="#16803c", linestyle="--", linewidth=2.5, label=rf"WRF $\odot M$ MSE = {wrf_masked_mse:.2f}")
    histogram_axis.axvline(encoder_mse, color="#7b1fa2", linestyle="--", linewidth=2.5, label=f"Initial mean MSE = {encoder_mse:.2f}")
    histogram_axis.set(xlabel="Spatial MSE (mm day-1)^2", ylabel="Ensemble members", title="Ensemble-member spatial MSE distribution")
    histogram_axis.tick_params(labelsize=13)
    histogram_axis.xaxis.label.set_size(16)
    histogram_axis.yaxis.label.set_size(16)
    histogram_axis.title.set_size(23)
    histogram_axis.grid(axis="y", alpha=0.25)
    histogram_axis.legend(fontsize=14)
    fig.suptitle(f"AFM ensemble distribution: {date}", fontsize=30)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_daily_calibration(daily_coverage: np.ndarray, levels: np.ndarray, dates: list[str], plots_dir: Path, data_dir: Path, subset_label: str) -> None:
    """Plot one spatial calibration curve per date plus the across-date interval."""
    lower, median, upper = np.quantile(daily_coverage, [0.05, 0.5, 0.95], axis=0)
    np.savez(
        data_dir / "calibration.npz",
        nominal=levels,
        daily_coverage=daily_coverage,
        dates=np.asarray(dates),
        lower_05=lower,
        median=median,
        upper_95=upper,
    )
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="ideal calibration")
    ax.plot(levels, daily_coverage.T, color="tab:blue", alpha=0.08, linewidth=0.65, zorder=1)
    ax.fill_between(levels, lower, upper, color="tab:blue", alpha=0.25, label="daily 5%-95% interval", zorder=2)
    ax.plot(levels, median, color="tab:blue", linewidth=2.0, label="daily median", zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Nominal central-interval coverage", ylabel="Empirical spatial coverage", title=f"Calibration by date: {subset_label} ({len(dates)} days)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(plots_dir / "calibration_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--steps", "--euler-steps", dest="steps", type=int, default=32)
    parser.add_argument("--sampler", type=str.lower, choices=("euler", "rk4"), default="euler")
    parser.add_argument("--sample-batch-size", type=int, default=128)
    parser.add_argument("--date-selection", choices=("all", "heavy"), default="all", help="Default: every date in the split, including dry days. Use heavy to apply the rainfall threshold.")
    parser.add_argument("--heavy-rain-threshold", type=float, default=30.0, help="Only applied with --date-selection heavy.")
    parser.add_argument("--max-dates", type=int, default=0, help="Limit selected dates for a smoke test; 0 processes all dates.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test", help="Date split: train=1980-2020, validation=2021, test=2022.")
    parser.add_argument("--random-dates", type=int, default=0, help="Randomly select this many eligible dates after thresholding; 0 retains all eligible dates.")
    parser.add_argument("--dates", nargs="+", help="Explicit YYYY-MM-DD dates to infer after split/date selection.")
    parser.add_argument("--seed", type=int, default=42, help="Random-date selection seed.")
    parser.add_argument("--exclude-output-dates", action="store_true", help="Exclude dates that already have a directory in --output-dir before random sampling.")
    parser.add_argument("--output-dir", type=Path, help="Directory for inference products; defaults to checkpoint parent/heavy_rain_inference_2022.")
    parser.add_argument("--evaluate-criteria", action=argparse.BooleanOptionalAction, default=True, help="After inference, calculate marginal CRPS maps and AFM-versus-raw-WRF MSE, energy, and variogram criteria.")
    parser.add_argument("--criteria-degree-cutoff", type=float, default=0.25, help="Direct lat/lon cutoff used by the variogram-score evaluator.")
    parser.add_argument("--criteria-variogram-power", type=float, default=0.5)
    parser.add_argument("--criteria-energy-pairs", type=int, default=50_000, help="Random ensemble-member pairs per date for energy-score evaluation.")
    parser.add_argument("--criteria-crps-vmax", type=float, help="Optional shared maximum for CRPS map color scales (mm/day).")
    args = parser.parse_args()
    if min(args.steps, args.samples, args.sample_batch_size) < 1:
        parser.error("steps, samples and sample-batch-size must be positive")
    if args.samples < 5:
        parser.error("--samples must be at least 5 because the distribution plot displays five sample predictors")
    if args.criteria_crps_vmax is not None and (not np.isfinite(args.criteria_crps_vmax) or args.criteria_crps_vmax <= 0):
        parser.error("--criteria-crps-vmax must be finite and positive")
    arrays_dir, checkpoint_path = args.arrays_dir.resolve(), args.checkpoint.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else checkpoint_path.parent / "heavy_rain_inference_2022"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    data_dir = output_dir / "inference_data"
    plots_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    log_rainfall = checkpoint.get("rain_transform") == "log(0.1+x)"
    log_offset = float(checkpoint.get("rain_log_offset", 0.1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_model = checkpoint.get("encoder_model", "raw")
    initial = checkpoint.get("initial", "wrf_encoder")
    wrf_rain_transform = checkpoint.get("wrf_rain_transform", "standard")
    if initial != "wrf_encoder":
        encoder = InitialField(**checkpoint["initial_config"]).to(device)
    elif encoder_model == "wrf_regridded_grouped":
        encoder = GroupedUNetWRFRegridded(**checkpoint["cnn_config"]).to(device)
    elif encoder_model == "wrf_regridded":
        encoder = UNetWRFRegridded(**checkpoint["cnn_config"]).to(device)
    else:
        encoder = NoSkipCNN(**checkpoint["cnn_config"]).to(device)
    if initial == "wrf_encoder":
        encoder.load_state_dict(checkpoint["encoder_state"])
    velocity_model = checkpoint.get("velocity_model", "mlp")
    velocity = (VelocityMLP(**checkpoint["velocity_config"]) if velocity_model == "mlp" else VelocityCNN(**checkpoint["velocity_config"])).to(device)
    velocity.load_state_dict(checkpoint["velocity_state"])
    encoder.eval(); velocity.eval()
    mask_np = np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)
    mask = torch.from_numpy(mask_np).to(device)
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    target_all = np.load(arrays_dir / "tccip_005_vector.npy", mmap_mode="r")
    wrf_rain_all = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")
    selected = select_split_indices(dates, target_all, args.split,
                                    args.date_selection, args.heavy_rain_threshold)
    if args.dates:
        requested_dates = set(args.dates)
        selected = np.asarray(
            [index for index in selected if np.datetime_as_string(dates[index], unit="D") in requested_dates],
            dtype=np.int64,
        )
    if args.exclude_output_dates:
        existing_dates = {path.name for path in data_dir.glob("20??-??-??") if path.is_dir()}
        selected = np.asarray([index for index in selected if np.datetime_as_string(dates[index], unit="D") not in existing_dates], dtype=np.int64)
    if args.random_dates:
        if args.random_dates > len(selected):
            raise ValueError(f"Requested {args.random_dates} random dates, but only {len(selected)} dates are eligible.")
        selected = np.sort(np.random.default_rng(args.seed).choice(selected, size=args.random_dates, replace=False))
    if args.max_dates:
        selected = selected[:args.max_dates]
    if not len(selected):
        raise ValueError("No dates matched the requested split and date selection.")
    if encoder_model in ("wrf_regridded", "wrf_regridded_grouped"):
        if "wrf_normalization" in checkpoint:
            stats = {key: np.asarray(value, dtype=np.float32) for key, value in checkpoint["wrf_normalization"].items()}
        else:
            stats = np.load(checkpoint_path.parent / "wrf_regridded_normalization.npz")
        use_preprocessed = encoder_model == "wrf_regridded_grouped" and bool(checkpoint.get("training_args", {}).get("use_preprocessed_wrf", False))
        if use_preprocessed:
            prepared_stats = np.load(arrays_dir / "wrf_35ch_xesmf_bilinear_zero_normalized_stats.npz")
            if any(not np.array_equal(stats[key], prepared_stats[key]) for key in ("mean", "std")):
                raise ValueError("Preprocessed WRF normalization differs from checkpoint")
        dataset = RegriddedRainDataset(str(arrays_dir), selected, stats["mean"], stats["std"], grouped_na_masks=encoder_model == "wrf_regridded_grouped", preprocessed=use_preprocessed, rain_transform=wrf_rain_transform)
    else:
        stats = np.load(arrays_dir / "wrf_21ch_zero_normalized_stats.npz")
        dataset = RainDataset(arrays_dir, selected, stats["mean"], stats["std"], "zero", rain_transform=wrf_rain_transform)
    lat, lon = np.load(arrays_dir / "tccip_005_lat.npy"), np.load(arrays_dir / "tccip_005_lon.npy")
    noise_std = float(checkpoint.get("base_noise_std", 0.0))
    if noise_std <= 0.0:
        raise ValueError("Checkpoint has base_noise_std=0; it cannot produce a stochastic ensemble. Retrain with --base-noise-std.")
    # Dense nominal coverages make departures from the ideal calibration line visible.
    levels = np.arange(0.01, 1.0, 0.01)
    daily_coverage: list[np.ndarray] = []
    calibration_dates: list[str] = []
    exclusion_label = ", excluding existing dates" if args.exclude_output_dates else ""
    selection_label = "all dates" if args.date_selection == "all" else f"threshold>{args.heavy_rain_threshold:g}"
    subset_label = f"{args.split}, {selection_label}{exclusion_label}"
    if args.random_dates:
        subset_label += f", seed={args.seed}"
    print(f"[setup] initial={initial} velocity_condition={checkpoint.get('velocity_condition', 'none')} encoder_model={encoder_model} velocity_model={velocity_model} dates={len(dataset)} ({subset_label}) samples={args.samples} steps={args.steps} noise_std={noise_std} log_rainfall={log_rainfall}", flush=True)
    for item in range(len(dataset)):
        wrf, target = dataset[item]
        samples = flow_samples(encoder, velocity, velocity_model, wrf.unsqueeze(0).to(device, dtype=torch.float32), mask, args.samples, args.steps, noise_std, args.sample_batch_size, args.sampler)
        samples = log_rainfall_to_mm_day(samples, log_offset) if log_rainfall else np.maximum(samples, 0.0)
        target_np = target.numpy()
        date = np.datetime_as_string(dates[selected[item]], unit="D")
        day_dir = data_dir / date; day_dir.mkdir(exist_ok=True)
        np.save(day_dir / "prediction_samples_valid.npy", samples)
        np.save(day_dir / "target_valid.npy", target_np)
        mean, std = samples.mean(axis=0), samples.std(axis=0)
        np.save(day_dir / "mean_valid.npy", mean); np.save(day_dir / "std_valid.npy", std)
        encoder_base = cnn_base(encoder, wrf.unsqueeze(0).to(device, dtype=torch.float32), mask, fixed=True)[0].float().cpu().numpy()
        encoder_base = log_rainfall_to_mm_day(encoder_base, log_offset) if log_rainfall else np.maximum(encoder_base, 0.0)
        np.save(day_dir / "initial_mean_valid.npy", encoder_base)
        np.save(day_dir / "encoder_base_valid.npy", encoder_base)  # Legacy output name.
        target_map, mean_map, std_map, encoder_base_map = fields(target_np[None], mask_np)[0], fields(mean[None], mask_np)[0], fields(std[None], mask_np)[0], fields(encoder_base[None], mask_np)[0]
        sample_maps = fields(samples[:5], mask_np)
        member_mse = np.mean((samples - target_np[None]) ** 2, axis=1)
        save_distribution_plot(wrf_rain_all[selected[item]], mask_np, target_map, mean_map, std_map, encoder_base_map, sample_maps, member_mse, lat, lon, date, plots_dir / f"{date}.png", initial_label={"wrf": "WRF initial mean (no noise)", "noise": "Zero initial mean (log scale)", "wrf_encoder": "Encoder output (no noise)"}[initial])
        probabilities = np.stack(((1.0 - levels) / 2.0, (1.0 + levels) / 2.0))
        lower, upper = np.quantile(samples, probabilities, axis=0)
        coverage = np.mean((target_np[None] >= lower) & (target_np[None] <= upper), axis=1)
        daily_coverage.append(coverage)
        calibration_dates.append(date)
        print(f"[inference] {item + 1}/{len(dataset)} {date}", flush=True)
    save_daily_calibration(np.stack(daily_coverage), levels, calibration_dates, plots_dir, data_dir, subset_label)
    (data_dir / "metadata.json").write_text(json.dumps({"wrf_rain_transform": wrf_rain_transform, "initial": initial, "velocity_condition": checkpoint.get("velocity_condition", "none"), "samples": args.samples, "sampler": args.sampler, "steps": args.steps, "nfe": args.steps * (4 if args.sampler == "rk4" else 1), "euler_steps": args.steps if args.sampler == "euler" else None, "split": args.split, "date_selection": args.date_selection, "random_dates": args.random_dates, "seed": args.seed, "heavy_rain_threshold": args.heavy_rain_threshold if args.date_selection == "heavy" else None, "rain_transform": checkpoint.get("rain_transform", "identity"), "dates": [np.datetime_as_string(dates[i], unit="D") for i in selected]}, indent=2), encoding="utf-8")
    if args.evaluate_criteria:
        evaluator = Path(__file__).with_name("evaluate_afm_ensemble_criteria.py")
        command = [
            sys.executable,
            str(evaluator),
            "--inference-dir", str(output_dir),
            "--arrays-dir", str(arrays_dir),
            "--split", args.split,
            "--degree-cutoff", str(args.criteria_degree_cutoff),
            "--variogram-power", str(args.criteria_variogram_power),
            "--energy-pairs", str(args.criteria_energy_pairs),
        ]
        if args.criteria_crps_vmax is not None:
            command.extend(("--crps-vmax", str(args.criteria_crps_vmax)))
        print(f"[evaluation] starting AFM-versus-WRF criteria: {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)
    print(f"[done] {output_dir}", flush=True)


if __name__ == "__main__":
    main()
