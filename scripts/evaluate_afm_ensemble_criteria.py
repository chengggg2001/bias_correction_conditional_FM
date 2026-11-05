#!/usr/bin/env python3
"""Evaluate cached AFM ensembles with marginal CRPS maps and spatial scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ensemble_crps import marginal_crps, save_crps_products


def locate_day_directories(inference_dir: Path) -> list[Path]:
    """Support both legacy DATE/ and current inference_data/DATE/ layouts."""
    current_root = inference_dir / "inference_data"
    roots = (current_root, inference_dir) if current_root.is_dir() else (inference_dir,)
    by_date = {}
    for root in roots:
        for path in root.glob("????-??-??/prediction_samples_valid.npy"):
            by_date.setdefault(path.parent.name, path.parent)
    return [by_date[date] for date in sorted(by_date)]


def build_pairs(mask: np.ndarray, lat: np.ndarray, lon: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create all distinct valid-grid pairs within an angular coordinate cutoff."""
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    points = np.column_stack((lat_grid[mask], lon_grid[mask])).astype(np.float64)
    delta = points[:, None, :] - points[None, :, :]
    distance = np.sqrt(np.square(delta).sum(axis=-1))
    first, second = np.triu_indices(len(points), k=1)
    # Include pairs exactly on the angular cutoff despite floating-point grid noise.
    selected = distance[first, second] <= cutoff + 1e-9
    pairs = np.column_stack((first[selected], second[selected])).astype(np.int32)
    pair_distance = distance[first[selected], second[selected]].astype(np.float64)
    if not len(pairs):
        raise ValueError(f"No valid-grid pairs found for --degree-cutoff={cutoff}")
    inverse_distance = 1.0 / pair_distance
    weights = inverse_distance / inverse_distance.sum()
    return pairs, pair_distance, weights.astype(np.float64)


def energy_score(samples: np.ndarray, target: np.ndarray, pair_count: int, rng: np.random.Generator) -> float:
    """Estimate RMS-scaled energy score using all samples and random ordered pairs."""
    sample_error = np.sqrt(np.mean(np.square(samples - target[None, :]), axis=1))
    first = rng.integers(0, len(samples), size=pair_count)
    # This produces an independent uniform draw among all ordered distinct pairs.
    second = (first + rng.integers(1, len(samples), size=pair_count)) % len(samples)
    member_distance = np.sqrt(np.mean(np.square(samples[first] - samples[second]), axis=1))
    return float(sample_error.mean() - 0.5 * member_distance.mean())


def occurrence_energy_score(samples: np.ndarray, target: np.ndarray, threshold: float, pair_count: int, rng: np.random.Generator) -> float:
    """Energy score after mapping rainfall to a binary occurrence field."""
    binary_samples = (samples > threshold).astype(np.float32)
    binary_target = (target > threshold).astype(np.float32)
    return energy_score(binary_samples, binary_target, pair_count, rng)


def variogram_score(
    samples: np.ndarray,
    target: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray,
    power: float,
    pair_chunk_size: int,
) -> float:
    """Finite-ensemble-corrected weighted variogram score, processed by pair chunk."""
    total = 0.0
    member_count = len(samples)
    for start in range(0, len(pairs), pair_chunk_size):
        stop = min(start + pair_chunk_size, len(pairs))
        chunk = pairs[start:stop]
        simulated_difference = np.abs(samples[:, chunk[:, 0]] - samples[:, chunk[:, 1]]) ** power
        observed_difference = np.abs(target[chunk[:, 0]] - target[chunk[:, 1]]) ** power
        mean_difference = simulated_difference.mean(axis=0)
        sample_variance = simulated_difference.var(axis=0, ddof=1)
        corrected_error = np.square(observed_difference - mean_difference) - sample_variance / member_count
        total += float(np.dot(weights[start:stop], corrected_error))
    return total


def deterministic_variogram_score(forecast: np.ndarray, target: np.ndarray, pairs: np.ndarray, weights: np.ndarray, power: float) -> float:
    """Variogram score for a deterministic forecast, whose ensemble variance is zero."""
    observed_difference = np.abs(target[pairs[:, 0]] - target[pairs[:, 1]]) ** power
    forecast_difference = np.abs(forecast[pairs[:, 0]] - forecast[pairs[:, 1]]) ** power
    return float(np.dot(weights, np.square(observed_difference - forecast_difference)))


def save_distribution_plot(rows: list[dict[str, float | str]], output_path: Path) -> None:
    """Plot test-date distributions and their ES/VS relationship."""
    median_mse = np.asarray([float(row["member_mse_median"]) for row in rows])
    energy = np.asarray([float(row["energy_score"]) for row in rows])
    variogram = np.asarray([float(row["variogram_score"]) for row in rows])
    occurrence_energy = np.asarray([float(row["occurrence_energy_score"]) for row in rows])
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), constrained_layout=True)
    panels = (
        (axes[0, 0], median_mse, "Median member spatial MSE", r"MSE (mm day$^{-1}$)$^2$", "#4c78a8"),
        (axes[0, 1], energy, "Energy score", "RMS energy score (mm day-1)", "#f58518"),
        (axes[1, 0], variogram, "Variogram score", "Corrected variogram score", "#54a24b"),
        (axes[1, 1], occurrence_energy, "Occurrence energy score", "Binary occurrence energy score", "#b279a2"),
        (axes[1, 2], np.asarray([float(row["crps_spatial_mean"]) for row in rows]),
         "Spatial mean marginal CRPS", "CRPS (mm/day)", "#e45756"),
    )
    for axis, values, title, xlabel, color in panels:
        axis.hist(values, bins="auto", color=color, edgecolor="white", alpha=0.9)
        axis.axvline(np.mean(values), color="black", linestyle="--", linewidth=1.5, label=f"mean = {np.mean(values):.4g}")
        axis.set(title=title, xlabel=xlabel, ylabel="Test dates")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    scatter = axes[0, 2].scatter(energy, variogram, c=median_mse, cmap="viridis", s=38, edgecolor="white", linewidth=0.35)
    axes[0, 2].set(title="Energy score vs. variogram score", xlabel="Energy score", ylabel="Variogram score")
    axes[0, 2].grid(alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=axes[0, 2])
    colorbar.set_label(r"Median member MSE (mm day$^{-1}$)$^2$")
    fig.suptitle(f"AFM ensemble evaluation across {len(rows)} test dates", fontsize=17)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_daily_bar_plot(rows: list[dict[str, float | str]], output_path: Path) -> None:
    """Render one chronological bar per evaluated test date for each criterion."""
    dates = [str(row["date"]) for row in rows]
    positions = np.arange(len(rows))
    tick_step = max(1, int(np.ceil(len(rows) / 12)))
    tick_positions = positions[::tick_step]
    tick_labels = [dates[index] for index in tick_positions]
    panels = (
        ("member_mse_median", "Median member spatial MSE", r"MSE (mm day$^{-1}$)$^2$", "#4c78a8"),
        ("energy_score", "Energy score", "RMS energy score (mm day-1)", "#f58518"),
        ("variogram_score", "Variogram score", "Corrected variogram score", "#54a24b"),
        ("occurrence_energy_score", "Occurrence energy score", "Binary occurrence energy score", "#b279a2"),
        ("crps_spatial_mean", "Spatial mean marginal CRPS", "CRPS (mm/day)", "#e45756"),
    )
    fig, axes = plt.subplots(len(panels), 1, figsize=(20, 20), sharex=True, constrained_layout=True)
    for axis, (key, title, ylabel, color) in zip(axes, panels):
        values = [float(row[key]) for row in rows]
        axis.bar(positions, values, width=0.9, color=color, linewidth=0)
        axis.axhline(float(np.mean(values)), color="black", linestyle="--", linewidth=1.2, label=f"mean = {np.mean(values):.4g}")
        axis.set(title=title, ylabel=ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    axes[-1].set(xlabel="Test date", xticks=tick_positions, xticklabels=tick_labels)
    axes[-1].tick_params(axis="x", labelrotation=35, labelsize=9)
    fig.suptitle(f"Daily AFM evaluation criteria ({len(rows)} test dates)", fontsize=17)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_afm_vs_wrf_bar_plot(rows: list[dict[str, float | str]], output_path: Path) -> None:
    """Draw paired AFM/WRF criterion bars in chronological test-date order."""
    dates = [str(row["date"]) for row in rows]
    positions = np.arange(len(rows))
    tick_step = max(1, int(np.ceil(len(rows) / 12)))
    tick_positions = positions[::tick_step]
    tick_labels = [dates[index] for index in tick_positions]
    panels = (
        ("member_mse_median", "wrf_mse", "Spatial MSE: AFM median member vs. raw WRF", r"MSE (mm day$^{-1}$)$^2$"),
        ("variogram_score", "wrf_variogram_score", "Variogram score: AFM ensemble vs. raw WRF", "Variogram score"),
        ("energy_score", "wrf_energy_score", "Energy score: AFM ensemble vs. raw WRF", "RMS energy score (mm day-1)"),
        ("occurrence_energy_score", "wrf_occurrence_energy_score", "Occurrence energy score: AFM ensemble vs. raw WRF", "Binary occurrence energy score"),
        ("crps_spatial_mean", "wrf_crps_spatial_mean", "Marginal CRPS: AFM ensemble vs. raw WRF", "Spatial mean CRPS (mm/day)"),
    )
    fig = plt.figure(figsize=(26, 20), constrained_layout=True)
    grid = fig.add_gridspec(len(panels), 2, width_ratios=(5.0, 1.15))
    bar_axes = [fig.add_subplot(grid[row, 0]) for row in range(len(panels))]
    density_axes = [fig.add_subplot(grid[row, 1], sharey=bar_axes[row]) for row in range(len(panels))]
    for axis, density_axis, (afm_key, wrf_key, title, ylabel) in zip(bar_axes, density_axes, panels):
        afm_values = np.asarray([float(row[afm_key]) for row in rows])
        wrf_values = np.asarray([float(row[wrf_key]) for row in rows])
        afm_win_rate = float(np.mean(afm_values < wrf_values))
        wrf_win_rate = float(np.mean(wrf_values < afm_values))
        axis.bar(positions - 0.21, afm_values, width=0.42, color="#8ecae6", linewidth=0, label=f"AFM ensemble (wins {afm_win_rate:.1%})")
        axis.bar(positions + 0.21, wrf_values, width=0.42, color="#f6bd8f", linewidth=0, label=f"Raw WRF (wins {wrf_win_rate:.1%})")
        axis.set(title=title, ylabel=ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(ncol=2)
        bin_edges = np.histogram_bin_edges(np.concatenate((afm_values, wrf_values)), bins="fd")
        density_axis.hist(afm_values, bins=bin_edges, density=True, orientation="horizontal", color="#8ecae6", alpha=0.72, label="AFM ensemble")
        density_axis.hist(wrf_values, bins=bin_edges, density=True, orientation="horizontal", color="#f6bd8f", alpha=0.62, label="Raw WRF")
        density_axis.set(title="Density", xlabel="Density")
        density_axis.grid(axis="y", alpha=0.25)
        density_axis.tick_params(axis="y", left=False, labelleft=False)
    bar_axes[-1].set(xlabel="Test date", xticks=tick_positions, xticklabels=tick_labels)
    bar_axes[-1].tick_params(axis="x", labelrotation=35, labelsize=9)
    fig.suptitle(f"AFM ensemble and raw WRF criteria ({len(rows)} test dates)", fontsize=17)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, required=True, help="Inference root containing cached daily ensemble files.")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to INFERENCE_DIR/evaluation_criteria.")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="test", help="Only evaluate cached dates from this split; default is test=2022.")
    parser.add_argument("--degree-cutoff", type=float, default=0.25, help="Direct latitude/longitude Euclidean cutoff for variogram pairs.")
    parser.add_argument("--variogram-power", type=float, default=0.5)
    parser.add_argument("--energy-pairs", type=int, default=50_000, help="Random ordered ensemble pairs per date for the energy-score spread term.")
    parser.add_argument("--occurrence-threshold", type=float, default=0.0, help="Rainfall in mm/day must be above this value to count as occurrence=1.")
    parser.add_argument("--pair-chunk-size", type=int, default=4096)
    parser.add_argument("--max-dates", type=int, default=0, help="Limit chronological cached dates for a smoke test; 0 evaluates all dates.")
    parser.add_argument("--reuse-afm-criteria", action="store_true", help="Reuse existing AFM MSE/ES/VS metrics; always calculate marginal CRPS and its maps.")
    parser.add_argument("--crps-vmax", type=float, help="Fixed CRPS map color maximum in mm/day; default shares the full-range scale across all dates and both methods.")
    parser.add_argument("--seed", type=int, default=20261006)
    args = parser.parse_args(argv)
    if args.degree_cutoff <= 0.0 or args.variogram_power <= 0.0:
        parser.error("--degree-cutoff and --variogram-power must be positive")
    if args.energy_pairs < 1 or args.pair_chunk_size < 1:
        parser.error("--energy-pairs and --pair-chunk-size must be positive")
    if args.crps_vmax is not None and (not np.isfinite(args.crps_vmax) or args.crps_vmax <= 0):
        parser.error("--crps-vmax must be finite and positive")

    inference_dir = args.inference_dir.resolve()
    arrays_dir = args.arrays_dir.resolve()
    output_dir = (args.output_dir or inference_dir / "evaluation_criteria").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    day_dirs = locate_day_directories(inference_dir)
    if args.split != "all":
        bounds = {"train": ("1980-01-01", "2020-12-31"),
                  "validation": ("2021-01-01", "2021-12-31"),
                  "test": ("2022-01-01", "2022-12-31")}
        lower, upper = bounds[args.split]
        day_dirs = [day for day in day_dirs if lower <= day.name <= upper]
    if args.max_dates < 0:
        parser.error("--max-dates must be non-negative")
    if args.max_dates:
        day_dirs = day_dirs[:args.max_dates]
    if not day_dirs:
        raise FileNotFoundError(f"No cached prediction_samples_valid.npy found in {inference_dir}")
    mask = np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)
    lat = np.load(arrays_dir / "tccip_005_lat.npy")
    lon = np.load(arrays_dir / "tccip_005_lon.npy")
    all_dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    date_to_index = {np.datetime_as_string(value, unit="D"): index for index, value in enumerate(all_dates)}
    wrf_rain_all = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")
    pairs, pair_distance, weights = build_pairs(mask, lat, lon, args.degree_cutoff)
    np.savez_compressed(output_dir / "variogram_pairs.npz", pairs=pairs, degree_distance=pair_distance, weights=weights)
    print(f"[pairs] valid_cells={mask.sum()} cutoff={args.degree_cutoff:.3f} pairs={len(pairs):,} power={args.variogram_power:g}", flush=True)

    existing_rows: dict[str, dict[str, str]] = {}
    existing_csv = output_dir / "daily_criteria.csv"
    if args.reuse_afm_criteria:
        if not existing_csv.is_file():
            raise FileNotFoundError(f"--reuse-afm-criteria requested but no existing file: {existing_csv}")
        with existing_csv.open(newline="", encoding="utf-8") as handle:
            existing_rows = {row["date"]: row for row in csv.DictReader(handle)}
        print(f"[reuse] loaded AFM criteria for {len(existing_rows)} dates from {existing_csv}", flush=True)

    rows: list[dict[str, float | str]] = []
    daily_crps, daily_wrf_crps = [], []
    for number, day_dir in enumerate(day_dirs, start=1):
        target = np.asarray(np.load(day_dir / "target_valid.npy", mmap_mode="r"), dtype=np.float32)
        samples = np.asarray(np.load(day_dir / "prediction_samples_valid.npy", mmap_mode="r"), dtype=np.float32)
        if samples.ndim != 2 or target.ndim != 1 or samples.shape[1] != len(target) or len(target) != int(mask.sum()):
            raise ValueError(f"Unexpected cached ensemble shape in {day_dir}: samples={samples.shape}, target={target.shape}")
        date_index = date_to_index[day_dir.name]
        wrf = np.asarray(wrf_rain_all[date_index][mask], dtype=np.float32)
        has_existing = day_dir.name in existing_rows
        reuse_existing = has_existing and "occurrence_energy_score" in existing_rows[day_dir.name]
        if has_existing:
            row = {key: (value if key == "date" else float(value)) for key, value in existing_rows[day_dir.name].items()}
        if not has_existing:
            member_mse = np.mean(np.square(samples - target[None, :]), axis=1)
            rng = np.random.default_rng(args.seed + number)
            row = {
                "date": day_dir.name,
                "ensemble_size": float(len(samples)),
                "member_mse_median": float(np.median(member_mse)),
                "member_mse_mean": float(member_mse.mean()),
                "energy_score": energy_score(samples, target, args.energy_pairs, rng),
                "occurrence_energy_score": occurrence_energy_score(samples, target, args.occurrence_threshold, args.energy_pairs, rng),
                "variogram_score": variogram_score(samples, target, pairs, weights, args.variogram_power, args.pair_chunk_size),
            }
        elif not reuse_existing:
            row["occurrence_energy_score"] = occurrence_energy_score(samples, target, args.occurrence_threshold, args.energy_pairs, np.random.default_rng(args.seed + number))
        point_crps = marginal_crps(samples, target)
        wrf_point_crps = np.abs(wrf.astype(np.float64) - target.astype(np.float64))
        if not np.isfinite(wrf_point_crps).all():
            raise ValueError(f"Nonfinite raw-WRF rainfall in {day_dir.name}")
        daily_crps.append(point_crps)
        daily_wrf_crps.append(wrf_point_crps)
        row.update({
            "crps_spatial_mean": float(point_crps.mean()),
            "wrf_crps_spatial_mean": float(wrf_point_crps.mean()),
            "wrf_mse": float(np.mean(np.square(wrf - target))),
            "wrf_energy_score": float(np.sqrt(np.mean(np.square(wrf - target)))),
            "wrf_occurrence_energy_score": float(np.sqrt(np.mean(((wrf > args.occurrence_threshold).astype(np.float32) - (target > args.occurrence_threshold).astype(np.float32)) ** 2))),
            "wrf_variogram_score": deterministic_variogram_score(wrf, target, pairs, weights, args.variogram_power),
        })
        rows.append(row)
        action = "reuse" if reuse_existing else ("augment" if has_existing else "evaluate")
        print(f"[{action}] {number}/{len(day_dirs)} {day_dir.name} | crps={float(row['crps_spatial_mean']):.4f} | mse_median={float(row['member_mse_median']):.4f} | es={float(row['energy_score']):.4f} | occurrence_es={float(row['occurrence_energy_score']):.4f} | vs={float(row['variogram_score']):.6g}", flush=True)

    csv_path = output_dir / "daily_criteria.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "test_dates": len(rows),
        "degree_cutoff": args.degree_cutoff,
        "variogram_power": args.variogram_power,
        "variogram_pairs": len(pairs),
        "energy_pairs_per_date": args.energy_pairs,
        "occurrence_threshold_mm_day": args.occurrence_threshold,
        "median_of_daily_member_mse_medians": float(np.median([float(row["member_mse_median"]) for row in rows])),
        "median_daily_energy_score": float(np.median([float(row["energy_score"]) for row in rows])),
        "median_daily_occurrence_energy_score": float(np.median([float(row["occurrence_energy_score"]) for row in rows])),
        "median_daily_variogram_score": float(np.median([float(row["variogram_score"]) for row in rows])),
        "median_daily_wrf_mse": float(np.median([float(row["wrf_mse"]) for row in rows])),
        "median_daily_wrf_energy_score": float(np.median([float(row["wrf_energy_score"]) for row in rows])),
        "median_daily_wrf_occurrence_energy_score": float(np.median([float(row["wrf_occurrence_energy_score"]) for row in rows])),
        "median_daily_wrf_variogram_score": float(np.median([float(row["wrf_variogram_score"]) for row in rows])),
    }
    evaluation_dates = [str(row["date"]) for row in rows]
    expected_test_dates = np.arange("2022-01-01", "2023-01-01", dtype="datetime64[D]").astype(str).tolist()
    summary.update({
        "evaluation_dates": evaluation_dates,
        "evaluation_split": args.split,
        "date_set_sha256": hashlib.sha256("\n".join(evaluation_dates).encode()).hexdigest(),
        "expected_test_dates": len(expected_test_dates),
        "available_test_dates": int(np.count_nonzero((all_dates >= np.datetime64("2022-01-01")) &
                                                      (all_dates <= np.datetime64("2022-12-31")))),
        "complete_test_year": bool(expected_test_dates) and evaluation_dates == expected_test_dates,
        "valid_locations": int(mask.sum()),
        "crps_estimator": "empirical",
        "crps_units": "mm/day",
        "date_weighting": "equal",
        "energy_score_distance": "RMS-scaled Euclidean",
        "energy_score_estimator": "Monte Carlo over distinct ordered member pairs",
        "code_files_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in (Path(__file__).name, "ensemble_crps.py")},
        "mean_daily_crps": float(np.mean([float(row["crps_spatial_mean"]) for row in rows])),
        "mean_daily_wrf_crps": float(np.mean([float(row["wrf_crps_spatial_mean"]) for row in rows])),
    })
    for key in ("energy_score", "occurrence_energy_score", "variogram_score",
                "wrf_energy_score", "wrf_occurrence_energy_score", "wrf_variogram_score"):
        summary[f"mean_daily_{key}"] = float(np.mean([float(row[key]) for row in rows]))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_crps_products(output_dir / "crps", evaluation_dates, daily_crps, daily_wrf_crps,
                       mask, lat, lon, vmax=args.crps_vmax)
    save_distribution_plot(rows, output_dir / "criteria_distribution.png")
    save_daily_bar_plot(rows, output_dir / "daily_criteria_bar.png")
    save_afm_vs_wrf_bar_plot(rows, output_dir / "afm_vs_wrf_daily_criteria_bar.png")
    print(f"[done] {csv_path}", flush=True)
    print(f"[done] {output_dir / 'criteria_distribution.png'}", flush=True)
    print(f"[done] {output_dir / 'daily_criteria_bar.png'}", flush=True)
    print(f"[done] {output_dir / 'afm_vs_wrf_daily_criteria_bar.png'}", flush=True)
    print(f"[mean] dates={len(rows)} | CRPS={summary['mean_daily_crps']:.6g} | Energy Score={summary['mean_daily_energy_score']:.6g} | complete_2022={summary['complete_test_year']}", flush=True)


if __name__ == "__main__":
    main()
