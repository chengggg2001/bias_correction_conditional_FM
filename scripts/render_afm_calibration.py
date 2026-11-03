#!/usr/bin/env python3
"""Render per-date AFM calibration curves from cached ensemble samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from infer_cnn_afm_mlp import fields, save_daily_calibration, save_distribution_plot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Deprecated; cached encoder_base_valid.npy is used for rendering.")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--only-date", type=str, help="Render one YYYY-MM-DD directory instead of all cached dates.")
    parser.add_argument("--skip-calibration", action="store_true", help="Do not recalculate or overwrite calibration outputs.")
    args = parser.parse_args()

    inference_dir = args.inference_dir.resolve()
    arrays_dir = args.arrays_dir.resolve()
    day_dirs = sorted(path.parent for path in inference_dir.glob("????-??-??/prediction_samples_valid.npy"))
    if args.only_date:
        day_dirs = [path for path in day_dirs if path.name == args.only_date]
    if not day_dirs:
        raise FileNotFoundError(f"No prediction_samples_valid.npy files found in {inference_dir}")

    levels = np.arange(0.01, 1.0, 0.01)
    mask = np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)
    lat, lon = np.load(arrays_dir / "tccip_005_lat.npy"), np.load(arrays_dir / "tccip_005_lon.npy")
    all_dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    date_to_index = {np.datetime_as_string(value, unit="D"): index for index, value in enumerate(all_dates)}
    wrf_rain_all = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")
    daily_coverage: list[np.ndarray] = []
    dates: list[str] = []
    for index, day_dir in enumerate(day_dirs, start=1):
        samples = np.load(day_dir / "prediction_samples_valid.npy", mmap_mode="r")
        target = np.load(day_dir / "target_valid.npy")
        mean = np.load(day_dir / "mean_valid.npy")
        std = np.load(day_dir / "std_valid.npy")
        date_index = date_to_index[day_dir.name]
        encoder_base = np.load(day_dir / "encoder_base_valid.npy")
        target_map, mean_map, std_map, encoder_base_map = fields(target[None], mask)[0], fields(mean[None], mask)[0], fields(std[None], mask)[0], fields(encoder_base[None], mask)[0]
        sample_maps = fields(np.asarray(samples[:5]), mask)
        member_mse = np.mean((samples - target[None]) ** 2, axis=1)
        save_distribution_plot(wrf_rain_all[date_index], mask, target_map, mean_map, std_map, encoder_base_map, sample_maps, member_mse, lat, lon, day_dir.name, day_dir / "distribution.png")
        if args.skip_calibration:
            print(f"[distribution] {index}/{len(day_dirs)} {day_dir.name}", flush=True)
            continue
        probabilities = np.stack(((1.0 - levels) / 2.0, (1.0 + levels) / 2.0))
        lower, upper = np.quantile(samples, probabilities, axis=0)
        coverage = np.mean((target[None] >= lower) & (target[None] <= upper), axis=1)
        daily_coverage.append(coverage)
        dates.append(day_dir.name)
        print(f"[calibration] {index}/{len(day_dirs)} {day_dir.name}", flush=True)

    if not args.skip_calibration:
        save_daily_calibration(np.stack(daily_coverage), levels, dates, inference_dir, "cached inference")
        print(f"[done] {inference_dir / 'calibration_curve.png'}", flush=True)


if __name__ == "__main__":
    main()
