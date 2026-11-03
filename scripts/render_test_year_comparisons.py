#!/usr/bin/env python3
"""Render daily target/prediction/error maps from saved test inference arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from train_Unet import save_test_comparison_plot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    prediction = np.load(run_dir / "test_prediction_rain.npy", mmap_mode="r")
    target = np.load(run_dir / "test_target_rain.npy", mmap_mode="r")
    dates = np.load(run_dir / "test_dates.npy", mmap_mode="r")
    arrays_dir = Path("data/arrays_1980_2022").resolve()
    wrf_rain = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")
    all_dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    lat = np.load(arrays_dir / "tccip_005_lat.npy", mmap_mode="r")
    lon = np.load(arrays_dir / "tccip_005_lon.npy", mmap_mode="r")
    indices = np.flatnonzero(dates.astype("datetime64[Y]") == np.datetime64(str(args.year)))
    if not len(indices):
        raise ValueError(f"No saved test inference dates for {args.year}")

    output_dir = run_dir / f"comparison_{args.year}"
    output_dir.mkdir(exist_ok=True)
    print(f"[setup] rendering {len(indices)} daily maps to {output_dir}", flush=True)
    for count, index in enumerate(indices, start=1):
        date = dates[index]
        date_text = np.datetime_as_string(date, unit="D")
        wrf_index = int(np.searchsorted(all_dates, date))
        save_test_comparison_plot(wrf_rain[wrf_index], prediction[index], target[index], date, lat, lon, output_dir / f"comparison_{date_text}.png")
        print(f"[render] {count}/{len(indices)} {date_text}", flush=True)
    print(f"[done] rendered {len(indices)} maps", flush=True)


if __name__ == "__main__":
    main()
