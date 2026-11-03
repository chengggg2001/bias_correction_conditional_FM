#!/usr/bin/env python3
"""Bilinearly regrid 21-channel native WRF fields to the 0.05-degree TCCIP grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import xesmf as xe


def build_regridder(arrays_dir: Path, weights_path: Path) -> xe.Regridder:
    src_lat = np.load(arrays_dir / "wrf_lat.npy")
    src_lon = np.load(arrays_dir / "wrf_lon.npy")
    dst_lat = np.load(arrays_dir / "tccip_005_lat.npy")
    dst_lon = np.load(arrays_dir / "tccip_005_lon.npy")
    source = xr.Dataset({"lat": (("south_north", "west_east"), src_lat), "lon": (("south_north", "west_east"), src_lon)})
    target = xr.Dataset({"lat": ("lat", dst_lat), "lon": ("lon", dst_lon)})
    return xe.Regridder(source, target, "bilinear", filename=str(weights_path), reuse_weights=weights_path.exists(), unmapped_to_nan=True)


def render_day(raw: np.ndarray, regridded: np.ndarray, names: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray, date: str, output_dir: Path) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    output_dir.mkdir(parents=True, exist_ok=True)
    projection = ccrs.PlateCarree()
    extent = [float(src_lon.min()), float(src_lon.max()), float(src_lat.min()), float(src_lat.max())]
    for channel, name in enumerate(names):
        source, target = raw[channel], regridded[channel]
        finite = np.concatenate((source[np.isfinite(source)], target[np.isfinite(target)]))
        vmin, vmax = np.quantile(finite, [0.01, 0.99]) if len(finite) else (0.0, 1.0)
        if vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": projection}, constrained_layout=True)
        raw_map = axes[0].pcolormesh(src_lon, src_lat, source, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, transform=projection)
        target_map = axes[1].pcolormesh(dst_lon, dst_lat, target, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, transform=projection)
        axes[0].set_title(f"Raw WRF: {name}")
        axes[1].set_title(f"xESMF bilinear WRF: {name}")
        for axis in axes:
            axis.set_extent(extent, crs=projection)
            axis.coastlines(resolution="10m", linewidth=0.8)
            axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.5, edgecolor="0.3")
            gridlines = axis.gridlines(draw_labels=True, linewidth=0.35, color="0.4", alpha=0.5)
            gridlines.top_labels = False
            gridlines.right_labels = False
        fig.colorbar(raw_map, ax=axes, label="Variable value")
        fig.suptitle(f"{date} | {name}", fontsize=15)
        fig.savefig(output_dir / f"{channel:02d}_{name}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures/wrf_xesmf_regridded"))
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--max-days", type=int, default=0, help="0 regrids all dates; a positive value writes only that many dates.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-figures", action="store_true", help="Skip Cartopy figures when xesmf_env does not include Cartopy.")
    args = parser.parse_args()

    arrays_dir = args.arrays_dir.resolve()
    raw = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    names = np.load(arrays_dir / "wrf_feature_names.npy", allow_pickle=True)
    start = args.start_day
    stop = len(raw) if args.max_days == 0 else min(start + args.max_days, len(raw))
    if not 0 <= start < stop <= len(raw):
        raise ValueError("Requested day range is empty or outside the WRF array")

    smoke = args.max_days > 0
    stem = "wrf_21ch_xesmf_bilinear_float16" + (f"_smoke_{start:05d}_{stop - 1:05d}" if smoke else "")
    output_path = arrays_dir / f"{stem}.npy"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; use --overwrite")
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float16, shape=(stop - start, raw.shape[1], 80, 60))

    weights_path = arrays_dir / "wrf_to_tccip005_bilinear_weights.nc"
    print(f"[setup] building xESMF bilinear regridder; weights={weights_path.name}", flush=True)
    regridder = build_regridder(arrays_dir, weights_path)
    for destination, source_index in enumerate(range(start, stop)):
        source = np.array(raw[source_index], dtype=np.float32, copy=True)
        source[~np.isfinite(source) | (source <= -900.0)] = np.nan
        regridded = regridder(xr.DataArray(source, dims=("channel", "south_north", "west_east"))).values.astype(np.float32)
        output[destination] = regridded
        print(f"[regrid] {destination + 1}/{stop - start}: {np.datetime_as_string(dates[source_index], unit='D')}", flush=True)
    output.flush()

    metadata = {"method": "xesmf_bilinear", "source": "wrf_native_1980_2022.npy", "shape": list(output.shape), "dtype": "float16", "source_indices": [start, stop - 1], "dates": [np.datetime_as_string(dates[start], unit="D"), np.datetime_as_string(dates[stop - 1], unit="D")]}
    (arrays_dir / f"{stem}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not args.skip_figures:
        for destination, source_index in enumerate(range(start, min(stop, start + 3))):
            source = np.array(raw[source_index], dtype=np.float32, copy=True)
            source[~np.isfinite(source) | (source <= -900.0)] = np.nan
            date = np.datetime_as_string(dates[source_index], unit="D")
            render_day(source, np.asarray(output[destination], dtype=np.float32), names, np.load(arrays_dir / "wrf_lat.npy"), np.load(arrays_dir / "wrf_lon.npy"), np.load(arrays_dir / "tccip_005_lat.npy"), np.load(arrays_dir / "tccip_005_lon.npy"), date, args.figures_dir.resolve() / date)
    print(f"[done] array={output_path}", flush=True)


if __name__ == "__main__":
    main()
