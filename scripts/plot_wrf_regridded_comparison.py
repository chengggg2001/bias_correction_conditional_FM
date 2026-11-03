#!/usr/bin/env python3
"""Draw Cartopy raw-WRF versus xESMF-regridded comparisons from saved arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regridded-path", type=Path, required=True)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--random-days", type=int, default=0, help="Randomly select this many regridded dates; 0 uses the consecutive range.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures-dir", type=Path, default=Path("figures/wrf_xesmf_regridded"))
    args = parser.parse_args()

    arrays_dir = args.arrays_dir.resolve()
    raw = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    regridded = np.load(args.regridded_path.resolve(), mmap_mode="r")
    dates, names = np.load(arrays_dir / "dates.npy", mmap_mode="r"), np.load(arrays_dir / "wrf_feature_names.npy", allow_pickle=True)
    src_lat, src_lon = np.load(arrays_dir / "wrf_lat.npy"), np.load(arrays_dir / "wrf_lon.npy")
    dst_lat, dst_lon = np.load(arrays_dir / "tccip_005_lat.npy"), np.load(arrays_dir / "tccip_005_lon.npy")
    projection = ccrs.PlateCarree()
    extent = [float(src_lon.min()), float(src_lon.max()), float(src_lat.min()), float(src_lat.max())]
    if args.random_days:
        if args.random_days > len(regridded):
            raise ValueError("--random-days exceeds available regridded dates")
        offsets = np.sort(np.random.default_rng(args.seed).choice(len(regridded), size=args.random_days, replace=False))
    else:
        offsets = range(min(args.max_days, len(regridded)))
    for plot_index, offset in enumerate(offsets, start=1):
        source_index = args.start_day + offset
        date = np.datetime_as_string(dates[source_index], unit="D")
        output_dir = args.figures_dir.resolve() / date; output_dir.mkdir(parents=True, exist_ok=True)
        source_all = np.array(raw[source_index], dtype=np.float32, copy=True); source_all[source_all <= -900.0] = np.nan
        for channel, name in enumerate(names):
            source, target = source_all[channel], np.asarray(regridded[offset, channel], dtype=np.float32)
            finite = np.concatenate((source[np.isfinite(source)], target[np.isfinite(target)]))
            vmin, vmax = np.quantile(finite, [0.01, 0.99]) if len(finite) else (0.0, 1.0)
            fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": projection}, constrained_layout=True)
            image = axes[0].pcolormesh(src_lon, src_lat, source, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, transform=projection)
            axes[1].pcolormesh(dst_lon, dst_lat, target, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, transform=projection)
            for axis, title in zip(axes, (f"Raw WRF: {name}", f"xESMF bilinear WRF: {name}")):
                axis.set_extent(extent, crs=projection); axis.coastlines(resolution="10m", linewidth=0.8); axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.5, edgecolor="0.3"); axis.set_title(title)
                gridlines = axis.gridlines(draw_labels=True, linewidth=0.35, color="0.4", alpha=0.5); gridlines.top_labels = False; gridlines.right_labels = False
            fig.colorbar(image, ax=axes, label="Variable value"); fig.suptitle(f"{date} | {name}", fontsize=15)
            fig.savefig(output_dir / f"{channel:02d}_{name}.png", dpi=160); plt.close(fig)
        print(f"[plot] {plot_index}/{len(offsets)}: {date}", flush=True)


if __name__ == "__main__":
    main()
