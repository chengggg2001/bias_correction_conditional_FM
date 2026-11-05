"""Exact marginal ensemble CRPS and spatial verification products."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np


def marginal_crps(samples: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return empirical-distribution CRPS at each location, in rainfall units.

    samples is [members, locations], target is [locations]. The estimator is
    mean(|X-y|) - sum_ij(|Xi-Xj|)/(2*M**2), including the zero diagonal.
    Sorting gives the exact spread term without an M x M x locations array.
    This is empirical CRPS, not the distinct-pair (fair) estimator.
    """
    samples = np.asarray(samples, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (samples.ndim != 2 or target.ndim != 1
            or samples.shape[1] != target.size
            or samples.shape[0] < 1 or target.size < 1):
        raise ValueError("Expected nonempty samples [members, locations] and target [locations]")
    if not np.isfinite(samples).all() or not np.isfinite(target).all():
        raise ValueError("CRPS inputs must be finite")
    members = samples.shape[0]
    # Center first to avoid cancellation when rainfall has a large common offset.
    deviations = samples - target[None, :]
    coefficients = 2 * np.arange(1, members + 1, dtype=np.float64) - members - 1
    spread = np.einsum("m,mp->p", coefficients, np.sort(deviations, axis=0)) / members**2
    return np.maximum(np.abs(deviations).mean(axis=0) - spread, 0.0)


def score_grid(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restore a valid-cell vector using the same row-major mask as inference."""
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or values.shape != (int(mask.sum()),):
        raise ValueError("Score vector and 2-D valid mask have incompatible shapes")
    grid = np.full(mask.shape, np.nan, dtype=np.float64)
    grid[mask] = values
    return grid


def save_crps_map(afm, wrf, mask, lat, lon, output_path, title, vmax):
    """Plot the two methods with a shared scale and cached Taiwan coastlines."""
    import cartopy
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    cached_maps = os.environ.get("CARTOPY_DATA_DIR")
    if cached_maps:
        cartopy.config["data_dir"] = Path(cached_maps)
    else:
        snapshot_maps = Path(__file__).resolve().parents[2] / "map_data"
        if snapshot_maps.is_dir():
            cartopy.config["data_dir"] = snapshot_maps
    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5),
                             subplot_kw={"projection": projection}, constrained_layout=True)
    try:
        for axis, values, label in zip(axes, (afm, wrf), ("AFM ensemble", "Raw WRF")):
            image = axis.pcolormesh(lon, lat, score_grid(values, mask),
                                    transform=projection, shading="auto", cmap="viridis",
                                    vmin=0.0, vmax=vmax)
            axis.set_extent([float(np.min(lon)), float(np.max(lon)),
                             float(np.min(lat)), float(np.max(lat))], crs=projection)
            axis.coastlines(resolution="10m", linewidth=0.7)
            axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.35)
            axis.set_title(label)
        fig.colorbar(image, ax=list(axes), label="CRPS (mm/day)", shrink=0.88, extend="max")
        fig.suptitle(title, fontsize=12)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    finally:
        plt.close(fig)


def save_crps_products(output_dir, dates, daily, wrf_daily, mask, lat, lon, *, vmax=None):
    """Save [date, location] scores and equal-date-weight mean maps.

    Daily CRPS is computed before averaging over dates. Ensembles from different
    dates are never pooled into a common predictive distribution.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = np.asarray(dates, dtype="U10")
    daily = np.asarray(daily, dtype=np.float64)
    wrf_daily = np.asarray(wrf_daily, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    lat, lon = np.asarray(lat), np.asarray(lon)
    if (daily.shape != (len(dates), int(mask.sum())) or daily.shape != wrf_daily.shape
            or len(dates) == 0 or mask.shape != (len(lat), len(lon))):
        raise ValueError("CRPS products need matching [dates, valid cells] scores and coordinates")
    if not np.isfinite(daily).all() or not np.isfinite(wrf_daily).all():
        raise ValueError("CRPS products must be finite")
    if vmax is not None and (not np.isfinite(vmax) or vmax <= 0):
        raise ValueError("CRPS color maximum must be finite and positive")
    vmax = float(vmax) if vmax is not None else max(float(daily.max()), float(wrf_daily.max()), 1e-12)
    mean, wrf_mean = daily.mean(axis=0), wrf_daily.mean(axis=0)
    for name, values in (
        ("dates", dates), ("daily_crps_valid", daily), ("wrf_daily_crps_valid", wrf_daily),
        ("mean_crps_valid", mean), ("wrf_mean_crps_valid", wrf_mean),
        ("mean_crps_grid", score_grid(mean, mask)),
        ("wrf_mean_crps_grid", score_grid(wrf_mean, mask)),
    ):
        np.save(output_dir / f"{name}.npy", values)
    np.savez_compressed(output_dir / "coordinates.npz", valid_mask=mask, latitude=lat, longitude=lon)
    grid_row, grid_col = np.nonzero(mask)
    with (output_dir / "mean_crps_by_location.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("location_index", "grid_row", "grid_col", "latitude", "longitude",
                         "mean_crps", "wrf_mean_crps"))
        for index, (row, col) in enumerate(zip(grid_row, grid_col)):
            writer.writerow((index, int(row), int(col), float(lat[row]), float(lon[col]),
                             float(mean[index]), float(wrf_mean[index])))
    for index, date in enumerate(dates):
        save_crps_map(daily[index], wrf_daily[index], mask, lat, lon,
                      output_dir / "maps" / "daily" / f"{date}.png",
                      f"Marginal CRPS: {date}", vmax)
        print(f"[crps-map] {index + 1}/{len(dates)} {date}", flush=True)
    save_crps_map(mean, wrf_mean, mask, lat, lon, output_dir / "maps" / "mean_crps.png",
                  f"Mean marginal CRPS across {len(dates)} testing dates", vmax)
    (output_dir / "metadata.json").write_text(json.dumps({
        "estimator": "empirical", "units": "mm/day", "date_weighting": "equal",
        "dates": dates.tolist(), "date_count": len(dates), "valid_locations": int(mask.sum()),
        "daily_array_axes": ["date", "location"], "color_min": 0.0, "color_max": vmax,
        "formula": "mean(abs(X-y)) - sum_ij(abs(Xi-Xj))/(2*M*M)",
        "wrf_formula": "abs(WRF-y)",
    }, indent=2) + "\n", encoding="utf-8")
