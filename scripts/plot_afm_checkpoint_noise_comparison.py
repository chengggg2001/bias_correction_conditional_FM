#!/usr/bin/env python3
"""Compare log-space AFM noisy starts from two checkpoints for one date."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.UNet_wrf_regridded import RegriddedRainDataset, UNetWRFRegridded
from scripts.infer_cnn_afm_mlp import fields
from scripts.train_Unet import cwa_rainfall_colormap
from scripts.train_cnn_afm_mlp import cnn_base


def add_panel(axis, field: np.ndarray, title: str, lat: np.ndarray, lon: np.ndarray, cmap, norm):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    image = axis.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, norm=norm, transform=projection)
    axis.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())], crs=projection)
    axis.coastlines(resolution="10m", linewidth=0.8)
    axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.45, edgecolor="0.3")
    axis.set_title(title, fontsize=14, pad=7)
    return image


def encoder_start_states(checkpoint_path: Path, wrf: torch.Tensor, mask: torch.Tensor, eps: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("encoder_model") != "wrf_regridded":
        raise ValueError("This comparison script requires wrf_regridded checkpoints.")
    device = wrf.device
    encoder = UNetWRFRegridded(**checkpoint["cnn_config"]).to(device)
    encoder.load_state_dict(checkpoint["encoder_state"])
    encoder.eval()
    with torch.no_grad():
        base = cnn_base(encoder, wrf.unsqueeze(0), mask, fixed=True)[0]
    sigma = float(checkpoint["base_noise_std"])
    starts = base.unsqueeze(0) + sigma * eps
    return base.cpu().numpy(), starts.cpu().numpy(), sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-checkpoint", type=Path, required=True)
    parser.add_argument("--lowest-sigma-checkpoint", type=Path, required=True)
    parser.add_argument("--date", default="2022-10-21")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    arrays_dir = args.arrays_dir.resolve()
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    matched = np.flatnonzero(dates == np.datetime64(args.date))
    if len(matched) != 1:
        raise ValueError(f"Date {args.date} is not available exactly once.")
    index = int(matched[0])
    mask_np = np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)
    target = np.load(arrays_dir / "tccip_005_vector.npy", mmap_mode="r")[index].astype(np.float32)
    lat, lon = np.load(arrays_dir / "tccip_005_lat.npy"), np.load(arrays_dir / "tccip_005_lon.npy")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask = torch.from_numpy(mask_np).to(device)
    stats = np.load(args.best_checkpoint.resolve().parent / "wrf_regridded_normalization.npz")
    dataset = RegriddedRainDataset(str(arrays_dir), np.asarray([index]), stats["mean"], stats["std"])
    wrf, _ = dataset[0]
    wrf = wrf.to(device, dtype=torch.float32)
    eps = torch.randn((3, int(mask.sum())), generator=torch.Generator(device=device).manual_seed(args.seed), device=device)
    best_base, best_starts, best_sigma = encoder_start_states(args.best_checkpoint.resolve(), wrf, mask, eps)
    low_base, low_starts, low_sigma = encoder_start_states(args.lowest_sigma_checkpoint.resolve(), wrf, mask, eps)

    log_offset = 0.1
    def to_rainfall(log_values: np.ndarray) -> np.ndarray:
        return np.maximum(np.exp(log_values) - log_offset, 0.0).astype(np.float32)

    target_map = fields(target[None], mask_np)[0]
    wrf_rain = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")[index].astype(np.float32)
    wrf_map = np.where(mask_np, wrf_rain, np.nan)
    best_maps, low_maps = fields(to_rainfall(best_starts), mask_np), fields(to_rainfall(low_starts), mask_np)
    best_base_map = fields(to_rainfall(best_base[None]), mask_np)[0]
    low_base_map = fields(to_rainfall(low_base[None]), mask_np)[0]

    import cartopy.crs as ccrs

    cmap, norm, boundaries = cwa_rainfall_colormap()
    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 5, figsize=(24, 12), subplot_kw={"projection": projection}, constrained_layout=True)
    top_panels = [(target_map, f"TCCIP true: {args.date}"), (best_base_map, f"Encoder: best validation\n$\\sigma_z={best_sigma:.3f}$")]
    top_panels += [(best_maps[i], f"Best-val noisy start {i + 1}") for i in range(3)]
    bottom_panels = [(wrf_map, f"WRF on TCCIP grid $\\odot M$: {args.date}"), (low_base_map, f"Encoder: lowest $\\sigma_z$\n$\\sigma_z={low_sigma:.3f}$")]
    bottom_panels += [(low_maps[i], f"Lowest-$\\sigma_z$ noisy start {i + 1}") for i in range(3)]
    image = None
    for axis, (field, title) in zip(axes[0], top_panels):
        image = add_panel(axis, field, title, lat, lon, cmap, norm)
    for axis, (field, title) in zip(axes[1], bottom_panels):
        image = add_panel(axis, field, title, lat, lon, cmap, norm)
    colorbar = fig.colorbar(image, ax=list(axes.flat), orientation="horizontal", fraction=0.045, pad=0.06, extend="max")
    colorbar.set_ticks(boundaries)
    colorbar.set_ticklabels([str(int(value)) for value in boundaries[:-1]] + ["300+"])
    colorbar.set_label("Rainfall (mm day-1)", fontsize=13)
    fig.suptitle(f"AFM latent noisy-start comparison: {args.date} (same $\\epsilon$ in both rows)", fontsize=21)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"[done] best_sigma={best_sigma:.6f} lowest_sigma={low_sigma:.6f} {args.output}", flush=True)


if __name__ == "__main__":
    main()
