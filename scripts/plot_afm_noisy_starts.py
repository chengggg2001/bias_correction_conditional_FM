#!/usr/bin/env python3
"""Plot AFM encoder outputs and their noisy flow-matching start states."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.UNet import NoSkipCNN, RainDataset
from model.UNet_wrf_regridded import RegriddedRainDataset, UNetWRFRegridded
from scripts.infer_cnn_afm_mlp import fields, log_rainfall_to_mm_day
from scripts.train_Unet import cwa_rainfall_colormap
from scripts.train_cnn_afm_mlp import cnn_base


def plot_field(axis, field, title, lat, lon, cmap, norm):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    projection = ccrs.PlateCarree()
    image = axis.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, norm=norm, transform=projection)
    axis.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())], crs=projection)
    axis.coastlines(resolution="10m", linewidth=0.8)
    axis.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.45, edgecolor="0.3")
    axis.set_title(title, fontsize=14, pad=7)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--date", default="2022-03-23")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--display-log-space", action="store_true", help="Plot log(0.1 + rainfall) values instead of inverse-transformed mm/day.")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    arrays_dir = args.arrays_dir.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("rain_transform") != "log(0.1+x)":
        raise ValueError("This diagnostic expects a log(0.1+x) AFM checkpoint.")
    sigma_z = float(checkpoint["base_noise_std"])
    log_offset = float(checkpoint.get("rain_log_offset", 0.1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_model = checkpoint.get("encoder_model", "raw")
    encoder = (UNetWRFRegridded(**checkpoint["cnn_config"]) if encoder_model == "wrf_regridded" else NoSkipCNN(**checkpoint["cnn_config"])).to(device)
    encoder.load_state_dict(checkpoint["encoder_state"])
    encoder.eval()

    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    matches = np.flatnonzero(dates == np.datetime64(args.date))
    if len(matches) != 1:
        raise ValueError(f"Date {args.date} is not available exactly once.")
    index = int(matches[0])
    valid_mask_np = np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)
    valid_mask = torch.from_numpy(valid_mask_np).to(device)
    target = np.load(arrays_dir / "tccip_005_vector.npy", mmap_mode="r")[index].astype(np.float32)
    if encoder_model == "wrf_regridded":
        stats = np.load(checkpoint_path.parent / "wrf_regridded_normalization.npz")
        dataset = RegriddedRainDataset(str(arrays_dir), np.array([index]), stats["mean"], stats["std"])
    else:
        stats = np.load(arrays_dir / "wrf_21ch_zero_normalized_stats.npz")
        dataset = RainDataset(arrays_dir, np.array([index]), stats["mean"], stats["std"], "zero")
    wrf, _ = dataset[0]
    with torch.no_grad():
        base_log = cnn_base(encoder, wrf.unsqueeze(0).to(device, dtype=torch.float32), valid_mask, fixed=True)[0]
        generator = torch.Generator(device=device).manual_seed(args.seed)
        starts_log = base_log.unsqueeze(0) + sigma_z * torch.randn(args.samples, base_log.numel(), device=device, generator=generator)
    base = log_rainfall_to_mm_day(base_log.cpu().numpy(), log_offset)
    starts = log_rainfall_to_mm_day(starts_log.cpu().numpy(), log_offset)
    lat = np.load(arrays_dir / "tccip_005_lat.npy")
    lon = np.load(arrays_dir / "tccip_005_lon.npy")
    if args.display_log_space:
        target_map = fields(np.log(target[None] + log_offset), valid_mask_np)[0]
        base_map = fields(base_log.cpu().numpy()[None], valid_mask_np)[0]
        start_maps = fields(starts_log.cpu().numpy(), valid_mask_np)
        # A common bounded scale exposes the additive Gaussian noise in training space.
        cmap, norm, boundaries = plt.get_cmap("turbo"), Normalize(vmin=np.log(log_offset), vmax=6.0), None
        colorbar_label = r"log(0.1 + rainfall [mm day-1])"
        display_name = "log-space"
    else:
        target_map = fields(target[None], valid_mask_np)[0]
        base_map = fields(base[None], valid_mask_np)[0]
        start_maps = fields(starts, valid_mask_np)
        cmap, norm, boundaries = cwa_rainfall_colormap()
        colorbar_label = "Rainfall (mm day-1)"
        display_name = "mm-day"

    import cartopy.crs as ccrs

    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 4, figsize=(20, 11), subplot_kw={"projection": projection}, constrained_layout=True)
    panels = [(target_map, "TCCIP true"), (base_map, "Encoder output (no noise)")]
    panels.extend((start_maps[i], f"Noisy start z, sample {i + 1}") for i in range(args.samples))
    rain_image = None
    for axis, (field, title) in zip(axes.flat, panels):
        rain_image = plot_field(axis, field, title, lat, lon, cmap, norm)
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    colorbar = fig.colorbar(rain_image, ax=[axis for axis in axes.flat if axis.get_visible()], orientation="horizontal", fraction=0.045, pad=0.06, extend="max")
    if boundaries is not None:
        colorbar.set_ticks(boundaries)
        colorbar.set_ticklabels([str(int(value)) for value in boundaries[:-1]] + ["300+"])
    colorbar.set_label(colorbar_label, fontsize=13)
    fig.suptitle(f"AFM noisy start states ({display_name}): {args.date} | sigma_z={sigma_z:.4f} in log(0.1+x) space", fontsize=19)
    output_dir = args.output_dir.resolve() if args.output_dir else checkpoint_path.parent / "noise_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"noisy_starts_{args.date}{'_log_space' if args.display_log_space else ''}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    np.savez_compressed(output_dir / f"noisy_starts_{args.date}.npz", encoder_log=base_log.cpu().numpy(), noisy_starts_log=starts_log.cpu().numpy(), sigma_z=sigma_z, seed=args.seed)
    print(f"[done] sigma_z={sigma_z:.4f} log-rain units | {path}", flush=True)


if __name__ == "__main__":
    main()
