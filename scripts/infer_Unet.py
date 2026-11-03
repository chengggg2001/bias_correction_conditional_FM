#!/usr/bin/env python3
"""Run one-date U-Net inference and save a Cartopy comparison map."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.UNet import NoSkipCNN, RainDataset
from train_Unet import save_test_comparison_plot, vectors_to_fields


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--date", type=np.datetime64, required=True, help="Date in YYYY-MM-DD format")
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    arrays_dir = args.arrays_dir.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_dir = args.output_dir or checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    matching = np.flatnonzero(dates == args.date)
    if len(matching) != 1:
        raise ValueError(f"Date {args.date} is not available exactly once in the dataset")
    index = int(matching[0])

    normalization = np.load(checkpoint_path.parent / "wrf_normalization.npz")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    model = NoSkipCNN(
        input_channels=int(model_config["input_channels"]),
        base_channels=int(model_config["base_channels"]),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    dataset = RainDataset(arrays_dir, np.array([index]), normalization["mean"], normalization["std"], "zero")
    wrf, target = dataset[0]
    valid_mask = torch.from_numpy(np.load(arrays_dir / "tccip_005_valid_mask.npy").astype(bool)).to(device)
    wrf = wrf.unsqueeze(0).to(device)
    target = target.unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        prediction = model(wrf)
        prediction_vector = prediction[:, 0][:, valid_mask]
        mse = (prediction_vector - target).square().mean().item()

    date_text = np.datetime_as_string(args.date, unit="D")
    mask = valid_mask.cpu().numpy().astype(bool)
    prediction_np = vectors_to_fields(prediction_vector.float().cpu().numpy(), mask)[0]
    target_np = vectors_to_fields(target.float().cpu().numpy(), mask)[0]
    np.save(output_dir / f"inference_{date_text}_prediction.npy", prediction_np)
    np.save(output_dir / f"inference_{date_text}_target.npy", target_np)
    lat = np.load(arrays_dir / "tccip_005_lat.npy", mmap_mode="r")
    lon = np.load(arrays_dir / "tccip_005_lon.npy", mmap_mode="r")
    plot_path = output_dir / f"inference_{date_text}_comparison.png"
    wrf_rain = np.load(arrays_dir / "wrf_regridded_full_grid.npy", mmap_mode="r")[index]
    save_test_comparison_plot(
        wrf_rain,
        prediction_np,
        target_np,
        args.date,
        lat,
        lon,
        plot_path,
    )
    metrics = {"date": date_text, "masked_mse": float(mse), "checkpoint": str(checkpoint_path)}
    (output_dir / f"inference_{date_text}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({**metrics, "plot": str(plot_path)}, indent=2))


if __name__ == "__main__":
    main()
