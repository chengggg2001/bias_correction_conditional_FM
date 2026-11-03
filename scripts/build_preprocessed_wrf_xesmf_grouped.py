#!/usr/bin/env python3
"""Create a ready-to-train normalized 35-channel regridded WRF array.

Channels 0--20 are standardized with statistics calculated over 1980--2020
only and non-finite values are replaced by zero. Channels 21--34 are the
existing U/V/Z validity masks and remain exact 0/1 values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


SOURCE_NAME = "wrf_35ch_xesmf_bilinear_na_masks_float16.npy"
OUTPUT_NAME = "wrf_35ch_xesmf_bilinear_zero_normalized_float16.npy"
STATS_NAME = "wrf_35ch_xesmf_bilinear_zero_normalized_stats.npz"


def training_statistics(wrf: np.ndarray, train_end: int, chunk_days: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(21, dtype=np.float64)
    total_sq = np.zeros(21, dtype=np.float64)
    count = np.zeros(21, dtype=np.int64)
    for start in range(0, train_end, chunk_days):
        stop = min(start + chunk_days, train_end)
        raw = np.asarray(wrf[start:stop, :21], dtype=np.float32)
        valid = np.isfinite(raw) & (raw > -900.0)
        clean = np.where(valid, raw, 0.0)
        total += clean.sum(axis=(0, 2, 3), dtype=np.float64)
        total_sq += np.square(clean, dtype=np.float64).sum(axis=(0, 2, 3), dtype=np.float64)
        count += valid.sum(axis=(0, 2, 3))
        print(f"[stats] days {stop:05d}/{train_end:05d}", flush=True)
    mean = total / count
    variance = total_sq / count - np.square(mean)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--chunk-days", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.chunk_days < 1:
        parser.error("--chunk-days must be positive")

    arrays_dir = args.arrays_dir.resolve()
    source_path = arrays_dir / SOURCE_NAME
    output_path = arrays_dir / OUTPUT_NAME
    stats_path = arrays_dir / STATS_NAME
    partial_path = output_path.with_suffix(".partial.npy")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} already exists; pass --overwrite to rebuild")
    if partial_path.exists():
        raise FileExistsError(f"{partial_path} already exists; remove it before rebuilding")

    source = np.load(source_path, mmap_mode="r")
    if source.ndim != 4 or source.shape[1] != 35:
        raise ValueError(f"Expected (days, 35, height, width), received {source.shape}")
    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    train_end = int(np.searchsorted(dates, np.datetime64("2021-01-01")))
    print(f"[setup] source={source_path.name} shape={source.shape} train_days={train_end}", flush=True)
    mean, std = training_statistics(source, train_end, args.chunk_days)
    np.savez(stats_path, mean=mean, std=std, train_end=train_end)

    output = open_memmap(partial_path, mode="w+", dtype=np.float16, shape=source.shape)
    for start in range(0, len(source), args.chunk_days):
        stop = min(start + args.chunk_days, len(source))
        values = np.asarray(source[start:stop], dtype=np.float32)
        raw = values[:, :21]
        valid = np.isfinite(raw) & (raw > -900.0)
        output[start:stop, :21] = np.where(valid, (raw - mean[None, :, None, None]) / std[None, :, None, None], 0.0).astype(np.float16)
        output[start:stop, 21:] = values[:, 21:].astype(np.float16)
        output.flush()
        print(f"[write] days {stop:05d}/{len(source):05d}", flush=True)
    del output
    partial_path.replace(output_path)

    metadata = {
        "path": output_path.name,
        "shape": list(source.shape),
        "dtype": "float16",
        "statistics_split": "1980-01-01 through 2020-12-31",
        "raw_channels_0_20": "standardized from training statistics; non-finite values replaced by 0",
        "mask_channels_21_34": "unchanged 0/1 U/V/Z validity masks",
        "statistics": stats_path.name,
    }
    (arrays_dir / f"{output_path.stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {output_path.name}", flush=True)


if __name__ == "__main__":
    main()
