#!/usr/bin/env python3
"""Build a zero-filled, training-normalized float16 WRF array for fast loading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


def training_statistics(wrf: np.ndarray, train_end: int, chunk_days: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(wrf.shape[1], dtype=np.float64)
    total_sq = np.zeros(wrf.shape[1], dtype=np.float64)
    count = np.zeros(wrf.shape[1], dtype=np.int64)
    for start in range(0, train_end, chunk_days):
        stop = min(start + chunk_days, train_end)
        values = np.asarray(wrf[start:stop], dtype=np.float32)
        valid = np.isfinite(values) & (values > -900.0)
        clean = np.where(valid, values, 0.0)
        total += clean.sum(axis=(0, 2, 3), dtype=np.float64)
        total_sq += np.square(clean, dtype=np.float64).sum(axis=(0, 2, 3), dtype=np.float64)
        count += valid.sum(axis=(0, 2, 3))
        print(f"[stats] {stop}/{train_end} days", flush=True)
    mean = total / count
    variance = total_sq / count - np.square(mean)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--output-name", default="wrf_21ch_zero_normalized_float16.npy")
    parser.add_argument("--chunk-days", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    arrays_dir = args.arrays_dir.resolve()
    output_path = arrays_dir / args.output_name
    partial_path = output_path.with_suffix(".partial.npy")
    stats_path = arrays_dir / "wrf_21ch_zero_normalized_stats.npz"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to rebuild")
    if partial_path.exists():
        raise FileExistsError(f"{partial_path} exists; delete it or choose another output name")

    dates = np.load(arrays_dir / "dates.npy", mmap_mode="r")
    train_end = int(np.searchsorted(dates, np.datetime64("2021-01-01")))
    wrf = np.load(arrays_dir / "wrf_native_1980_2022.npy", mmap_mode="r")
    print(f"[setup] source={wrf.shape} dtype={wrf.dtype}; train_days={train_end}", flush=True)
    mean, std = training_statistics(wrf, train_end, args.chunk_days)
    np.savez(stats_path, mean=mean, std=std, train_end=train_end)
    output = open_memmap(partial_path, mode="w+", dtype=np.float16, shape=wrf.shape)
    for start in range(0, len(wrf), args.chunk_days):
        stop = min(start + args.chunk_days, len(wrf))
        values = np.asarray(wrf[start:stop], dtype=np.float32)
        valid = np.isfinite(values) & (values > -900.0)
        normalized = np.where(valid, (values - mean[None, :, None, None]) / std[None, :, None, None], 0.0)
        output[start:stop] = normalized.astype(np.float16)
        output.flush()
        print(f"[write] {stop}/{len(wrf)} days", flush=True)
    del output
    partial_path.replace(output_path)
    metadata = {"path": output_path.name, "shape": list(wrf.shape), "dtype": "float16", "na_handler": "zero", "normalization": stats_path.name, "statistics_split": "1980-2020"}
    (arrays_dir / "wrf_21ch_zero_normalized_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[done] {output_path}", flush=True)


if __name__ == "__main__":
    main()
