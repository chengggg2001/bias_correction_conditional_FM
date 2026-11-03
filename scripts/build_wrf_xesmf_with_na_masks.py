#!/usr/bin/env python3
"""Append per-level validity masks to the 21-channel xESMF WRF array.

The output retains the original 21 raw WRF fields, including NaNs.  It then
appends 14 float16 0/1 channels for U (five levels), V (five levels), and Z
(four levels).  A mask value of one means that its paired raw WRF value is
finite at that regridded TCCIP location.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SOURCE_NAME = "wrf_21ch_xesmf_bilinear_float16.npy"
OUTPUT_NAME = "wrf_35ch_xesmf_bilinear_na_masks_float16.npy"
MASK_SOURCE_INDICES = tuple(range(6, 16)) + tuple(range(17, 21))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays-dir", type=Path, default=Path("data/arrays_1980_2022"))
    parser.add_argument("--chunk-days", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.chunk_days < 1:
        raise ValueError("--chunk-days must be positive")

    arrays_dir = args.arrays_dir
    source_path = arrays_dir / SOURCE_NAME
    output_path = arrays_dir / OUTPUT_NAME
    metadata_path = arrays_dir / f"{output_path.stem}_metadata.json"
    source = np.load(source_path, mmap_mode="r")
    if source.ndim != 4 or source.shape[1] != 21:
        raise ValueError(f"Expected (days, 21, height, width) source, received {source.shape}")

    feature_names = np.load(arrays_dir / "wrf_feature_names.npy", allow_pickle=True).tolist()
    mask_feature_names = [f"{feature_names[index]}_valid_mask" for index in MASK_SOURCE_INDICES]
    expected_shape = (source.shape[0], source.shape[1] + len(MASK_SOURCE_INDICES), *source.shape[2:])

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} already exists; pass --overwrite to replace it")

    print(f"[setup] source={source_path} shape={source.shape} dtype={source.dtype}", flush=True)
    print(f"[setup] output={output_path} shape={expected_shape} dtype=float16", flush=True)
    print("[setup] appended masks=" + ", ".join(mask_feature_names), flush=True)

    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float16, shape=expected_shape)
    total = source.shape[0]
    for start in range(0, total, args.chunk_days):
        stop = min(start + args.chunk_days, total)
        raw = np.asarray(source[start:stop], dtype=np.float16)
        output[start:stop, :21] = raw
        output[start:stop, 21:] = np.isfinite(raw[:, MASK_SOURCE_INDICES]).astype(np.float16)
        output.flush()
        print(f"[build] days {start + 1:05d}-{stop:05d}/{total:05d}", flush=True)

    metadata = {
        "source": SOURCE_NAME,
        "shape": list(expected_shape),
        "dtype": "float16",
        "layout": {
            "raw_wrf_channels": {"indices": [0, 20], "feature_names": feature_names},
            "validity_mask_channels": {
                "indices": [21, 34],
                "source_channel_indices": list(MASK_SOURCE_INDICES),
                "feature_names": mask_feature_names,
                "meaning": "1=finitely observed xESMF WRF value, 0=missing value",
            },
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[complete] wrote {output_path.name} and {metadata_path.name}", flush=True)


if __name__ == "__main__":
    main()
