#!/usr/bin/env python3
"""Evaluate per-member spatial MSE distributions from cached AFM ensembles."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to <inference-dir>/spatial_mse_metrics.")
    args = parser.parse_args()

    inference_dir = args.inference_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else inference_dir / "spatial_mse_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    day_dirs = sorted(path.parent for path in inference_dir.glob("????-??-??/prediction_samples_valid.npy"))
    if not day_dirs:
        raise FileNotFoundError(f"No cached ensemble samples found in {inference_dir}")

    dates: list[str] = []
    per_day_member_mse: list[np.ndarray] = []
    summary: list[dict[str, float | str]] = []
    for number, day_dir in enumerate(day_dirs, start=1):
        samples = np.load(day_dir / "prediction_samples_valid.npy", mmap_mode="r")
        target = np.load(day_dir / "target_valid.npy").astype(np.float32, copy=False)
        # One value per ensemble member: mean squared error over the 1412 valid cells.
        member_mse = np.mean((np.asarray(samples, dtype=np.float32) - target[None]) ** 2, axis=1)
        ensemble_mean = np.mean(samples, axis=0, dtype=np.float64)
        mean_field_mse = float(np.mean((ensemble_mean - target) ** 2))
        dates.append(day_dir.name)
        per_day_member_mse.append(member_mse.astype(np.float32))
        summary.append({
            "date": day_dir.name,
            "members": int(member_mse.size),
            "member_mse_mean": float(np.mean(member_mse)),
            "member_mse_std": float(np.std(member_mse)),
            "member_mse_q05": float(np.quantile(member_mse, 0.05)),
            "member_mse_median": float(np.median(member_mse)),
            "member_mse_q95": float(np.quantile(member_mse, 0.95)),
            "ensemble_mean_field_mse": mean_field_mse,
        })
        print(f"[mse] {number}/{len(day_dirs)} {day_dir.name} mean={summary[-1]['member_mse_mean']:.4f}", flush=True)

    mse_matrix = np.stack(per_day_member_mse)
    np.save(output_dir / "member_spatial_mse.npy", mse_matrix)
    np.save(output_dir / "dates.npy", np.asarray(dates))
    with (output_dir / "daily_mse_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    daily_mean = mse_matrix.mean(axis=1)
    daily_q05, daily_q95 = np.quantile(mse_matrix, [0.05, 0.95], axis=1)
    overall_mean, overall_median = float(np.mean(daily_mean)), float(np.median(daily_mean))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[0].hist(daily_mean, bins="auto", color="tab:blue", alpha=0.8, edgecolor="white")
    axes[0].axvline(overall_mean, color="tab:red", linestyle="--", linewidth=2, label=f"mean={overall_mean:.3f}")
    axes[0].axvline(overall_median, color="black", linestyle=":", linewidth=2, label=f"median={overall_median:.3f}")
    axes[0].set(xlabel="Daily mean member spatial MSE (mm day$^{-1}$)$^2$", ylabel="Number of dates", title=f"Distribution across {len(dates)} dates")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    x = np.arange(len(dates))
    axes[1].fill_between(x, daily_q05, daily_q95, color="tab:blue", alpha=0.25, label="member MSE 5--95%")
    axes[1].plot(x, daily_mean, color="tab:blue", linewidth=1.5, label="member MSE mean")
    axes[1].set(xlabel="Date index (chronological)", ylabel="Spatial MSE (mm day$^{-1}$)$^2$", title="Per-date ensemble-member MSE")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.savefig(output_dir / "daily_member_mse_distribution.png", dpi=180)
    plt.close(fig)
    (output_dir / "summary.txt").write_text(
        f"dates={len(dates)}\n"
        f"members_per_date={mse_matrix.shape[1]}\n"
        f"daily_mean_member_mse_mean={overall_mean:.8f}\n"
        f"daily_mean_member_mse_median={overall_median:.8f}\n",
        encoding="utf-8",
    )
    print(f"[done] dates={len(dates)} members={mse_matrix.shape[1]} output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
