#!/usr/bin/env python3
"""List dates on which an AFM ensemble criterion is worse than raw WRF."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CRITERIA = (
    ("marginal_crps", "crps_spatial_mean", "wrf_crps_spatial_mean"),
    ("spatial_mse", "member_mse_median", "wrf_mse"),
    ("rainfall_energy_score", "energy_score", "wrf_energy_score"),
    ("variogram_score", "variogram_score", "wrf_variogram_score"),
    ("occurrence_energy_score", "occurrence_energy_score", "wrf_occurrence_energy_score"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluation_dir = args.evaluation_dir.resolve()
    with (evaluation_dir / "daily_criteria.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    all_losses: list[dict[str, str | float]] = []
    lines = ["# AFM Loss Dates", "", "AFM loses when its score is strictly greater than raw WRF; lower is better for every criterion.", ""]
    for label, afm_key, wrf_key in CRITERIA:
        losses = []
        for row in rows:
            afm_value, wrf_value = float(row[afm_key]), float(row[wrf_key])
            if afm_value > wrf_value:
                loss = {"criterion": label, "date": row["date"], "afm_score": afm_value, "wrf_score": wrf_value, "afm_minus_wrf": afm_value - wrf_value}
                losses.append(loss)
                all_losses.append(loss)
        losses.sort(key=lambda row: float(row["afm_minus_wrf"]), reverse=True)
        lines.extend((f"## {label}", "", f"AFM loses on `{len(losses)}/{len(rows)}` dates.", ""))
        lines.extend(f"- `{row['date']}`: AFM={float(row['afm_score']):.6g}, WRF={float(row['wrf_score']):.6g}, difference={float(row['afm_minus_wrf']):.6g}" for row in losses)
        lines.append("")

    fieldnames = ("criterion", "date", "afm_score", "wrf_score", "afm_minus_wrf")
    with (evaluation_dir / "afm_loss_dates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_losses)
    (evaluation_dir / "afm_loss_dates.md").write_text("\n".join(lines), encoding="utf-8")
    print(" | ".join(f"{label}={sum(1 for row in all_losses if row['criterion'] == label)}" for label, _, _ in CRITERIA))


if __name__ == "__main__":
    main()
