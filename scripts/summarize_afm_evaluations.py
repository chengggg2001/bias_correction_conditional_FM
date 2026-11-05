#!/usr/bin/env python3
"""Collect equal-date mean CRPS and Energy Score for each experiment and raw WRF."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def collect_method_rows(runs_root, *, include_partial=False):
    runs_root = Path(runs_root).resolve()
    rows, baseline, reference_dates = [], None, None
    for path in sorted(runs_root.glob("**/evaluation_criteria/summary.json")):
        summary = json.loads(path.read_text())
        required = ("mean_daily_crps", "mean_daily_energy_score", "mean_daily_wrf_crps",
                    "mean_daily_wrf_energy_score", "evaluation_dates", "complete_test_year")
        if any(key not in summary for key in required):
            print(f"[skip] Re-evaluate to add CRPS and arithmetic means: {path}")
            continue
        if not summary["complete_test_year"] and not include_partial:
            print(f"[skip] Incomplete 2022 evaluation ({summary['test_dates']}/365): {path}")
            continue
        dates = summary["evaluation_dates"]
        if reference_dates is not None and dates != reference_dates:
            raise ValueError(f"Methods were evaluated on different dates: {path}")
        reference_dates = dates
        training_dir = path.parents[2]
        method = training_dir.relative_to(runs_root).as_posix()
        if any(row["method"] == method for row in rows):
            raise ValueError(f"Multiple evaluation summaries for the same method: {method}")
        common = {"testing_dates": int(summary["test_dates"]),
                  "complete_2022": bool(summary["complete_test_year"])}
        raw = {"method": "raw_WRF", **common,
               "mean_crps": float(summary["mean_daily_wrf_crps"]),
               "mean_energy_score": float(summary["mean_daily_wrf_energy_score"]),
               "summary_path": "shared baseline"}
        if baseline is not None and any(not math.isclose(raw[key], baseline[key], rel_tol=1e-8, abs_tol=1e-8)
                                        for key in ("mean_crps", "mean_energy_score")):
            raise ValueError(f"Raw-WRF baselines differ between methods: {path}")
        baseline = raw
        rows.append({"method": method, **common,
                     "mean_crps": float(summary["mean_daily_crps"]),
                     "mean_energy_score": float(summary["mean_daily_energy_score"]),
                     "summary_path": str(path)})
    return ([baseline] + rows) if baseline is not None else []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/comparison_001"))
    parser.add_argument("--output-csv", type=Path, help="Defaults to RUNS_ROOT/method_scores.csv")
    parser.add_argument("--include-partial", action="store_true", help="Include partial-year evaluations; date sets must still agree across methods")
    args = parser.parse_args(argv)
    rows = collect_method_rows(args.runs_root, include_partial=args.include_partial)
    if not rows:
        parser.exit(1, "No eligible evaluation summaries found; complete inference/evaluation first.\n")
    output = args.output_csv or args.runs_root / "method_scores.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {len(rows) - 1} experiments + raw WRF: {output}")


if __name__ == "__main__":
    main()
