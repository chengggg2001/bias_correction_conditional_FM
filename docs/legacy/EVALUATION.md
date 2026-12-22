> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# Full-year spatial probabilistic evaluation

The default AFM inference evaluates every test date in 2022, including dry days.
`--date-selection all` is the default. The historical
`heavy_rain_inference_lowest_sigma` directory name remains compatible with
existing experiment launchers, but its new default contents cover all 365 days.
`--heavy-rain-threshold` only takes effect with `--date-selection heavy`.
Explicit `--dates`, `--random-dates`, and `--max-dates` can still limit a run.

## Marginal CRPS

At each date and each of the 1412 valid locations, the prediction is the empirical
distribution of that date's rainfall ensemble members. With members x_m and
observation y, the implementation uses

    CRPS = mean_m |x_m-y| - sum_mn |x_m-x_n| / (2 M^2).

This is the empirical-distribution estimator (including zero diagonal terms),
not the finite-ensemble fair estimator with M(M-1) in the denominator. Sorting
members evaluates the pair term exactly in O(M log M) per location, without
allocating all member pairs. Rainfall is scored after conversion back to mm/day.
For deterministic raw WRF, marginal CRPS equals |WRF-y|.

First calculate CRPS separately for each date/location. Average these daily
scores over dates with equal weights to obtain each location's mean CRPS.
Ensemble members from different dates are never pooled together.

Under each inference directory, evaluation produces:

    evaluation_criteria/
      daily_criteria.csv                 # one Energy Score and spatial mean CRPS per date
      summary.json                       # arithmetic means and exact evaluated date list
      crps/
        dates.npy                        # chronological date axis
        daily_crps_valid.npy             # [365, 1412] when the full year is present
        wrf_daily_crps_valid.npy
        mean_crps_valid.npy              # [1412], mean over dates
        wrf_mean_crps_valid.npy
        mean_crps_grid.npy               # [80, 60], NaN outside valid land cells
        wrf_mean_crps_grid.npy
        coordinates.npz                  # mask, latitude, longitude
        mean_crps_by_location.csv         # location index, coordinates and mean scores
        metadata.json                    # formula, units, averaging, color scale
        maps/daily/YYYY-MM-DD.png         # one figure per date: AFM and raw WRF
        maps/mean_crps.png                # temporal mean: AFM and raw WRF

Every daily map and the mean map use the same color scale within an evaluation.
Use `--criteria-crps-vmax` at inference, or `--crps-vmax` at evaluation, to fix
that scale across different experiments. Coastlines use the existing Cartopy
cache; `CARTOPY_DATA_DIR` may point to an offline Natural Earth cache.

## Energy Score and method means

Energy Score is multivariate: each member is the complete 1412-location field.
There is one score per testing date. The existing RMS-scaled Euclidean norm
and Monte Carlo sampling of distinct member pairs remain in use, with 50,000
pairs per date by default. The empirical marginal CRPS and the existing
distinct-pair Energy Score use explicitly recorded estimator conventions.

`summary.json` adds `mean_daily_energy_score` and
`mean_daily_wrf_energy_score`: arithmetic means of the daily scores. Existing
median fields remain available. `mean_daily_crps` is the arithmetic mean over
dates of spatial mean marginal CRPS; the full location-wise temporal mean is
stored separately as `crps/mean_crps_valid.npy`.

The summary records evaluated dates, their SHA-256, expected date count (365),
and `complete_test_year`. Partial-year results are identified explicitly.

To collect one row per experiment, plus one shared raw-WRF baseline, run:

    python scripts/summarize_afm_evaluations.py --runs-root runs/comparison_001

This writes `runs/comparison_001/method_scores.csv`. By default only complete
2022 evaluations are collected. `--include-partial` allows partial evaluations,
but methods must still share the same date list and raw-WRF baseline.

To evaluate stored ensembles again, without repeating training or inference:

    python scripts/evaluate_afm_ensemble_criteria.py \
      --inference-dir PATH_TO_INFERENCE --arrays-dir PATH_TO_ARRAYS

The evaluator defaults to `--split test` (2022) and excludes cached dates from
other years. Inference forwards its own split to evaluation automatically.

`--reuse-afm-criteria` reuses existing AFM MSE/ES/VS values while always
recomputing CRPS and its maps. Omit that option to recompute all scores.
Once inference starts in a running process, changing its source does not
replace that process's already loaded code. All-year inference and 365 daily
figures increase the work required within the site's 24-hour job limit.

## Validation

    python -m unittest discover -s tests -p test_ensemble_crps.py -v

Tests compare sorted CRPS with its explicit pairwise definition, check the
deterministic limit, preserve spatial indexing, distinguish arithmetic means
from medians, exercise cached-score reuse, reject mismatched date sets, and
run a synthetic full-calendar evaluation. Map rendering is mocked in unit
tests; real Cartopy rendering is separately checked with synthetic Taiwan data.

CRPS formula reference: ECMWF's AIFS-CRPS research paper,
https://www.nature.com/articles/s44387-026-00073-7.
