# Current full-grid experiment evaluation protocol

Training jobs 65036/65037 do not run inference or evaluation automatically.
The end-to-end entry now connects training, generation and evaluation; see
[PIPELINE.md](PIPELINE.md). `evaluate_log_rain_flow.py` validates matching data,
dates, units, checkpoint provenance and per-day file hashes, then writes
comparison CSV/LaTeX, rainfall maps, CRPS maps and calibration plots. It has
passed a synthetic end-to-end CPU integration test; trained full-year results
are still pending. The original training-only jobs need follow-up stages.

## Shared cases and units

Use all 365 dates of 2022 and the same 1412 TCCIP-observed positions. This
produces 515380 date-location cases. Score in physical mm/day after endpoint
conversion `max(exp(x)-0.1,0)`. Do not score log values as physical rainfall.
Average daily scores with equal date weights. Raw physical daily WRF is the
shared baseline. All forecast members for a case must come from that date;
never pool members across dates or locations to compute pointwise scores.

## Metrics and estimator conventions

| Metric | Current intended convention |
|---|---|
| MSE | Square error of the physical-space ensemble mean; average over dates/locations, units (mm/day)^2 |
| Pointwise CRPS | Empirical ensemble estimator with pair denominator M^2; retain per-date/location scores and temporal-mean maps |
| Energy Score | RMS-scaled spatial Euclidean norm; 50000 Monte Carlo distinct-member pairs/date for spread, recorded RNG convention |
| Variogram Score | p=0.5; latitude-longitude Euclidean cutoff=0.25 degrees; normalized inverse-distance weights; finite-ensemble variance/M correction |
| Marginal calibration | Per-case central intervals at 101 coverage levels, pooled case coverage; identify physical vs zero-tie-weighted versions separately |

The finite-ensemble-corrected VS can be negative and differs from ordinary
plug-in VS. Empirical CRPS is not fair CRPS. RMS-scaled ES differs numerically
from unscaled Euclidean ES. These distinctions must be recorded in reports.

The pipeline reports physical calibration area as the primary calibration
metric; it does not substitute historical zero-tie-weighted coverage.
Physical coverage uses inclusive central intervals with linear sample
quantiles. Zero ties can produce nonzero coverage at nominal zero. Historical
fractional-weighted zero-boundary coverage is a separate convention; the historical weighted variant is supplementary and not in this table. Randomized empirical
PIT can be supplementary, with a recorded seed. Pooled calibration alone does
not establish conditional or location-wise calibration.

## Outputs and remaining work

The pipeline writes `comparison.csv`, `comparison.md`, `comparison.tex`,
`daily_metrics.csv`, `calibration.csv`, `mean_crps.png`, `calibration.png`,
`daily_metrics.png`, per-model/date rainfall maps and `report.html`.
Calibration area is the exact integral of the absolute piecewise-linear
coverage deviation. Full-year runs require all 365 dates; explicit partial
smoke tests are labeled as such. Source/data/checkpoint/sampling provenance
is saved. See [the pipeline guide](PIPELINE.md) for commands.

Trained full-year generation and evaluation still need to run. Multi-seed
robustness, future zero-mass treatments and original daily-window/time-zone
verification remain separate research tasks.

Historical scores came from different input/architecture versions and do not
validate the new full-grid model. Only one training seed is currently used;
FM losses across different priors are not direct predictive comparisons.
Original daily accumulation-window/time-zone alignment also remains to verify.

The [historical evaluator reference](legacy/EVALUATION.md) describes existing
scripts and outputs, the current pipeline entry is documented separately in PIPELINE.md.
