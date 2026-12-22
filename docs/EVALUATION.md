# Current full-grid experiment evaluation protocol

Training jobs 65036/65037 do not run inference or evaluation automatically.
The new inference script writes physical-rainfall samples and targets, means
and standard deviations. Interfaces to the existing complete evaluator must
still be checked and integrated. No new full-year predictive result is
claimed in this documentation.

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

Physical coverage uses inclusive central intervals with linear sample
quantiles. Zero ties can produce nonzero coverage at nominal zero. Historical
fractional-weighted zero-boundary coverage is a separate convention; which
one is primary in the final table remains to be fixed. Randomized empirical
PIT can be supplementary, with a recorded seed. Pooled calibration alone does
not establish conditional or location-wise calibration.

## Pending work

1. Verify evaluator compatibility with `log_rain_flow_inference_v1` outputs.
2. Compute all five metrics consistently, preserving dates, mask and targets.
3. Store settings, estimator versions, RNG seeds, code/data/checkpoint hashes.
4. Produce comparison tables, spatial CRPS, calibration and case-study plots.
5. Investigate zero-mass randomization as a separately identified method.

Historical scores came from different input/architecture versions and do not
validate the new full-grid model. Only one training seed is currently used;
FM losses across different priors are not direct predictive comparisons.
Original daily accumulation-window/time-zone alignment also remains to verify.

The [historical evaluator reference](legacy/EVALUATION.md) describes existing
scripts and outputs, not a guaranteed ready-to-run new full-grid pipeline.
