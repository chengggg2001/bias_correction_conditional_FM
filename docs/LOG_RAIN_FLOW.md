# Current method: full-grid WRF-conditioned log-rainfall flow

The current implementation uses all WRF grid cells. Read [the dataset contract](../DATASET.md)
and [the two experiment definitions](EXPERIMENTS.md) alongside this page.

## Inputs and transforms

Model tensors use `[B,C,H,W]=[B,C,80,60]`. WRF conditions have 41 channels:
log daily rain, followed by twenty `(standardized value, missing01)` pairs.
Training statistics are fitted on all observed training WRF grid cells.
Raw missingness is per-variable (nonfinite or <=-900), not the TCCIP mask.
The complete `[15706,41,80,60]` conditions are retained on disk, including
valid sea context. Rain and target log arrays already contain `log(0.1+r)`;
the full-grid loader performs no additional log transform.

The velocity input is `[x_t, TCCIP_missing01, WRF_41]`, totaling 43 channels.
TCCIP missing01 is a fixed target-availability indicator. It does not erase
WRF. The state is zero-padded where targets are unavailable; loss and scores
are computed at 1412 target-observed locations. Time is supplied separately.

## Architecture

`LogRainVelocityUNet` has 2,049,697 trainable parameters. Its encoder uses
widths 32/64/128/256 and average-pools 80x60 -> 40x30 -> 20x15 -> 10x7.
Decoder blocks bilinearly resize to exact skip dimensions, concatenate skips,
and restore 80x60. Each block has two 3x3 convolutions with GroupNorm/GELU,
followed by dropout 0.1. Separate MLP embeddings of time are added at all four
encoder levels. A 1x1 convolution outputs one velocity channel.

## Priors, path and fitting

- `uninformative`: independent N(0,1) on target-valid cells.
- `wrf_global`: independent N(log(0.1+WRF), sigma^2), with frozen training-only
  global log residual MSE sigma^2=2.8519295291, sigma=1.6887656821.

Both velocity networks condition on WRF. The informative MSE is an uncentered
residual second moment (including bias), using all training dates and observed
TCCIP cells. No validation/test targets, daily target lookup, adaptive variance,
spatial variance table or EMA update is used.

For each case, one Gaussian start and observed endpoint are shared by eight
Uniform(0,1) times. Train on x_t=(1-t)x_0+t*x_1 with target x_1-x_0, using
mean squared velocity error on target-valid cells. Terminal noise is zero.
Both experiments use seed 42, AdamW (lr=0.001, weight decay=1e-5), cosine decay
to 0.01 of the initial LR, batch 32, up to 3000 epochs and patience 100.
Validation uses eight freshly sampled MC replicates per epoch; lowest
validation FM loss selects best.pt. Do not rank the two priors by absolute
FM loss alone: their regression targets differ.

## Generation and research motivation

RK4 uses 100 steps (400 velocity evaluations) and defaults to 1000 members
per date. Integration remains in log space; only the endpoint becomes
max(exp(x)-0.1,0) physical rain. Intermediate log states are not clipped.

The current baseline does not randomize zeros. A future experiment will
investigate rainfall's point mass at zero and alternative randomization.
Earlier global-scale experiments reportedly showed underdispersion; a dry-case
dominated common scale is a hypothesis, not a causal conclusion or a new
full-grid model result.

## Status and limitations

Full-grid jobs 65036/65037 use frozen revision `4cca39a`; old land-only jobs
65032/65033 were replaced. See the [dated snapshot](PI_PROGRESS_2026-12-22.md).
Training is underway at that check; full-year predictive results are pending.
The 24-hour jobs do not automatically resume or automatically run inference
or evaluation. The [pipeline entry](PIPELINE.md) can now connect generation and all five
metrics automatically; the original jobs require those follow-up stages.
The [evaluation guide](EVALUATION.md) specifies the implemented estimators.
Original accumulation-window/time-zone alignment still needs verification.

Use the [Slurm guide](SLURM.md) on the current cluster, or the
[migration guide](MIGRATION.md) on another account. Legacy v1 loaders remain
for old artifacts; they must not be confused with full-grid v2 data.
