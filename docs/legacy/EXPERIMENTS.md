> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# Initial field × WRF conditioning comparison

All flow states and targets use the existing `log(0.1 + rain)` coordinates.
Here `r` is WRF RAINNC on the TCCIP target grid, `w` is the multivariable WRF
input, and epsilon is standard Gaussian noise. The five cases are:

| --initial | --velocity-condition | Initial state x0 | Learned encoder |
| --- | --- | --- | --- |
| wrf | none | log(0.1 + max(r, 0)) + sigma_z * epsilon | No |
| wrf | wrf | log(0.1 + max(r, 0)) + sigma_z * epsilon | No |
| wrf_encoder | none | E_theta(w) + sigma_z * epsilon | Yes |
| wrf_encoder | wrf | E_theta(w) + sigma_z * epsilon | Yes |
| noise | wrf | sigma_z * epsilon | No |

`noise + none` is excluded. `wrf` and `noise` allocate no trainable encoder
parameters or encoder optimizer group; their checkpoints have null
`encoder_state` and `cnn_config`. `--encoder-weight` defaults to trained and
only governs `wrf_encoder`; fixed encoders remain available for old workflows.
CNN checkpoints and encoder penalties are rejected for parameter-free initials.

## WRF inputs and conditioning

The comparison launcher and configuration example use `--wrf-input
wrf_regridded`: 21 WRF channels (log RAINNC plus 20 standardized climate
variables), with no appended missing-value mask channels. `initial=wrf_encoder` uses `UNetWRFRegridded` (comparison base
width 16; the class/trainer fallback remains 32 for older commands). The existing 35-channel grouped option remains available but is
not the current comparison default. The historical `--encoder-model` flag
is an alias for `--wrf-input`.
Native `raw` inputs remain supported for the historical unconditioned learned
encoder, but are rejected for the new parameter-free initials and conditioned
velocity because those require alignment with the target grid.

For `initial=wrf`, the parameter-free initial field directly uses the log-rain
channel; the log is applied once, not twice. Other WRF variables do not form
the mean. On loading, channel zero is log(0.1 + max(RAINNC, 0)), while channels
1–20 use training mean/std. Original arrays remain unchanged on disk and retain
their float16 quantization. Legacy standardized-rain inputs remain available
with `--wrf-rain-transform standard`; their initial field undoes normalization
before taking log. Missing values remain filled with zero after transformation.

With `--velocity-condition wrf`, the CNN concatenates the multivariable WRF
input with x_t and the land mask. The MLP projects WRF valid-cell features
into its hidden representation. Conditioning is independent of the initial
mean and stays fixed across sampled times, noise draws and all Euler/RK4
stages. `none` provides only state, flow time and (for CNN) the fixed mask.

## Current dimensions and transforms

There are 15,706 daily samples over 1980–2022 (not all are training samples).
The split is 1980–2020 training, 2021 validation and 2022 test. Stored grids
have H=80, W=60; PyTorch tensors are [B, C, 80, 60].

- Encoder: [B, 21, 80, 60] -> [B, 1, 80, 60].
- Unconditional CNN: concatenates x_t and land mask (2 input channels).
- Conditional CNN: concatenates x_t, land mask and 21 WRF channels (23 inputs).
- Time t is a per-example scalar embedded by an MLP and added to hidden
  features; it is not a broadcast third input channel.
- Target, WRF initial, and channel-zero RAINNC for the encoder/condition
  use log(0.1 + rain). WRF channels 1–20 are standardized. The default trainer
  option is `--wrf-rain-transform log`.
- Missing WRF entries are replaced with zero after transformation. For the
  standardized channels, this represents the training mean. There is no explicit missingness indicator
  in the 21-channel input. The land mask indicates target cells, not WRF
  variable-specific missingness. Missing-value handling remains unchanged
  while model-setting comparisons are prepared.

The current 21-channel CNN comparison has these trainable parameter counts:
encoder (U-Net comparison base width 16): 120,273; unconditioned velocity (width 64,
depth 4): 116,737; 21-channel conditioned velocity: 128,833. Previous size
reports for the 35-channel grouped encoder do not describe this configuration.

## Shared noise scheduler

Let m(w) be the initial mean (WRF log-rain, encoder output or zero). All cases
use the same full-training-set statistic in log-rain units:

```
sigma_current = sqrt(mean_valid_cells_and_training_days((x1 - m(w))**2))
sigma_z <- (1 - beta) * sigma_z + beta * sigma_current
```

By default sigma_z starts at this RMSE. For WRF and zero means, the RMSE is
constant: sigma_z stays constant when initialized this way. The statistic is
cached for these parameter-free means; scheduled EMA updates still occur
without repeated full-data reads. For learned means the statistic is
recomputed as the encoder changes. Existing sigma update interval, beta and
plateau controls are shared. `--base-noise-std` remains a manual initial-value
override; then a fixed-mean scheduler can converge from that value to its RMSE.
Pure-noise initial states are zero-mean Gaussians with this sigma, not always
unit Gaussians. No encoder penalty is reported for WRF or noise initials.

## Run one case

Activate the configured Python environment and run from the project root:

```bash
python scripts/train_cnn_afm_mlp.py \
  --initial wrf --velocity-condition wrf \
  --wrf-input wrf_regridded --velocity-model cnn --encoder-base-channels 16 \
  --arrays-dir /YOUR_DATA/arrays_1980_2022 \
  --output-dir /YOUR_RESULTS/wrf_condition_wrf \
  --epochs 100 --batch-size 32 --num-workers 4
```

The same two options can be placed in `configs/afm.local.sh`. Paths and shared
hyperparameters should be set for B before submission. Lambda penalties only
apply to the encoder cases; use zero for the five-way baseline comparison.

## Preview or run all five

```bash
python scripts/run_afm_comparison.py \
  --arrays-dir /YOUR_DATA/arrays_1980_2022 \
  --output-root /YOUR_RESULTS/comparison_001 \
  --dry-run -- --epochs 100 --batch-size 32 --num-workers 4
```

Remove `--dry-run` to run all five **sequentially** inside a compute allocation.
This script does not submit Slurm jobs. For separate jobs, use the five printed
commands in center-specific submission scripts. Each case gets its own output
directory. `scripts/run_afm_sweep.py` is the older dropout/lambda sweep and
continues to use its original learned-encoder/unconditioned defaults.

Checkpoint metadata records both switches, normalization, architecture,
scheduler and optimizer state. Inference reads those settings automatically:

```bash
python scripts/infer_cnn_afm_mlp.py \
  --checkpoint /YOUR_RESULTS/comparison_001/wrf_condition_wrf/best.pt \
  --arrays-dir /YOUR_DATA/arrays_1980_2022 --sampler rk4 --steps 10
```

Map rendering additionally requires Cartopy and its map data. Inference saves
`initial_mean_valid.npy` in rainfall units, with `encoder_base_valid.npy` kept
as a legacy alias. Old checkpoints without the new switches are interpreted
as `wrf_encoder + none` with standardized WRF rain. Inference automatically
reads `wrf_rain_transform` from new checkpoints and defaults to `standard` for
legacy checkpoints. To resume, supply the original initial/conditioning,
input architecture and rain-transform options with `--resume-checkpoint`.
Legacy standardized-rain CNN/AFM weights require `--wrf-rain-transform standard`
when training or resuming; the trainer rejects an incompatible transform. Checkpoints
include normalization so new regridded inference does not require a separate
normalization file beside the model; the matching prepared input statistics
must still exist with the arrays. The two older standalone encoder noise-plot
scripts target the earlier encoder-specific workflow.

## Validation performed on C

- 13 unit tests, including all five cases for CNN and MLP, gradients, condition
  alignment across multiple times, fixed condition across RK4 stages/chunks,
  and compatibility of unconditioned parameter shapes.
- Synthetic one-epoch CLI training for all five cases, checkpoint reload and
  RK4 sampling; encoder-conditioned and noise-conditioned training resumed.
- CUDA autocast/backward/evaluation/RK4 smoke checks for all five cases with
  both CNN and MLP velocity models.
- Full inference entry point for all five cases with synthetic arrays and map
  rendering mocked. Cartopy map rendering and full real-data runs were not
  exercised by these checks. No formal experiment was launched.

The 21-channel log-rain configuration additionally passed five-case short CLI
training, checkpoint reload, inference and encoder/noise resumption checks.
Rain-transform tests verify log rain, standardization of the other channels,
missing-value filling, prepared-array conversion, and no double log transform.

The current-width CPU pipeline check is reproducible with:

```bash
OMP_NUM_THREADS=2 python tests/smoke_afm_pipeline.py
```

It uses encoder base width 16, velocity width 64/depth 4, temporary synthetic
arrays, one training epoch per variant, checkpoint reload/RK4 sampling, full
inference with map rendering mocked, and encoder/noise resumption checks.
It does not start a formal experiment or alter the real arrays.

Read-only checks on C's real data also verified 15,706 aligned days, a
21 x 80 x 60 WRF grid, 1,412 valid target cells, the 14,976/365/365 date split,
finite normalization statistics from 128 training days, and transformed input
samples at the training endpoints and validation/test starts.
