> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# 43-channel conditional log-rainfall flow (2026-12-22)

This version implements the agreed input and velocity architecture. Legacy
VelocityCNN and the historical experiments retain their original behavior.

## Data and model contract

All model states, training targets, Gaussian priors and ODE integration are in
`log(0.1 + rainfall_mm_day)`. Zero rain maps to `log(0.1)`; this version applies
no randomization to zeros. A future zero-randomization experiment is a separate
data/method variant motivated by rainfall's point mass at zero.

The WRF condition has 41 channels: daily RAINNC, then twenty interleaved
`(train-standardized value, missing01)` pairs. The builder reads missingness
from the original unfilled WRF array: nonfinite values or the existing <=-900
sentinel are missing. Missing value channels are filled with zero. Observed
values standardized to zero keep missing01=0. Each variable, including a
partially missing pressure-level field, has its own missing channel.

On disk, conditions have shape `[days,41,1412]`; the loader reconstructs
`[B,41,80,60]` on the fixed TCCIP domain. It converts only WRF rain to log
space, exactly once. The other twenty values are already train-standardized.
Outside the domain, predictor values are zero and missing indicators are one.
This retains the previous land-domain conditioning scope; it does not add
off-domain WRF context. Original targets remain in physical units on disk.

The actual 43-channel model tensor is assembled at each flow time:

1. Current log-rainfall state x_t (not the observed truth as conditioning).
2. TCCIP missing01: the complement of the fixed valid-grid mask.
3. The 41 WRF channels.

Time is an additional scalar embedding, injected at every encoder level.
The velocity network uses two 3x3 convolutions per block, GroupNorm/GELU,
dropout 0.1 and skip connections. Default widths are 32,64,128,256. Average
pooling gives 80x60 -> 40x30 -> 20x15 -> 10x7. Bilinear resizing to the exact
skip sizes restores 80x60, followed by a one-channel velocity head.

## Two base distributions

- `uninformative`: independent N(0,1) at each valid position.
- `wrf_global`: independent N(log(0.1+WRF), sigma^2), where sigma^2 is the
  global mean squared log-rainfall residual over **all training dates and
  valid locations only**. sigma=sqrt(MSE), not MSE. There is no daily target
  lookup, spatial variance table, conditional variance model or sigma update.

Both use x_t=(1-t)x_0+t*x_1 and regress x_1-x_0 on valid cells, with uniform
time and zero terminal noise. Standard settings retain eight time samples
per pair. Validation selects best.pt using freshly sampled validation FM
loss. It never estimates or updates the prior variance from validation/test
targets. Global MSE is recomputed during data preparation and frozen in
metadata and checkpoint prior payloads.

Generation uses RK4 with 100 steps by default. Intermediate log states are
not clipped. Only the final state is converted with max(exp(x)-0.1,0) for
physical-rainfall output and evaluation.

## Experimental observation and research motivation

The investigator reports underdispersion in marginal-calibration diagnostics
for existing global-RMSE experiments. A possible explanation is that the
many dry cases dominate the global fit and make the shared scale too small
for rainy cases. This is an observation/hypothesis to investigate, not a new
result of this untrained encoder-decoder or proof of a causal mechanism.
Retain the global-scale baseline to test alternative noise/zero-point-mass
treatments fairly. Marginal pooled calibration alone does not identify the
cause of miscalibration.

## Reproduction

Prepare a **new** directory from the validated daily accumulation dataset:

```bash
python scripts/prepare_log_rain_flow_data.py \
  --base-dir /home/peter102723/test/afm_grid_setup/datasets/daily_accumulation_20261204 \
  --raw-wrf data/arrays_1980_2022/wrf_21ch_xesmf_bilinear_float16.npy \
  --output-dir /home/peter102723/test/afm_grid_setup/datasets/log_flow_41ch_20261222

python -m unittest discover -s tests -p test_log_rain_flow.py -v
python scripts/train_log_rain_flow.py --config configs/log_flow_wrf_global.json --check-only
python scripts/check_log_rain_flow.py --config configs/log_flow_wrf_global.json \
  --output /tmp/log_flow_preflight.json
```

Training uses `scripts/train_log_rain_flow.py --config CONFIG` inside an
allocated CUDA Slurm job. Inference uses
`scripts/infer_log_rain_flow.py --checkpoint BEST_PT --output-dir NEW_DIR`.
New schemas reject legacy data/checkpoints. Training defaults follow the
previous setup (AdamW, lr 0.001, cosine, batch 32, up to 3000 epochs, seed 42);
GPU memory and throughput still need measurement for this larger network.
No Slurm submission is performed by data preparation or CPU preflight.

To freeze the current clean Git revision and prepare both one-GPU jobs:

```bash
python scripts/submit_log_rain_flow.py
```

To push that revision and submit both prepared jobs from a login shell with
GitHub and Slurm access, use `python scripts/submit_log_rain_flow.py --push --submit`.
It records each accepted Job ID, skips previously submitted jobs on retry,
and uses an archived source snapshot so later repo edits cannot change queued
jobs. Resources: defq/basic_iss/basic_qos, one GPU, eight CPUs, 32 GB RAM and
24 hours per job. These are training-only jobs; inference/evaluation follow
separately. A different code revision requires a new experiment directory.

Saved outputs are samples and physical targets. Full-year MSE, ES, VS,
pointwise CRPS and marginal calibration still require the evaluation stage;
the new inference script does not automatically run legacy evaluation tools.
