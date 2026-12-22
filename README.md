# WRF-conditioned Flow Matching for daily rainfall

Generate rainfall ensembles on the TCCIP grid using a time-conditioned CNN
encoder-decoder and full-grid WRF conditions. This is the **current 43-channel,
full-WRF-grid workflow**. The older 41-run AFM grid is historical.

## Current experiments

| Initial distribution | Config | Full-grid Slurm job |
|---|---|---|
| WRF-based informative Gaussian | `configs/log_flow_wrf_global.json` | **65036** |
| Standard Gaussian uninformative | `configs/log_flow_uninformative.json` | **65037** |

Both jobs started from the same frozen code revision
[`4cca39a`](https://github.com/chengggg2001/bias_correction_conditional_FM/tree/4cca39a8c5d76125028398b540e11141c5bd0e88).
These IDs identify the original full-grid experiment, not future submissions.
See the [dated progress snapshot](docs/PI_PROGRESS_2026-12-22.md); live status
comes from Slurm and the run logs. Full-year predictive scores are pending.
Subsequent documentation commits do not change the running source snapshots.

## Method at a glance

- **Conditions:** retain all **80 x 60 WRF grid cells**, including valid sea
  values where TCCIP has no observations. Never apply the TCCIP mask to WRF.
- **41 WRF channels:** log daily rain plus 20 interleaved standardized-value /
  missing01 pairs. Missing01 is determined from each original WRF variable.
- **43 model channels:** current log-rainfall state + TCCIP missing01 + 41 WRF
  channels. Time is a separate embedding; observed targets are not conditions.
- **Rainfall:** WRF and TCCIP both use `log(0.1+r)`. Rainfall is not z-scored.
  The 20 other variables use training-only full-grid observed-value statistics.
- **Velocity:** U-Net-style encoder-decoder, widths 32/64/128/256, three average
  pooling stages and bilinear upsampling with skip concatenation;
  **2,049,697 trainable parameters**.
- **Priors:** `N(0,I)` or `N(log(0.1+WRF), sigma^2 I)` on target-valid cells.
  The informative variance is fixed training-only global log-MSE **2.85193**
  (standard deviation **1.68877**). No daily target lookup or sigma updates.
- **Training:** linear conditional path, masked velocity MSE, eight time draws,
  AdamW, learning rate 0.001 with cosine decay, batch 32, maximum 3000 epochs,
  early-stop patience 100, seed 42, validation-FM-loss checkpoint selection.
- **Generation:** RK4, 100 steps, default 1000 members per date. Integrate in
  log space, then output `max(exp(x)-0.1,0)` in physical rainfall units.
- **Evaluation:** ensemble-mean MSE, Energy Score, Variogram Score, pointwise
  CRPS and marginal calibration. The end-to-end entry produces all five criteria and maps automatically;
  the original training-only jobs need the follow-up pipeline below.

Train: 1980-2020; validation: 2021; test: 2022. TCCIP has 1412 observed cells;
WRF retains all 4800 grid cells. Daily rain arrays are used for both products,
but the original accumulation-window/time-zone convention is not yet verified.

## Start here

1. [Full method and data contract](docs/LOG_RAIN_FLOW.md)
2. [Dataset inventory, transformations and audit](DATASET.md)
3. [The two experiments](docs/EXPERIMENTS.md)
4. [Slurm submission, logs and cancellation](docs/SLURM.md)
5. [Reproduce on another account or machine](docs/MIGRATION.md)
6. [Evaluation definitions and remaining work](docs/EVALUATION.md)
7. [English PI report with a TikZ architecture diagram](docs/pi_report/main.tex)

## End-to-end: one command, tables and images

For the existing training jobs, add generation and evaluation without retraining:

```bash
python scripts/run_log_rain_flow_pipeline.py \
  --output-dir /home/peter102723/test/afm_grid_setup/experiments/log_flow_full_grid_20261222_e2e \
  --skip-training --after-training 65036 65037 --slurm
```

For a completely new pair, omit --skip-training/--after-training and choose a
fresh --output-dir. Slurm afterok dependencies automatically connect training,
generation and evaluation; the original two training jobs are not modified.
The final `evaluation/report.html` links to comparison CSV/LaTeX, five metrics,
calibration/CRPS plots and daily rainfall maps. See [the pipeline guide](docs/PIPELINE.md)
for output inventory, resources, preparation-only mode and recovery limits.

## Quick check without research data

Use Python 3.12 and an appropriate PyTorch build. The recorded core versions
are PyTorch 2.7.1, NumPy 1.26.4 and Matplotlib 3.10.6.

```bash
python -m unittest discover -s tests -p 'test_*log*flow*.py' -v
```

These tests run on CPU without WRF/TCCIP arrays. Code and configurations are
in Git; arrays, checkpoints and results must be obtained separately. Access
to a private repository also requires GitHub permission.

## Real-data preflight on the current cluster

```bash
python scripts/train_log_rain_flow.py --config configs/log_flow_wrf_global.json --check-only
python scripts/check_log_rain_flow.py --config configs/log_flow_wrf_global.json --output /tmp/full_grid_preflight.json
```

The configs point to `log_flow_full_grid_20261222` (schema
`log_rain_flow_full_grid_v2`), with condition shape `[15706,41,80,60]`.
See the migration guide before running these commands on another machine.

## Code entry points

| Purpose | File |
|---|---|
| Full-grid preparation | `scripts/prepare_full_grid_log_flow_data.py` |
| Tables, sample tensors and plots | `scripts/audit_full_grid_log_flow_data.py` |
| Loader and two Gaussian priors | `model/log_flow_data.py` |
| Velocity encoder-decoder | `model/LogRainFlow.py` |
| End-to-end entry | `scripts/run_log_rain_flow_pipeline.py` |
| Training | `scripts/train_log_rain_flow.py` |
| Generation | `scripts/infer_log_rain_flow.py` |
| Tables and images | `scripts/evaluate_log_rain_flow.py` |
| Frozen source / Slurm launcher | `scripts/submit_log_rain_flow.py` |

Do not use `prepare_log_rain_flow_data.py` for new full-grid data: that older
builder stores only TCCIP-valid positions. Historical code remains for old
checkpoints and artifacts, and is documented under [docs/legacy](docs/legacy/INDEX.md).
