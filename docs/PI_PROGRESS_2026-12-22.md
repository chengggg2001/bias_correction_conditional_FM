# PI progress: full-grid WRF-conditioned rainfall flow

Recorded local-artifact snapshot: **2026-12-22 17:12 CST**. Live job state can change.

| Experiment | Job ID | Frozen code | Last saved epoch at this check |
|---|---|---|---:|
| WRF-based informative | 65036 | `4cca39a` | 86 |
| Standard Gaussian uninformative | 65037 | `4cca39a` | 87 |

Both local run_status files indicate running at this check. These are
training progress records, not completed forecast results. Old land-only jobs
65032/65033 were replaced; the submission ledger confirms their absence from
the active queue before the new jobs were accepted.

The new dataset retains all 4800 WRF cells, including valid information where
TCCIP is unavailable. It has shape `[15706,41,80,60]`; dynamic state and target
missingness make a 43-channel velocity input. Rainfall is log(0.1+r), without
z-scoring; the 20 other variables use full-grid training observed mean/std.
Each variable's missing01 derives from its own raw missingness. The target mask
limits loss and scoring, not WRF context.

The 2,049,697-parameter velocity encoder-decoder has three down/up stages,
time embeddings and skips. Two Gaussian starts use standard normal or WRF
log mean with frozen training global log-MSE=2.8519295291. RK4 generation is
100 steps, default ensemble size 1000. See [method](LOG_RAIN_FLOW.md),
[experiments](EXPERIMENTS.md) and [dataset](../DATASET.md).

Eight automated tests passed. Real-data preflight passed both priors' backward,
checkpoint reload and short RK4 checks. The data audit includes full-population
statistics and seven-date raw/readback comparisons. All original source checksums
matched prior provenance. Dataset schema: `log_rain_flow_full_grid_v2`.

Still pending: trained-checkpoint selection, full-year generation, complete
MSE/ES/VS/CRPS/calibration evaluation integration, and original daily-window/time-zone
verification. Feature-name metadata is missing for exact U/V/Z slot levels.
No new predictive ranking or significance claim is made. The zero-point-mass
randomization question is a future experiment.

[English LaTeX report](pi_report/main.tex) includes the architecture diagram,
GitHub link and reproduction examples. The training commit remains `4cca39a`;
a new documentation commit does not change the already-running source archive.
