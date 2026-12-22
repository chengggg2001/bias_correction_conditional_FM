# Current comparison: two initial distributions

Both experiments use the same full-grid WRF conditions, 43-channel velocity
encoder-decoder, training split, optimizer and initialization seed. The only
intended method difference is the base distribution in log-rainfall space.

| Experiment | Initial mean | Initial covariance | Config | Frozen job |
|---|---|---|---|---|
| `wrf_global` (informative) | log(0.1+WRF daily rain) | fixed training global log-MSE * I | `configs/log_flow_wrf_global.json` | 65036 |
| `uninformative` | zero | I | `configs/log_flow_uninformative.json` | 65037 |

Uninformative does not mean unconditioned: **both velocity fields receive all
41 WRF channels on the full 80x60 grid**. There is no learned initial-field
encoder or sigma update. Informative variance is 2.8519295291, standard
deviation 1.6887656821, fitted using only observed training targets.

Shared settings: AdamW; lr=0.001; weight decay=1e-5; cosine minimum ratio 0.01;
batch=32; eight times per case; dropout=0.1; maximum=3000 epochs;
early-stop patience=100; seed=42. Validation selects by fresh MC FM loss.
Generation defaults to RK4 100 steps and 1000 ensemble members/date.

Data schema is `log_rain_flow_full_grid_v2`. WRF rain and TCCIP targets are
already log-transformed on disk; 20 other WRF variables are standardized
on all observed full-grid training values. TCCIP masks loss, not WRF context.

The full-grid runs were frozen at commit
`4cca39a8c5d76125028398b540e11141c5bd0e88`. Later documentation revisions
must not be substituted for that recorded run provenance. Old land-only
43-channel jobs 65032/65033 and the older 41-run grid are historical.
Full-year scores are pending. Compare forecasts with physical-space MSE,
ES, VS, pointwise CRPS and marginal calibration, not absolute FM losses.

See [method](LOG_RAIN_FLOW.md), [submission](SLURM.md), and
[historical comparisons](legacy/EXPERIMENTS.md).
