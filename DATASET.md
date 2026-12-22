# Current dataset: complete WRF grid

Schema: `log_rain_flow_full_grid_v2`. Local prepared directory:

```text
/home/peter102723/test/afm_grid_setup/datasets/log_flow_full_grid_20261222
```

The data cover 15,706 dates (1980-01-01 through 2022-12-31).
Train/validation/test contain 14,976 / 365 / 365 dates (1980-2020 / 2021 / 2022).
All 4800 WRF cells are retained. TCCIP observations cover 1412 cells; the
remaining 3388 cells are target-unobserved, not automatically WRF-missing.

## All dataset files

| File | Shape / meaning |
|---|---|
| `wrf_conditions_full_grid.npy` | `[15706,41,80,60]`, float32, about 12.36 GB; model-ready WRF conditions |
| `wrf_regridded_full_grid.npy` | `[15706,80,60]`, unchanged physical WRF daily rainfall |
| `tccip_005_vector.npy` | `[15706,1412]`, unchanged physical TCCIP rainfall |
| `tccip_log_valid.npy` | `[15706,1412]`, model-ready log TCCIP |
| `tccip_005_valid_mask.npy` | `[80,60]`, bool, true=target available |
| `tccip_domain_missing01.npy` | `[80,60]`, uint8, one=target unavailable |
| `tccip_005_lat.npy`, `tccip_005_lon.npy` | `[80]`, `[60]` coordinates |
| `dates.npy` | `[15706]`, daily calendar |
| `normalization.npz` | 20 training-only full-grid observed means/stds/counts, source indices, ddof=0 |
| `split_indices.npz` | Explicit training, validation and test index arrays |
| `metadata.json` | Schema, provenance, labels, global log-MSE and file hashes |
| `build_status.json` | Completion status and metadata hash |

## Transforms and channel order

WRF channel 0 is already `log(0.1+daily_rain_mm_day)`. The other 40 channels
are `(value_1,missing_1,...,value_20,missing_20)`. Each value is standardized
using **all observed training grid cells**, then filled with zero only where
that variable is missing. Missing01=1 means a raw nonfinite or <=-900 sentinel
value; it is independent of target availability. An observed standardized
zero has missing01=0. Rainfall is never standardized.

The full-grid loader returns these tensors directly: it does not reconstruct
WRF from target-valid vectors, mask WRF with TCCIP, restandardize, or log again.
The 43-channel input is assembled dynamically from x_t, TCCIP missing01 and
these 41 conditions. Target loss and global prior MSE still use only observed
TCCIP locations; missing targets are not invented offshore.

The physical rain arrays are treated as daily accumulations in mm/day. The
previous 21-channel source rain differs by approximately 24x and is **not**
the rain source for this version. Exact original daily-window/time-zone
alignment remains unverified; numerical scale checks alone cannot prove it.

## Rebuild and inspect

The source directory needs the original full-grid 21-channel WRF array,
the physical daily WRF array, dates, original TCCIP vectors, mask and coordinates.
The repository does not supply a complete raw NetCDF reconstruction pipeline.
Use a fresh destination; existing datasets are never overwritten.

```bash
python scripts/prepare_full_grid_log_flow_data.py \
  --source-dir /path/to/arrays_1980_2022 \
  --output-dir /path/to/NEW_full_grid_dataset
python scripts/audit_full_grid_log_flow_data.py \
  --dataset-dir /path/to/NEW_full_grid_dataset
```

The audit directory contains `README_zh.md`, `file_inventory.csv`,
`channels_43.csv`, `variable_statistics.csv` (all splits, target-observed and
unobserved areas), `normalization.csv`, full-day raw-to-model CSV,
43-channel example tensors, seven-date readback checks and channel plots.
The example state uses seed 42 and t=0.5; it is not a trained prediction.

U/V/Z slot-to-pressure-level names are not inferred: the original
`wrf_feature_names.npy` is absent. Source indices and group labels are retained
until authoritative feature metadata is supplied. Other predictor units are
also not explicitly documented in the available metadata.

Arrays and model weights are excluded from Git. Transfer the complete
prepared directory, including metadata. Source and copied physical-array
hashes were checked against pre-existing provenance. See
[the migration guide](docs/MIGRATION.md) for changing local paths.

Historical inventories: [legacy dataset documentation](docs/legacy/DATASET.md).
