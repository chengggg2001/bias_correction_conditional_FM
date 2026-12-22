> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# Dataset inventory

The current local dataset is `data/arrays_1980_2022/` (about 155 GB).
Data arrays and weights are excluded from Git. Transfer them separately.
The period is 1980-01-01 through 2022-12-31 (15,706 days).
Training uses years through 2020; validation uses 2021; 2022 is held out.

## Current 21-channel AFM comparison

Use `--wrf-input wrf_regridded --wrf-rain-transform log`. Required training files:

- `dates.npy`
- `tccip_005_vector.npy`
- `tccip_005_valid_mask.npy`
- `wrf_21ch_xesmf_bilinear_float16.npy`

The 21-channel array remains raw on disk. The loader log-transforms RAINNC
(channel 0) and standardizes the other 20 channels. Mean/std statistics are
estimated from 128 evenly spaced training days by the existing trainer and
saved with the run/checkpoint. No validation/test days enter those statistics.
The target rain is transformed inside the training loss. Missing inputs are
filled with zero after transformation. No 35-channel array is needed for this
comparison. Inference additionally needs coordinates and WRF comparison rain
as described below.

## Optional prepared grouped AFM training

For the example configuration (grouped encoder, preprocessed inputs), training
loads these files from the directory supplied with `--arrays-dir`:

- `dates.npy`
- `tccip_005_vector.npy` (daily rainfall at 1,412 valid cells)
- `tccip_005_valid_mask.npy` (80 x 60 grid)
- `wrf_35ch_xesmf_bilinear_zero_normalized_float16.npy`
- `wrf_35ch_xesmf_bilinear_zero_normalized_stats.npz`

Inference/plots additionally use grid coordinates such as
`tccip_005_lat.npy` and `tccip_005_lon.npy`; some evaluation scripts also
need `wrf_regridded_full_grid.npy`. Other encoder modes use different WRF
arrays. Transfer the full directory initially if storage permits.
Keep all metadata JSON files with the arrays for provenance.

## Other arrays

`metadata.json` in the data directory describes native WRF and TCCIP arrays,
variables, masks, shapes, and derived products. Native arrays and intermediate
regridding products are retained locally for preprocessing workflows.

## Historical raw catalog

Earlier documentation described a symlink-based `data/raw_1980_2022/`
NetCDF catalog and `scripts/build_raw_dataset_catalog.py`. Neither is present
in this checkout. The prepared arrays are the current migration source;
this repository does not include a complete raw-data reconstruction pipeline.
