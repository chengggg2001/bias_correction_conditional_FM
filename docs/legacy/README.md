> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# Downscaling Task

WRF-to-TCCIP daily downscaling with CNN/U-Net encoders and flow-matching
velocity models. Data cover 1980–2022. Code is versioned separately from
large data arrays, checkpoints, and experiment outputs.

## Start here

- [Slurm and account migration](../SLURM.md): clone/pull, rsync data, prepare maps, and submit the 41 experiments under basic or PI QoS.
- [Evaluation criteria](../EVALUATION.md): per-location CRPS maps and full-year mean Energy Score.
- `configs/afm.comparison_grid.json`: the current 41-run hyperparameter grid.
- [Migration and GitHub guide](../MIGRATION.md): C → GitHub → B workflow.
- [Dataset inventory](../../DATASET.md): actual arrays and training requirements.
- `model/`: encoder and velocity model definitions.
- `scripts/`: preprocessing, training, inference, evaluation, and plotting.
- `tests/`: numerical checks for AFM training and sampling controls.
- `configs/afm.example.sh`: editable training configuration example.
- `environment.yml`, `env/requirements-training.txt`: core environment.

Primary AFM entry points: `scripts/train_cnn_afm_mlp.py` and
`scripts/infer_cnn_afm_mlp.py`. Legacy/baseline training entry points remain
available to preserve existing experiment and checkpoint compatibility.
Run Python commands from the repository root in the activated environment.
The current PRO 6000 deployment uses Python 3.12 and PyTorch 2.7.1 with CUDA 12.8.

## Current 41-run experiment grid

| Initial mean | Velocity | Penalty lambda | Encoder dropout | Velocity dropout | Runs |
| --- | --- | --- | --- | --- | ---: |
| WRF | unconditional | 0 | n/a | 0, 0.1, 0.2 | 3 |
| WRF | WRF-conditioned | 0 | n/a | 0, 0.1, 0.2 | 3 |
| WRF encoder | unconditional | 0, 0.2, 0.5, 1 | 0, 0.1 | 0, 0.1 | 16 |
| WRF encoder | WRF-conditioned | 0, 0.2, 0.5, 1 | 0, 0.1 | 0, 0.1 | 16 |
| Zero | WRF-conditioned | 0 | n/a | 0, 0.1, 0.2 | 3 |

All combinations use beta=0.9, maximum 3000 epochs, batch size 32, eight
training time samples, and both learning rates 0.001 with cosine decay to
0.00001. Train/validation MC evaluation is recomputed every epoch, with eight
draws per field. Sigma updates remain every 10,000 optimizer steps.
Post-training inference uses RK4 with 100 steps and 1000 members for all
365 test dates in 2022, including dry days. Paths resolve inside the current
checkout, so a different Linux account does not need Peter's home directory.

```bash
python scripts/run_afm_grid.py --dry-run
python scripts/submit_afm_slurm.py --profile pi --prepare-only
```

The second command generates 41 individual sbatch files without submitting.
Use `--profile basic` for the assistant's basic account; actual submission
requires an account authorized for the selected Slurm profile.

## Five model comparisons

Use independent `--initial {wrf,wrf_encoder,noise}` and
`--velocity-condition {none,wrf}` options. `noise + none` is rejected.
See [experiment definitions and commands](../EXPERIMENTS.md).
`--wrf-input` selects the WRF representation (`--encoder-model` remains an alias).
Only `initial=wrf_encoder` builds a learned encoder.

## AFM training and sampling controls

Run commands from the project root with the training environment activated.

- Training: `scripts/train_cnn_afm_mlp.py --train-time-samples 8` independently
  samples eight Uniform(0,1) times per (WRF, rainfall) pair. Each pair shares
  one encoder output and Gaussian-noise start. Velocity losses are averaged
  over pairs and times; the encoder penalty is counted once. Default: 8.
  The velocity-network batch and activation memory scale with this count.
- Inference: `scripts/infer_cnn_afm_mlp.py --checkpoint PATH --sampler rk4 --steps 10`.
  Supported methods: `euler` (default) and `rk4`, case insensitive.
  Default steps: 32. The old `--euler-steps` option remains an alias.
  RK4 uses four velocity evaluations per step; Euler uses one.
  Metadata records sampler, steps, and NFE per generated member.
- Training with `--inference-next` and `scripts/run_afm_sweep.py` accept
  `--sampler` and `--steps`; sweep also forwards `--train-time-samples`.
- Training loaders enable CUDA pinned memory and persistent workers by default.
  Control with `--[no-]pin-memory`, `--[no-]persistent-workers`,
  `--num-workers`, and `--prefetch-factor` (default 2).
  Persistence/prefetch apply only with positive worker counts.
- Evaluation uses independent uniform time draws, with its existing
  `--mc-eval-samples` option, separate from training time samples.

## Pipeline inspection (2026-10-28)

Removed per-batch/per-draw scalar reads in training, Monte Carlo evaluation,
 and sigma-RMSE estimation. Metrics accumulate on the GPU and are read after
 the loop, reducing host/device synchronization. Existing prepared float16
 inputs already avoid per-sample CPU normalization.

A short probe on the A6000, batch size 64, prepared grouped inputs, warmup
 3 batches followed by 20 measured batches, measured combined data loading
 and transfer (no model computation), with CPU intra-op threads set to 4:

| Workers | Pinned | Milliseconds/batch |
| --- | --- | --- |
| 0 | no | 16.90 |
| 2 | no | 8.76 |
| 2 | yes | 8.59 |
| 4 | yes | 6.61 |
| 8 | yes | 6.28 |

These are short, cache-dependent measurements, not end-to-end training speedups.
Four workers are a reasonable starting point. Low GPU utilization alone does
not establish a CPU bottleneck: small kernels, mask indexing, synchronization,
checkpoint writes, and periodic evaluation also interrupt GPU work. A full
training profiler is still needed to attribute their relative cost.

Validation: multi-time loss and encoder-gradient equivalence to averaged
single-time losses; Euler/RK4 integration against dx/dt=x; invalid-step guard;
a CUDA grouped-CNN training smoke run with K=3 and two training batches.
The CUDA smoke run also passed after switching to independent uniform
training and evaluation times. Unit tests can be run with:
`conda run -n lab python -m unittest discover -s tests -v`.

## Detailed timing

Add `--profile-timing` to the training command for a short diagnostic run.
This prints `[timing]` rows and appends `timings.jsonl` in the output directory:
seconds, call count, and mean milliseconds per call for data wait, transfer,
encoder, flow construction, velocity (including grid conversion), loss,
backward, optimizer, each MC split, history and checkpoint writes.
Initial sigma estimation and scheduled sigma passes are timed when they occur.
Data-wait time is consumer waiting, not total background worker CPU time.
The final summary plots are outside the epoch timings.

This mode synchronizes CUDA at stage boundaries and removes normal CPU/GPU
and transfer overlap. Use it to locate costs, not to claim normal epoch speed.
Concurrent GPU jobs also contaminate timings. Existing running processes do
not pick up source changes; this option applies to newly launched runs.

## CNN flow on spatial grids

The CNN path retains `[B, 1, H, W]` encoder outputs, Gaussian-noise starts,
and intermediate states on the grid. Training uses
`x0 = where(M, encoder(WRF) + sigma * noise, 0)` and
`xt = where(M, t * x1 + (1-t) * x0, 0)`.
Each pair shares its grid noise across its K independently uniform times.
Velocity MSE and encoder penalty average over valid cells only, discarding
invalid values before subtraction. They do not average over padded cells.

Targets are still stored as vectors on disk and unpacked once per batch.
CNN Euler/RK4 integration also stays on-grid and exports valid-cell vectors
only at the output boundary. MLP retains its original vector path.
Existing model weights remain compatible. Full-grid noise draws change the
random-number sequence, so an identical seed does not reproduce the previous
vector implementation's samples bit for bit. No end-to-end speedup has yet
been established for this change.
