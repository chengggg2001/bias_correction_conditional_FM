# One entry for training, generation, tables and images

`scripts/run_log_rain_flow_pipeline.py` orchestrates the three stages; the
individual training, inference and evaluator scripts remain usable separately.
The end-to-end entry handles both initial distributions and a shared raw-WRF
baseline. It freezes source files/configs, selects immutable best checkpoints,
and records data and sampler provenance. Data must already be prepared.

## Continue the two existing training jobs (no retraining)

From the activated cluster environment:

```bash
python scripts/run_log_rain_flow_pipeline.py \
  --configs configs/log_flow_wrf_global.json configs/log_flow_uninformative.json \
  --output-dir /home/peter102723/test/afm_grid_setup/experiments/log_flow_full_grid_20261222_e2e \
  --skip-training --after-training 65036 65037 --slurm
```

This submits exactly three follow-up jobs: informative generation after job
65036 succeeds, uninformative generation after job 65037 succeeds, and shared
evaluation after both generation jobs succeed. It does not alter or cancel
those training jobs. Keep IDs in config order. Source run_status must indicate
completed when generation begins; a still-running or failed training run is
not evaluated just because best.pt exists. If the old jobs have already left
Slurm's dependency-retention window, omit --after-training only after checking
that both training directories have completed status and best.pt.

## A new experiment from start to finish

```bash
python scripts/run_log_rain_flow_pipeline.py \
  --output-dir /absolute/path/to/NEW_pipeline --slurm
```

The default configs are informative then uninformative. The entry submits
five jobs with afterok dependencies: two training, two generation, one shared
evaluation. Training paths are changed to NEW_pipeline/training/<prior>, so
existing training results are not overwritten. Sampling defaults: RK4 100
steps, 1000 members, chunk 32; ES spread uses 50000 distinct pairs/date.

Use `--slurm --prepare-only` to inspect scripts without submitting. The later
submission must repeat the same arguments and add `--resume` because a plan
already exists. `--resume` validates the original request and frozen files,
and skips already-recorded Slurm submissions rather than submitting duplicates.
Do not re-add --prepare-only when you intend to submit.

Cluster defaults are defq/basic_iss/basic_qos, eight CPUs, 32 GB, 24 hours per
stage; train/generation each request one GPU. Evaluation is CPU-only on the
selected partition. If your site disallows CPU-only jobs on this partition,
submit the evaluation script on an appropriate partition. Use --partition,
--account, --qos and --time-limit to adapt resources. Config and dataset paths
must also be adapted on another machine; see MIGRATION.md.

Inside an existing allocated CUDA Slurm job, omit --slurm to execute the
same stages sequentially. This shares that allocation's wall-time budget.
Separate Slurm stages are preferable for full-year workloads. No full pipeline
has been timed on GPU; exceeding a stage's wall-time stops downstream afterok
jobs. There is no automatic continuation of interrupted training.

## Final deliverables

```text
NEW_pipeline/
  pipeline_plan.json          # settings, source/config/data provenance
  source/                    # frozen Python source and source manifest
  checkpoints/<prior>/       # immutable selected best.pt and selection metadata
  inference/<prior>/         # physical rainfall ensembles, per-day hashes
  states/                    # stage running/completed/failed records
  logs/                      # Python logs and Slurm stdout/stderr
  slurm_jobs.json             # accepted Job IDs and dependencies, Slurm mode
  evaluation/
    report.html              # open locally; links to all output tables/maps
    comparison.csv           # raw WRF + informative + uninformative
    comparison.md
    comparison.tex           # table fragment, requires booktabs
    daily_metrics.csv
    calibration.csv
    mean_crps.png
    calibration.png
    daily_metrics.png
    rainfall_maps/<prior>/YYYY-MM-DD.png
    <method>_daily_crps.npy
    evaluation_manifest.json
```

The final table includes ensemble-mean MSE, RMS-scaled ES, corrected VS,
pointwise empirical CRPS, and **physical central-interval calibration area**.
This explicitly chooses physical coverage for the new pipeline; historical
zero-boundary weighted calibration is not silently mixed in. Calibration
area integrates the absolute piecewise-linear coverage-minus-diagonal curve.
Scores use physical rain, identical dates and target locations. Full-year
results require all 365 days of 2022. Other date sets are rejected unless
explicitly enabled for a partial smoke test.

Every date/model gets a rainfall figure by default: complete raw WRF, TCCIP,
ensemble mean, two members, and ensemble std. Rain panels share physical-mm/day
boundaries; std has a separate scale. Model output is shown only at observed
target locations, while the WRF panel retains the sea context. The outline is
TCCIP availability, not an authoritative coastline. Use --plot-max-dates N to
limit map count; 0 means all dates. All scores still cover every generated date.
CRPS maps use a shared 0--10 mm/day blue/yellow/red scale; display saturation
does not modify scores.

## Recovery and independent evaluation

Generation writes each date atomically and validates cached file hashes,
sampler settings, checkpoint and data hashes on --resume. Completed date
ensembles are not regenerated. A changed sampler or dataset requires a new
output directory. Evaluations can be rerun with identical provenance; they
refuse to overwrite results from another protocol.

For direct execution, repeat the same pipeline command with --resume. A
training stage that failed with partially written history is not automatically
restarted, because the underlying trainer has no resume support. In Slurm
mode, --resume skips all previously accepted submissions; it does NOT retry a
failed/completed Slurm job. For failed generation, submit its existing sbatch
again and schedule evaluation after the replacement generation IDs, or run
the saved stage commands in a new GPU allocation. Retain the frozen source,
selected checkpoints and original output paths to reuse completed dates.

The evaluator can be run independently on completed matching generations:

```bash
python scripts/evaluate_log_rain_flow.py \
  --inference-dirs /path/to/inference/wrf_global /path/to/inference/uninformative \
  --labels wrf_global uninformative \
  --arrays-dir /path/to/log_flow_full_grid_20261222 \
  --output-dir /path/to/NEW_evaluation
```

## Small CPU smoke test

With completed test checkpoints and data, `--skip-training --max-dates 2
--samples 4 --steps 2 --energy-pairs 100` allows a small direct CPU check. These
results are clearly marked PARTIAL and must not be presented as trained
full-year results. The automated integration test uses synthetic 8x8 data,
both priors, actual generation/scoring/plots, resumption, corruption rejection
and full-year guards; Slurm scheduling is tested with mocked sbatch responses.

```bash
python -m unittest discover -s tests -p 'test_*log*flow*.py' -v
```
