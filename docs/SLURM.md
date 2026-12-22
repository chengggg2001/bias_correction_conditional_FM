# Current full-grid Slurm workflow

Run these commands from the repository root in the activated Python environment.
This launcher is configured for the current cluster: defq / basic_iss /
basic_qos, one GPU, eight CPUs, 32 GB RAM and 24 hours per training job.
Python is hardcoded to `/home/peter102723/.conda/envs/bclab/bin/python`.
Other accounts must follow [the migration guide](MIGRATION.md).

## Existing runs: monitor without resubmitting

Full-grid informative job **65036** and uninformative job **65037** use a frozen
source archive at `4cca39a`. Runtime state can change; check Slurm and logs.

```bash
squeue -j 65036,65037
cd /home/peter102723/test/afm_grid_setup/experiments/log_flow_full_grid_20261222
tail -n 50 -F logs/lff_informative_65036.out logs/lff_uninformative_65037.out
```

Error logs have the same basenames with `.err`. Ctrl+C exits tail, not training.
The directory contains `submission_state.json`, `configs/`, `jobs/`, `logs/`,
`source_<revision>/`, and `runs/{wrf_global,uninformative}/`. best.pt, history.json
and run_status.json are written under each run directory.

## Prepare a NEW pair

Dataset configs already target the audited complete-grid v2 dataset. Check it:

```bash
python scripts/train_log_rain_flow.py --config configs/log_flow_wrf_global.json --check-only
python scripts/check_log_rain_flow.py --config configs/log_flow_wrf_global.json --output /tmp/full_grid_preflight.json
python scripts/submit_log_rain_flow.py --experiment-dir /absolute/path/to/NEW_experiment
```

Preparation does not submit or push. The repo must be clean and committed.
The launcher archives that revision, checks dataset metadata hashes, writes
both configs/scripts and records artifact hashes. A changed code revision
requires a different experiment directory; do not reuse the existing jobs'
directory after a documentation commit.

## Submit only when a new experiment is intended

```bash
python scripts/submit_log_rain_flow.py \
  --experiment-dir /absolute/path/to/NEW_experiment --push --submit
```

The push must succeed before submissions. Each accepted Job ID is recorded;
a retry skips already recorded submitted jobs. This does not imply that
training completed or succeeded. If replacing explicitly selected jobs, add
`--cancel-jobs OLD_JOB_ID_1 OLD_JOB_ID_2`; the launcher waits until those jobs
are absent from the active queue before submitting replacements. Do not use
old IDs as routine defaults. Original jobs 65032/65033 were already replaced.

A non-fast-forward push requires integrating remote work first; do not force
push. After a rebase, use a fresh experiment directory because the code SHA
has changed. Network/DNS and Slurm access must work in the login terminal.

## Automatic generation and evaluation

Use [the end-to-end pipeline](PIPELINE.md) to submit generation after each
existing training job succeeds, then shared evaluation after both generations.
For current jobs, use --skip-training --after-training 65036 65037 --slurm.
For new training experiments, the same entry creates all five Slurm stages.
Preparation-only mode is available. No original job is changed by adding
these dependency jobs.

## Manual execution after training

These jobs are **training only**. Inspect run_status.json and history.json,
select best.pt by validation FM loss, then allocate another GPU job for
`infer_log_rain_flow.py`. RK4=100 steps and ensemble=1000 are the defaults.
The standalone inference script does not run evaluation; the new pipeline does.
There is no automatic timeout/resume workflow in the current trainer.

Historical 41-run instructions: [legacy Slurm guide](legacy/SLURM.md).
