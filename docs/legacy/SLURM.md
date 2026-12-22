> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# Pull code, copy data, and submit under a different Linux account

The repository contains code, the 41-run grid, tests, and portable Slurm tools.
Data, map caches, checkpoints, results, and submission-state files are ignored
by Git. All commands below run from the new account's login-node terminal.

## Get the current version

```bash
git clone https://github.com/chengggg2001/bias_correction_conditional_FM.git
cd bias_correction_conditional_FM
```

For an existing checkout, run `git pull --ff-only` from its root instead.

## Copy only the dataset

After logging in as hchuang, the following pulls data using Peter's SSH access:

```bash
mkdir -p data/arrays_1980_2022
rsync -ah --info=progress2 \
  peter102723@login001:/home/peter102723/bias_correction_conditional_FM/data/arrays_1980_2022/ \
  data/arrays_1980_2022/
```

The trailing slashes copy the array directory's contents. Re-running rsync
continues the copy without deleting destination files. Authenticate through
the site's normal SSH mechanism; no credentials belong in the repository.
If the new account can already read a shared dataset, pass `--arrays-dir`
to the launcher/submission tool instead of copying the arrays.

## Environment and offline map cache

Use an existing compatible environment or create one:

```bash
conda env create -n bclab -f environment.yml
conda activate bclab
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r env/requirements-training.txt
python scripts/prepare_map_data.py
```

CUDA 12.8 is the working PyTorch build for this cluster's PRO 6000 GPUs.
Map preparation downloads coastline/border files to `.cache/cartopy` on the
login node. Compute jobs verify this cache and never download map data.
An existing cache can instead be copied and selected with `--maps-dir`.

## Generate and inspect jobs

```bash
python scripts/run_afm_grid.py --dry-run
python scripts/submit_afm_slurm.py --profile pi --prepare-only
```

The second command generates 41 separate scripts under
`.slurm_submissions/pi_USERNAME/jobs/`. It makes no Slurm controller calls.
Each experiment requests one GPU, eight CPUs, and 32 GB RAM on `defq`.

| Profile | Account | QoS | Pending + running limit | Time per job |
| --- | --- | --- | ---: | --- |
| `basic` | `basic_iss` | `basic_qos` | 5 | 24 hours |
| `pi` | `pi_iss` | `pi_qos` | 10 | 7 days |

These profiles reflect the queried site settings. The submitting Linux user
must be authorized for the selected account/QoS. Slurm enforces running-job
and GPU limits; the PI GPU cap is eight GPUs per user, including other work.

## Submit and keep refilling

```bash
tmux new -s afm-submit
python -u scripts/submit_afm_slurm.py --profile pi --watch
```

The watcher automatically queries the current Linux user's queue. It counts
the user's other jobs and expanded array elements, fills only free submission
slots, and checks again every 60 seconds. The PI profile keeps at most ten
submitted jobs; it does not submit a 41-element array.
Press Ctrl+B, release, then D to detach tmux. Reconnect with
`tmux attach -t afm-submit`. `--once` fills one batch then exits.

Accepted Job IDs persist in `.slurm_submissions/pi_USERNAME/submission_state.json`.
Restarting the watcher skips them. A submission with an ambiguous response
requires inspecting the queue/state before retrying; it is not blindly repeated.
Ctrl+C stops future refill, while accepted Slurm jobs keep running.
Cancelled, failed, and timed-out jobs are not automatically resubmitted.
After an abnormal watcher kill, confirm it is stopped before removing its
leftover `.submit_lock` directory. Keep the code checkout fixed while its jobs
are queued or running.

Generated configs use absolute paths in the new checkout, independent of
Peter's home. `--output-root`, `--arrays-dir`, `--python`, `--maps-dir`, and
`--submission-dir` allow explicit overrides. `--run-id 1 2` selects experiments.
Existing output directories are protected from overwriting. Use a fresh output
root and submission directory for a new experiment version.

## Watch training and collect results

```bash
squeue -r -u "$(whoami)"
tail -F .slurm_submissions/pi_*/logs/afm001_*.out
```

Each experiment is stored under `runs/comparison_001/GROUP/HYPERPARAMETERS/`.
The directory contains checkpoints, `history.json`, `train.log`, configuration,
and training plots. Completed inference/evaluation adds CRPS maps, daily scores,
and arithmetic means described in [EVALUATION.md](../EVALUATION.md).

After complete evaluations exist, collect each method's scores:

```bash
python scripts/summarize_afm_evaluations.py --runs-root runs/comparison_001
```

This writes `runs/comparison_001/method_scores.csv`, with one row per experiment
plus one raw-WRF baseline. All compared experiments must use the same dates.
