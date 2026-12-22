> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# GitHub and workstation migration

## Layout

- A (iMac): SSH/remote editor client.
- C (current workstation): source code, arrays, existing experiment artifacts.
- GitHub private repository: code, configuration examples, documentation.
- B (computing center): clone code on persistent storage; place arrays/results
  on storage accessible to GPU compute nodes. Follow center storage policies.

The existing datasets and experiment directories stay in place on C.
`.gitignore` excludes them from version control. Hidden one-off repair/render
scripts also remain locally and are excluded. No files need to be deleted
before uploading the code. `output_notebook.ipynb` is a small legacy notebook.

## Environment on B

Activate the center's required modules/Conda installation first. Then:

```bash
conda env create -f environment.yml
conda activate downscaling
```

Install the center-compatible GPU build of PyTorch. C currently uses Python
3.12.12, PyTorch 2.5.1, NumPy 1.26.4, and Matplotlib 3.10.6. The core environment
file intentionally leaves the PyTorch/CUDA build to B's GPU/driver setup.
`env/requirements-training.txt` records core package versions, not a full
cross-platform lockfile. A plain pip installation may select a build unsuitable
for B, so follow the center's PyTorch installation guidance.

Training with prepared arrays needs NumPy, Matplotlib, and PyTorch.
TensorBoard is optional for its logging script. Regridding additionally needs
xarray, xESMF and ESMF; set up a separate preprocessing environment if needed.
C's full `lab` environment contains unrelated packages and local editable
installs, so copying its unfiltered `pip freeze` is not portable.

## Check the code upload on C

From the repository root:

```bash
git status --short --untracked-files=all
git add .
git diff --cached --stat
```

Inspect the staged paths before committing: no data, credentials, model weights,
or experiment outputs should be included. If correct:

```bash
git commit -m "Prepare downscaling code for workstation migration"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/downscaling_task.git
git push -u origin main
```

Set your Git author name/email and authenticate to GitHub before pushing.
Create an empty private repository first. Replace `YOUR_ACCOUNT`; do not
paste access tokens into URLs or project files.

## Clone and configure on B

```bash
git clone https://github.com/YOUR_ACCOUNT/downscaling_task.git
cd downscaling_task
cp configs/afm.example.sh configs/afm.local.sh
```

Edit `ARRAYS_DIR` and `OUTPUT_DIR` to absolute B paths, and edit `TRAIN_ARGS`
for the experiment. The local config is ignored by Git. Config files are Bash
scripts and must be trusted. Use a new output directory for each experiment.
The example parameters are starting values, not a recovered experiment config.

Preview the command without importing PyTorch or starting training:

```bash
bash scripts/run_afm.sh configs/afm.local.sh --dry-run
```

Transfer arrays and required checkpoints from C via the center's designated
transfer endpoint. Confirm that the compute nodes can read them. The required
prepared grouped training files are listed in `DATASET.md`.

## Validate inside a GPU allocation

```bash
python -m unittest discover -s tests -v
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

A short training check, in a separate output directory:

```bash
bash scripts/run_afm.sh configs/afm.local.sh \
  --output-dir /YOUR_SHARED_RESULTS/afm_smoke \
  --epochs 1 --max-train-batches 2 --max-val-batches 1 \
  --fair-eval-samples 2 --mc-eval-samples 1 \
  --base-noise-std 1.0 --sigma-update-interval 0
```

The manual noise value avoids the initial full-dataset sigma estimation for
this smoke check only. Remove these smoke overrides for real training.

## Slurm submission

Use the center-provided submission template and set its account, partition,
GPU/CPU/memory/time requests, environment initialization and log directory.
After activating the environment, its command should call:

```bash
bash /ABSOLUTE_CODE_PATH/scripts/run_afm.sh \
  /ABSOLUTE_CODE_PATH/configs/afm.local.sh
```

No center-specific Slurm directives are assumed here. Submit with `sbatch`
only after the center's actual template and resource requirements are known.
Do not run full training on the login node. The training program falls back
to CPU when CUDA is unavailable; confirm CUDA inside the allocated job.
Do not update code during a running experiment. Keep the Git commit ID and
a copy of the local configuration with each experiment's outputs.

Checkpoints can be selected using `--resume-checkpoint`; architecture settings
must agree with the saved model. Test resumption before relying on it for a
long job. Keep C's original files until transfer and B training are verified.
