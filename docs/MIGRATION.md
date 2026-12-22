# Reproduce the current workflow on another machine

## 1. Obtain the code

```bash
git clone https://github.com/chengggg2001/bias_correction_conditional_FM.git
cd bias_correction_conditional_FM
```

Use main for current documentation. For the exact full-grid training source,
checkout `4cca39a8c5d76125028398b540e11141c5bd0e88`. A private repository needs
an authorized GitHub account. Data and checkpoints are not included in Git.

## 2. CPU check without data

Use Python 3.12; recorded core versions are torch=2.7.1, numpy=1.26.4 and
matplotlib=3.10.6. Install a suitable PyTorch build for your hardware.

```bash
python -m unittest discover -s tests -p 'test_*log*flow*.py' -v
```

## 3. Transfer the complete prepared dataset

Obtain `log_flow_full_grid_20261222/`, including all arrays, normalization,
splits and metadata described in [DATASET.md](../DATASET.md). Transfer it
separately to storage visible to compute nodes. Its condition tensor is
`[15706,41,80,60]`; do not transfer the older land-only dataset by mistake.

Adapt paths using separate local configs:

```bash
export FLOW_DATA=/absolute/path/to/log_flow_full_grid_20261222
export FLOW_RUNS=/absolute/path/to/my_full_grid_runs
python - <<'PYCONFIG'
import hashlib, json, os
from pathlib import Path
data=Path(os.environ['FLOW_DATA']).resolve()
runs=Path(os.environ['FLOW_RUNS']).resolve()
meta=json.loads((data/'metadata.json').read_text())
assert meta['schema']=='log_rain_flow_full_grid_v2'
Path('local_configs').mkdir(exist_ok=True)
for prior in ('wrf_global','uninformative'):
    p=Path(f'configs/log_flow_{prior}.json')
    c=json.loads(p.read_text())
    c.update(dataset_dir=str(data),dataset_schema=meta['schema'],
             dataset_metadata_sha256=hashlib.sha256((data/'metadata.json').read_bytes()).hexdigest(),
             output_dir=str(runs/prior))
    Path(f'local_configs/{prior}.json').write_text(json.dumps(c,indent=2))
PYCONFIG
python scripts/check_log_rain_flow.py --config local_configs/wrf_global.json --output /tmp/full_grid_preflight.json
```

## 4. Train on your own Slurm cluster

The trainer requires an allocated CUDA Slurm job. The original launcher
hardcodes the original account, Python and dataset paths; adapt it explicitly
or use the manual example below. Activate your environment, replace the three
cluster placeholders, and use paths without spaces:

```bash
mkdir -p logs
FLOW_REPO="$PWD"
FLOW_PYTHON="$(command -v python)"
for prior in wrf_global uninformative; do
  sbatch --partition=YOUR_PARTITION --account=YOUR_ACCOUNT --qos=YOUR_QOS \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=1-00:00:00 \
    --chdir="$FLOW_REPO" --job-name="lff_${prior}" \
    --output="$FLOW_REPO/logs/${prior}_%j.out" --error="$FLOW_REPO/logs/${prior}_%j.err" \
    --wrap="OMP_NUM_THREADS=4 $FLOW_PYTHON -u $FLOW_REPO/scripts/train_log_rain_flow.py --config $FLOW_REPO/local_configs/${prior}.json"
done
```

This manual example does not prevent duplicate submissions. Record your Git
SHA, configs, dataset hash and Job IDs. It does not push to the researcher's
remote repo. No automatic continuation or evaluation is performed.

## 5. Generate and evaluate

Inside another CUDA Slurm allocation:

```bash
python scripts/infer_log_rain_flow.py --checkpoint /path/to/best.pt \
  --output-dir /path/to/NEW_inference --samples 1000 --steps 100 --chunk 32
```

The checkpoint stores the dataset path. When moving it, retain that path or
implement an explicit inference override; an external config edit alone is
insufficient. New output-date folders must not already exist. Follow the
[evaluation guide](EVALUATION.md); full automatic evaluator integration is pending.

Earlier migration procedures: [legacy guide](legacy/MIGRATION.md).
