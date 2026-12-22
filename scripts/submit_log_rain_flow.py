#!/usr/bin/env python3
"""Freeze one Git revision for both log-flow jobs; submit only with --submit."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PRIORS = ('wrf_global', 'uninformative')
DEFAULT_DIR = Path('/home/peter102723/test/afm_grid_setup/experiments/log_flow_20261222')
PYTHON = '/home/peter102723/.conda/envs/bclab/bin/python'


def run(args, **kwargs):
    return subprocess.run(args, check=True, cwd=ROOT, **kwargs)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def prepare(directory):
    revision = run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout:
        raise RuntimeError('Commit or resolve working tree changes before freezing jobs')
    manifest_path = directory / 'submission_state.json'
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text())
        if state['git_commit'] != revision:
            raise RuntimeError('Existing experiment uses another commit; choose a new --experiment-dir')
        for prior in PRIORS:
            job = state['jobs'][prior]
            for key in ('config', 'script'):
                actual = hashlib.sha256(Path(job[key]).read_bytes()).hexdigest()
                if actual != job[key + '_sha256']:
                    raise RuntimeError('Prepared artifact changed: ' + job[key])
        return state
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / ('source_' + revision[:12])
    if snapshot.exists():
        raise FileExistsError('Unrecorded source snapshot exists: ' + str(snapshot))
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        archive = Path(temporary) / 'source.tar'
        run(['git', 'archive', '--format=tar', '--output=' + str(archive), revision])
        source = Path(temporary) / 'source'
        source.mkdir()
        run(['tar', '-xf', str(archive), '-C', str(source)])
        source.rename(snapshot)
    for folder in ('jobs', 'configs', 'logs', 'runs'):
        (directory / folder).mkdir(exist_ok=True)
    state = {'git_commit': revision, 'source_snapshot': str(snapshot),
             'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
             'training_only': True, 'jobs': {}}
    for prior in PRIORS:
        config = json.loads((snapshot / 'configs' / f'log_flow_{prior}.json').read_text())
        config['output_dir'] = str(directory / 'runs' / prior)
        config['git_commit'] = revision
        config['source_snapshot'] = str(snapshot)
        config_path = directory / 'configs' / f'{prior}.json'
        write_json(config_path, config)
        script_path = directory / 'jobs' / f'{prior}.sbatch'
        label = 'informative' if prior == 'wrf_global' else 'uninformative'
        # SBATCH paths below are emitted only for whitespace-free cluster paths.
        if any(ch.isspace() for ch in str(directory)):
            raise ValueError('Experiment directory must not contain whitespace')
        command = shlex.join([PYTHON, '-u', str(snapshot / 'scripts/train_log_rain_flow.py'),
                              '--config', str(config_path)])
        script_path.write_text(f'''#!/usr/bin/env bash
#SBATCH --job-name=lf_{label}
#SBATCH --account=basic_iss
#SBATCH --partition=defq
#SBATCH --qos=basic_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --chdir={snapshot}
#SBATCH --output={directory}/logs/%x_%j.out
#SBATCH --error={directory}/logs/%x_%j.err
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="${{TMPDIR:-/tmp}}/log_flow_${{SLURM_JOB_ID}}"
mkdir -p "$MPLCONFIGDIR"
printf 'Frozen Git revision: %s\\n' {shlex.quote(revision)}
exec {command}
''')
        run(['bash', '-n', str(script_path)])
        state['jobs'][prior] = {
            'state': 'prepared', 'config': str(config_path), 'script': str(script_path),
            'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'script_sha256': hashlib.sha256(script_path.read_bytes()).hexdigest()}
    write_json(manifest_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, default=DEFAULT_DIR)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--push', action='store_true', help='Push origin HEAD before any submissions')
    args = parser.parse_args()
    directory = args.experiment_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = prepare(directory)
        if args.push:
            run(['git', 'push', 'origin', 'HEAD'])
            state['pushed_at_utc'] = datetime.now(timezone.utc).isoformat()
            write_json(directory / 'submission_state.json', state)
        if args.submit:
            for prior in PRIORS:
                job = state['jobs'][prior]
                if job['state'] == 'submitted':
                    print(f"[skip] {prior}: already submitted as {job['slurm_job_id']}")
                    continue
                if job['state'] == 'receipt_pending_review':
                    raise RuntimeError('Check stored Slurm receipt before retrying')
                response = run(['sbatch', '--parsable', job['script']], capture_output=True, text=True)
                receipt = response.stdout.strip()
                job.update(state='receipt_pending_review', slurm_receipt=receipt)
                write_json(directory / 'submission_state.json', state)
                job_id = receipt.split(';')[0]
                if not job_id.isdigit():
                    raise RuntimeError('Unexpected Slurm receipt; saved for review: ' + receipt)
                job.update(state='submitted', slurm_job_id=job_id,
                           submitted_at_utc=datetime.now(timezone.utc).isoformat())
                write_json(directory / 'submission_state.json', state)
                print(f'[submitted] {prior}: {job_id}')
        print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
