#!/usr/bin/env python3
"""Run the five initial x conditioning comparisons sequentially (or preview)."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

VARIANTS = (("wrf", "none"), ("wrf", "wrf"),
            ("wrf_encoder", "none"), ("wrf_encoder", "wrf"), ("noise", "wrf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('training_args', nargs=argparse.REMAINDER, help='Shared trainer options after --')
    args = parser.parse_args()
    extra = args.training_args
    if extra[:1] == ['--']:
        extra = extra[1:]
    reserved = {'--initial', '--velocity-condition', '--arrays-dir', '--output-dir', '--resume-checkpoint', '--cnn-checkpoint'}
    if any(value.split('=')[0] in reserved for value in extra):
        parser.error('Initial/condition/paths/checkpoints are managed per variant; use the trainer directly for resumption')
    root = Path(__file__).resolve().parents[1]
    for initial, condition in VARIANTS:
        command = [sys.executable, '-u', str(root / 'scripts/train_cnn_afm_mlp.py'),
                   '--wrf-input', 'wrf_regridded', '--wrf-rain-transform', 'log', '--velocity-model', 'cnn',
                   '--encoder-base-channels', '16',
                   '--initial', initial, '--velocity-condition', condition,
                   '--arrays-dir', str(args.arrays_dir.resolve()),
                   '--output-dir', str(args.output_root.resolve() / f'{initial}_condition_{condition}'), *extra]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=root, check=True)


if __name__ == '__main__':
    main()
