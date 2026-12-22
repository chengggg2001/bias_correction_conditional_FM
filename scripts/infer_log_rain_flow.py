#!/usr/bin/env python3
"""Checkpoint-defined prior and unit-safe RK4 inference for new daily-rain runs."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.LogRainFlow import LogRainVelocityUNet
from model.log_flow_data import DailyRainDataset,daily_rain_info,GlobalGaussianPrior,file_sha256


@torch.no_grad()
def integrate(model,prior,condition,mask,*,samples=1000,steps=100,chunk=128,seed=42):
    if len(condition)!=1 or min(samples,steps,chunk)<1:raise ValueError('Expected one date and positive sampler settings')
    model.eval();generator=torch.Generator(device=condition.device).manual_seed(seed)
    generated=[];dt=1./steps
    for begin in range(0,samples,chunk):
        batch=min(chunk,samples-begin);wrf=condition.expand(batch,-1,-1,-1)
        state=prior.sample(wrf,generator=generator)
        def derivative(value,t):
            return torch.where(mask,model(torch.where(mask,value,0.),
                   torch.full((batch,1),t,device=condition.device),(~mask)[None,None].float(),wrf),0.)
        for i in range(steps):
            t=i/steps;k1=derivative(state,t);k2=derivative(state+dt*k1/2,t+dt/2)
            k3=derivative(state+dt*k2/2,t+dt/2);k4=derivative(state+dt*k3,t+dt)
            state=state+dt*(k1+2*k2+2*k3+k4)/6
        # Only the final model state is transformed back to physical rain.
        rain=(torch.exp(state[:,0,mask].float())-.1).clamp_min(0)
        if not torch.isfinite(rain).all():raise FloatingPointError('Nonfinite physical rainfall after inverse log')
        generated.append(rain.cpu().numpy())
    return np.concatenate(generated)


def generate(checkpoint_path, output_dir, *, samples=1000, steps=100, chunk=32,
             max_dates=0, resume=False, dataset_dir=None, expected_prior=None):
    if min(samples, steps, chunk) < 1 or max_dates < 0:
        raise ValueError('Positive sampling settings and nonnegative max_dates required')
    if not max_dates and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        raise RuntimeError('Full-year inference requires an allocated CUDA Slurm job')
    checkpoint_path, output_dir = Path(checkpoint_path).resolve(), Path(output_dir).resolve()
    digest = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if digest != file_sha256(checkpoint_path):
        raise RuntimeError('Checkpoint changed while loading; use a frozen copy')
    if checkpoint.get('schema') != 'log_rain_flow_checkpoint_v1':
        raise ValueError('Expected a log-rain flow checkpoint')
    config = checkpoint['config']
    if (checkpoint['prior']['kind'] != config['prior_type'] or
            (expected_prior is not None and checkpoint['prior']['kind'] != expected_prior)):
        raise ValueError('Checkpoint prior does not match the requested method')
    info = daily_rain_info(dataset_dir or config['dataset_dir'], verify_hashes=True,
                          expected_metadata_sha256=checkpoint['dataset_metadata_sha256'])
    dates = np.load(Path(info['directory']) / 'dates.npy')
    indices = np.load(Path(info['directory']) / 'split_indices.npz')['test']
    if max_dates:
        indices = indices[:max_dates]
    if not len(indices):
        raise ValueError('Empty test split')
    request = {'schema': 'log_rain_flow_inference_v1',
               'dataset_metadata_sha256': info['metadata_sha256'],
               'checkpoint': str(checkpoint_path), 'checkpoint_sha256': digest,
               'prior_type': checkpoint['prior']['kind'], 'prior': checkpoint['prior'],
               'samples': samples, 'chunk': chunk, 'solver': 'RK4', 'steps': steps,
               'dates': [str(dates[i]) for i in indices],
               'rainfall_units': 'mm/day', 'physical_truth': 'unchanged original TCCIP daily rainfall',
               'test_targets_used_to_construct_prior': False}
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / 'metadata.json'
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text())
        if not resume or any(existing.get(k) != v for k, v in request.items()):
            raise ValueError('Existing inference provenance differs or --resume was not specified')
    elif any((output_dir / 'inference_data').glob('????-??-??')):
        raise ValueError('Existing date folders lack verified inference metadata')
    def save_metadata(state):
        temporary = metadata_path.with_suffix('.tmp')
        temporary.write_text(json.dumps({**request, 'state': state}, indent=2) + '\n')
        temporary.replace(metadata_path)
    save_metadata('generating')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LogRainVelocityUNet(**checkpoint['velocity_config']).to(device)
    model.load_state_dict(checkpoint['velocity_state'])
    mask = torch.from_numpy(np.load(Path(info['directory']) / 'tccip_005_valid_mask.npy').astype(bool)).to(device)
    prior = GlobalGaussianPrior.from_payload(checkpoint['prior'], mask)
    dataset = DailyRainDataset(info['directory'], indices, expected_metadata_sha256=info['metadata_sha256'])
    targets = np.load(Path(info['directory']) / 'tccip_005_vector.npy', mmap_mode='r')
    data_root = output_dir / 'inference_data'
    data_root.mkdir(exist_ok=True)
    for item, index in enumerate(indices):
        date = str(dates[index]); folder = data_root / date
        target = np.asarray(targets[index], dtype=np.float32)
        if folder.exists():
            if not resume:
                raise FileExistsError(folder)
            saved_day = json.loads((folder / 'day_metadata.json').read_text())
            if (saved_day['checkpoint_sha256'] != digest or saved_day['date'] != date or
                    saved_day['dataset_metadata_sha256'] != info['metadata_sha256']):
                raise ValueError('Cached date provenance differs: ' + date)
            for name, expected in saved_day['files'].items():
                if file_sha256(folder / name) != expected:
                    raise ValueError('Cached date file changed: ' + str(folder / name))
            prediction = np.load(folder / 'prediction_samples_valid.npy', mmap_mode='r')
            if prediction.shape != (samples, int(mask.sum())) or not np.isfinite(prediction).all() or np.any(prediction < 0):
                raise ValueError('Invalid cached prediction: ' + date)
            np.testing.assert_array_equal(np.load(folder / 'target_valid.npy'), target)
            np.testing.assert_allclose(np.load(folder / 'mean_valid.npy'), prediction.mean(axis=0, dtype=np.float64))
            np.testing.assert_allclose(np.load(folder / 'std_valid.npy'), prediction.std(axis=0, dtype=np.float64))
            print(f'[resume] {item+1}/{len(indices)} {date}', flush=True)
            continue
        condition, _ = dataset[item]
        seed = config['training']['seed'] + int(date.replace('-', ''))
        prediction = integrate(model, prior, condition[None].to(device), mask,
                               samples=samples, steps=steps, chunk=chunk, seed=seed)
        # A completed day becomes visible atomically. Interrupted staging folders
        # are ignored; no partially written day is reused as a completed date.
        with tempfile.TemporaryDirectory(prefix='.' + date + '-', dir=data_root) as tmp:
            staging = Path(tmp) / 'day'; staging.mkdir()
            np.save(staging / 'prediction_samples_valid.npy', prediction)
            np.save(staging / 'target_valid.npy', target)
            np.save(staging / 'mean_valid.npy', prediction.mean(axis=0, dtype=np.float64))
            np.save(staging / 'std_valid.npy', prediction.std(axis=0, dtype=np.float64))
            day_meta = {'date': date, 'checkpoint_sha256': digest,
                        'dataset_metadata_sha256': info['metadata_sha256'],
                        'files': {p.name: file_sha256(p) for p in staging.glob('*.npy')}}
            (staging / 'day_metadata.json').write_text(json.dumps(day_meta, indent=2) + '\n')
            staging.rename(folder)
        print(f'[inference] {item+1}/{len(indices)} {date} {prior.kind}', flush=True)
    save_metadata('completed')
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--chunk', type=int, default=32)
    parser.add_argument('--max-dates', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dataset-dir', type=Path, help='Relocate data without changing its metadata hash')
    parser.add_argument('--expected-prior', choices=('wrf_global','uninformative'))
    args = parser.parse_args()
    generate(args.checkpoint, args.output_dir, samples=args.samples, steps=args.steps,
             chunk=args.chunk, max_dates=args.max_dates, resume=args.resume, dataset_dir=args.dataset_dir,
             expected_prior=args.expected_prior)


if __name__ == '__main__':
    main()
