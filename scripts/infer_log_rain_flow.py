#!/usr/bin/env python3
"""Checkpoint-defined prior and unit-safe RK4 inference for new daily-rain runs."""

import argparse
import json
import os
from pathlib import Path
import sys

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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=1000)
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--max-dates',type=int,default=0)
    args=parser.parse_args()
    if not args.max_dates and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        raise RuntimeError('Full-year inference requires an allocated CUDA Slurm job')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint.get('schema')!='log_rain_flow_checkpoint_v1':raise ValueError('Legacy checkpoints cannot be used in new daily-rain runs')
    config=checkpoint['config'];info=daily_rain_info(config['dataset_dir'],verify_hashes=True,
              expected_metadata_sha256=checkpoint['dataset_metadata_sha256'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=LogRainVelocityUNet(**checkpoint['velocity_config']).to(device);model.load_state_dict(checkpoint['velocity_state'])
    mask=torch.from_numpy(np.load(Path(info['directory'])/'tccip_005_valid_mask.npy').astype(bool)).to(device)
    prior=GlobalGaussianPrior.from_payload(checkpoint['prior'],mask)
    dates=np.load(Path(info['directory'])/'dates.npy')
    indices=np.load(Path(info['directory'])/'split_indices.npz')['test']
    if args.max_dates:indices=indices[:args.max_dates]
    dataset=DailyRainDataset(info['directory'],indices,expected_metadata_sha256=info['metadata_sha256'])
    targets=np.load(Path(info['directory'])/'tccip_005_vector.npy',mmap_mode='r')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for item,index in enumerate(indices):
        date=str(dates[index]);folder=args.output_dir/'inference_data'/date
        if folder.exists():raise FileExistsError('Refusing to replace existing inference date: '+date)
        condition,_=dataset[item]
        seed=config['training']['seed']+int(date.replace('-',''))
        prediction=integrate(model,prior,condition[None].to(device),mask,samples=args.samples,
                             steps=args.steps,chunk=args.chunk,seed=seed)
        folder.mkdir(parents=True)
        np.save(folder/'prediction_samples_valid.npy',prediction)
        np.save(folder/'target_valid.npy',np.asarray(targets[index],dtype=np.float32))
        np.save(folder/'mean_valid.npy',prediction.mean(axis=0,dtype=np.float64))
        np.save(folder/'std_valid.npy',prediction.std(axis=0,dtype=np.float64))
        print(f'[inference] {item+1}/{len(indices)} {date} {prior.kind}',flush=True)
    metadata={'schema':'log_rain_flow_inference_v1','dataset_metadata_sha256':info['metadata_sha256'],
              'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':file_sha256(args.checkpoint),
              'prior_type':prior.kind,'prior':prior.payload(),'samples':args.samples,'chunk':args.chunk,
              'solver':'RK4','steps':args.steps,'dates':[str(dates[i]) for i in indices],
              'rainfall_units':'mm/day','physical_truth':'unchanged original TCCIP daily rainfall',
              'test_targets_used_to_construct_prior':False}
    (args.output_dir/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
