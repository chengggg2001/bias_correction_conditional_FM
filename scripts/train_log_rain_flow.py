#!/usr/bin/env python3
"""Controlled daily-rain conditional flow matching with two priors and a 43-channel encoder-decoder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.LogRainFlow import LogRainVelocityUNet
from model.log_flow_data import DailyRainDataset,daily_rain_info,file_sha256,GlobalGaussianPrior,KINDS


def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def weights_sha256(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_config(path,*,verify_hashes=False):
    path=Path(path).resolve();config=json.loads(path.read_text())
    if config.get('schema')!='log_rain_flow_experiment_v1' or config['prior_type'] not in KINDS:
        raise ValueError('Unexpected experiment schema or prior')
    if (config['rain_space']!='log' or config['velocity_condition']!='wrf'
            or config['velocity_config']!={'base_channels':32,'dropout':.1,'condition_channels':41}):
        raise ValueError('The requested log-space WRF-conditioned CNN configuration changed')
    info=daily_rain_info(config['dataset_dir'],verify_hashes=verify_hashes,
                         expected_metadata_sha256=config['dataset_metadata_sha256'])
    if config.get('dataset_schema', info['schema']) != info['schema']:
        raise ValueError('Configured dataset schema does not match the prepared data')
    training=config['training']
    if training['train_time_samples']!=8 or training['fair_eval_interval']!=1:
        raise ValueError('Expected eight training times and fresh evaluation every epoch')
    if config['sigma_scheduler']!='disabled; prior covariance fixed by definition':
        raise ValueError('A sigma scheduler would alter the requested priors')
    return config,info


def make_components(config,info,device):
    seed_all(config['training']['seed'])
    mask=torch.from_numpy(np.load(Path(info['directory'])/'tccip_005_valid_mask.npy').astype(bool)).to(device)
    model=LogRainVelocityUNet(**config['velocity_config']).to(device)
    prior=GlobalGaussianPrior.from_info(config['prior_type'],mask,info)
    return model,prior,mask


def batch_loss(model,prior,condition,target_log,mask,draws,*,generator):
    """One Gaussian start per case; eight independent times share that pair."""
    batch=len(condition)
    truth=condition.new_zeros((batch,1,*mask.shape));truth[:,0,mask]=target_log
    start=prior.sample(condition,generator=generator)
    t=torch.rand((batch,draws,1),device=condition.device,generator=generator)
    spatial_t=t[...,None,None]
    state=(1-spatial_t)*start[:,None]+spatial_t*truth[:,None]
    direction=(truth-start)[:,None].expand(-1,draws,-1,-1,-1)
    prediction=model(state.flatten(0,1),t.flatten(0,1),(~mask)[None,None].to(condition.dtype),
                     condition.repeat_interleave(draws,dim=0))
    difference=torch.where(mask,prediction.float()-direction.flatten(0,1),0.)
    return difference.square().sum()/(batch*draws*int(mask.sum()))


@torch.no_grad()
def evaluate(model,prior,loader,mask,draws,seed):
    model.eval();device=mask.device;generator=torch.Generator(device=device).manual_seed(seed)
    total=0.;count=0
    for condition,target in loader:
        condition=condition.to(device,dtype=torch.float32);target=target.to(device)
        # Independent initial draws and times for each MC replicate.
        losses=[batch_loss(model,prior,condition,target,mask,1,generator=generator) for _ in range(draws)]
        total+=float(torch.stack(losses).mean())*len(condition);count+=len(condition)
    if not count:raise ValueError('Empty evaluation dataset')
    return total/count


def checkpoint(model,prior,optimizer,scheduler,config,info,epoch,val_loss):
    return {'schema':'log_rain_flow_checkpoint_v1','config':config,
            'dataset_metadata_sha256':info['metadata_sha256'],'velocity_config':config['velocity_config'],
            'velocity_state':model.state_dict(),'prior':prior.payload(),'rain_transform':'log(0.1+x)',
            'rain_log_offset':.1,'rainfall_units':'mm/day before log transform',
            'epoch':epoch,'validation_fm_loss':val_loss,'checkpoint_selection':'lowest_validation_fm_loss',
            'optimizer_state':optimizer.state_dict(),'scheduler_state':scheduler.state_dict(),
            'torch_rng_state':torch.get_rng_state(),
            'cuda_rng_state_all':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def save_checkpoint(path,payload):
    path=Path(path);temporary=path.with_name(path.name+'.tmp');torch.save(payload,temporary);temporary.replace(path)


def loader(dataset,training,*,shuffle=False,workers=None):
    workers=training['num_workers'] if workers is None else workers
    return DataLoader(dataset,batch_size=training['batch_size'],shuffle=shuffle,num_workers=workers,
                      persistent_workers=workers>0,pin_memory=True,
                      generator=torch.Generator().manual_seed(training['seed']))


def plot_history(history,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for key,label in (('train_loss','Training'),('fair_train_loss','Training (MC, dropout off)'),('validation_loss','Validation (MC, dropout off)')):
        ax.plot([r['epoch'] for r in history],[r[key] for r in history],label=label)
    ax.set(xlabel='Epoch',ylabel='Flow-matching MSE (log-rainfall space)')
    ax.grid(alpha=.2);ax.legend();fig.savefig(path,dpi=180);plt.close(fig)


def train(config,info):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Full training requires an allocated CUDA Slurm job; use --check-only for CPU preflight')
    output=Path(config['output_dir']);output.mkdir(parents=True,exist_ok=True)
    if any((output/name).exists() for name in ('history.json','best.pt')):
        raise FileExistsError('This run already has training results; refusing to overwrite')
    device=torch.device('cuda');training=config['training']
    model,prior,mask=make_components(config,info,device)
    init_sha=weights_sha256(model)
    splits=np.load(Path(info['directory'])/'split_indices.npz')
    train_set=DailyRainDataset(info['directory'],splits['train'],expected_metadata_sha256=info['metadata_sha256'])
    validation_set=DailyRainDataset(info['directory'],splits['validation'],expected_metadata_sha256=info['metadata_sha256'])
    fair_n=max(1,int(len(train_set)*training['fair_train_fraction']))
    fair_indices=np.sort(np.random.default_rng(training['seed']).choice(len(train_set),fair_n,replace=False))
    training_loader=loader(train_set,training,shuffle=True)
    fair_loader=loader(Subset(train_set,fair_indices),training)
    validation_loader=loader(validation_set,training)
    optimizer=torch.optim.AdamW(model.parameters(),lr=training['learning_rate'],weight_decay=training['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=training['epochs'],
              eta_min=training['learning_rate']*training['lr_min_ratio'])
    scaler=torch.amp.GradScaler('cuda')
    generator=torch.Generator(device=device).manual_seed(training['seed']+1000)
    history=[];best=float('inf');stale=0;started=time.perf_counter()
    write_json(output/'run_status.json',{'state':'running','slurm_job_id':os.environ['SLURM_JOB_ID'],
                                        'initial_velocity_sha256':init_sha,'config':config})
    print(f"[setup] prior={prior.kind} daily_data={info['metadata_sha256']} parameters={sum(p.numel() for p in model.parameters())} initial_weights={init_sha}",flush=True)
    for epoch in range(1,training['epochs']+1):
        model.train();total=0.;count=0;lr=optimizer.param_groups[0]['lr']
        for condition,target in training_loader:
            condition=condition.to(device,dtype=torch.float32,non_blocking=True);target=target.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                loss=batch_loss(model,prior,condition,target,mask,training['train_time_samples'],generator=generator)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FM loss')
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            total+=float(loss.detach())*len(condition);count+=len(condition)
        fair=evaluate(model,prior,fair_loader,mask,training['mc_eval_samples'],training['seed']+100000+epoch)
        val=evaluate(model,prior,validation_loader,mask,training['mc_eval_samples'],training['seed']+200000+epoch)
        scheduler.step()
        row={'epoch':epoch,'train_loss':total/count,'fair_train_loss':fair,'validation_loss':val,
             'learning_rate':lr,'elapsed_seconds':time.perf_counter()-started,'evaluation':'fresh'}
        history.append(row);write_json(output/'history.json',history)
        if val<best:
            best=val;stale=0
            save_checkpoint(output/'best.pt',checkpoint(model,prior,optimizer,scheduler,config,info,epoch,val))
        else:stale+=1
        print(f"Epoch {epoch}/{training['epochs']} | train={row['train_loss']:.6f} | train_mc={fair:.6f} | val_mc={val:.6f} (fresh) | lr={lr:.8g} | elapsed={row['elapsed_seconds']:.1f}s",flush=True)
        if epoch%10==0:plot_history(history,output/'loss_curve.png')
        if stale>=training['early_stop_patience']:break
    plot_history(history,output/'loss_curve.png')
    write_json(output/'run_status.json',{'state':'completed','epochs':history[-1]['epoch'],
                 'best_validation_fm_loss':best,'initial_velocity_sha256':init_sha})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();config,info=load_config(args.config,verify_hashes=True)
    if args.check_only:
        model,prior,mask=make_components(config,info,torch.device('cpu'))
        print(json.dumps({'prior':prior.kind,'parameters':sum(p.numel() for p in model.parameters()),
                          'initial_velocity_sha256':weights_sha256(model),'dataset_metadata_sha256':info['metadata_sha256'],
                          'state':'ready; not submitted or trained'},indent=2))
    else:
        try:
            train(config,info)
        except Exception as error:
            status_path=Path(config['output_dir'])/'run_status.json'
            if status_path.exists():
                status=json.loads(status_path.read_text())
                if status.get('state')=='running':
                    status.update(state='failed',error=repr(error))
                    write_json(status_path,status)
            raise


if __name__=='__main__':main()
