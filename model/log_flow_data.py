"""Explicit daily-rain input contract and Gaussian prior sampling for new runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SCHEMA = 'log_rain_flow_41ch_v1'
FULL_GRID_SCHEMA = 'log_rain_flow_full_grid_v2'
LOG_OFFSET = 0.1


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def daily_rain_info(directory, *, verify_hashes=False, expected_metadata_sha256=None):
    directory = Path(directory).resolve()
    path = directory/'metadata.json'
    actual = file_sha256(path)
    if expected_metadata_sha256 is not None and actual != expected_metadata_sha256:
        raise ValueError('Daily dataset metadata differs from the experiment/checkpoint')
    info = json.loads(path.read_text())
    if info.get('schema') not in (SCHEMA, FULL_GRID_SCHEMA) or info.get('status') != 'ready':
        raise ValueError('A validated daily-rain dataset is required')
    if info.get('zero_randomization') is not False or info.get('log_offset') != LOG_OFFSET:
        raise ValueError('Unexpected target randomization or log offset')
    if info.get('rainfall_units') != 'mm/day, daily accumulated rainfall':
        raise ValueError('Daily accumulated rainfall units are required')
    for name, record in info['files'].items():
        file = directory/name
        if not file.is_file() or file.stat().st_size != record['bytes']:
            raise ValueError('Missing or resized prepared dataset file: '+name)
        if verify_hashes and file_sha256(file) != record['sha256']:
            raise ValueError('Prepared dataset checksum mismatch: '+name)
    return {**info,'directory':str(directory),'metadata_sha256':actual}


def rain_to_log(values):
    if torch.is_tensor(values):
        if torch.any(~torch.isfinite(values)) or torch.any(values < 0):
            raise ValueError('Expected finite nonnegative daily rainfall')
        return torch.log(values+LOG_OFFSET)
    values = np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Expected finite nonnegative daily rainfall')
    return np.log(values+LOG_OFFSET)


class DailyRainDataset(Dataset):
    """41 WRF channels: daily rain -> log, then interleaved standardized value/missing01.

    Targets are log(0.1 + original daily TCCIP). No fresh or frozen zero jitter
    is applied. The full-grid v2 dataset retains every WRF cell and already
    stores log rain. Legacy v1 has land-only conditions and is not reinterpreted.
    """
    def __init__(self,directory,indices,*,expected_metadata_sha256=None):
        self.info = daily_rain_info(directory,expected_metadata_sha256=expected_metadata_sha256)
        self.directory = Path(self.info['directory'])
        self.indices = np.asarray(indices,dtype=np.int64)
        self.mask = np.load(self.directory/'tccip_005_valid_mask.npy').astype(bool)
        self.full_grid = self.info['schema'] == FULL_GRID_SCHEMA
        if self.full_grid and self.info['wrf_condition_layout'].get('rain_already_log') is not True:
            raise ValueError('Full-grid v2 conditions must contain already-log rainfall')
        if np.any(self.indices < 0) or np.any(self.indices >= self.info['dates']):
            raise ValueError('Dataset index is outside the daily calendar')
        self.conditions = None
        self.targets = None

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['conditions'] = state['targets'] = None
        return state

    def __getitem__(self,item):
        if self.conditions is None:
            condition_file = 'wrf_conditions_full_grid.npy' if self.full_grid else 'wrf_conditions_valid.npy'
            target_file = 'tccip_log_valid.npy' if self.full_grid else 'tccip_005_vector.npy'
            self.conditions = np.load(self.directory/condition_file,mmap_mode='r')
            self.targets = np.load(self.directory/target_file,mmap_mode='r')
            condition_shape = ((self.info['dates'],41,*self.mask.shape) if self.full_grid
                               else (self.info['dates'],41,int(self.mask.sum())))
            if (self.conditions.shape != condition_shape
                    or self.targets.shape != (self.info['dates'],int(self.mask.sum()))):
                raise ValueError('Prepared data tensor shapes disagree with metadata')
        index = int(self.indices[item])
        if self.full_grid:
            condition = np.array(self.conditions[index],dtype=np.float32,copy=True)
            target = np.array(self.targets[index],dtype=np.float32,copy=True)
            if not np.isfinite(condition).all() or not np.isfinite(target).all():
                raise ValueError('Nonfinite full-grid model data')
            # No TCCIP mask, log transform, or re-standardization of WRF here.
            return torch.from_numpy(condition), torch.from_numpy(target)
        values = np.array(self.conditions[index],dtype=np.float32,copy=True)
        values[0] = rain_to_log(values[0]).astype(np.float32)
        target = rain_to_log(self.targets[index]).astype(np.float32)
        condition = np.zeros((41,*self.mask.shape),dtype=np.float32)
        condition[2::2] = 1.0  # outside-domain meteorological values are missing
        condition[:,self.mask] = values
        if not np.isfinite(condition).all():
            raise ValueError('Nonfinite model condition')
        return torch.from_numpy(condition),torch.from_numpy(target)


def initial_mean_std(condition,mask,prior,variance=None):
    """Return the mean and standard deviation in log-rainfall space.

    `variance` is the frozen global training log-MSE, not its square root.
    The uninformative prior is exactly N(0,I) at all valid locations.
    """
    mask = mask.bool()
    if prior == 'uninformative':
        if variance is not None:
            raise ValueError('N(0,I) must not receive an informative variance')
        mean = torch.zeros_like(condition[:,:1])
        std = torch.ones_like(mean)
    elif prior == 'informative':
        if variance is None:
            raise ValueError('Informative Gaussian requires a fitted MSE variance')
        variance = torch.as_tensor(variance,dtype=condition.dtype,device=condition.device)
        if torch.any(~torch.isfinite(variance)) or torch.any(variance < 0):
            raise ValueError('Invalid informative variance')
        mean = condition[:,:1]
        std = torch.sqrt(variance).expand_as(mean)
    else:
        raise ValueError('Unknown Gaussian prior')
    return torch.where(mask,mean,0.),torch.where(mask,std,0.)


def sample_initial(condition,mask,prior,variance=None,*,generator=None,noise=None):
    mean,std = initial_mean_std(condition,mask,prior,variance)
    if noise is None:
        noise = torch.randn(mean.shape,dtype=mean.dtype,device=mean.device,generator=generator)
    if noise.shape != mean.shape:
        raise ValueError('Noise must match the state grid')
    # Gaussian states may be negative in log space; never clamp them to rain.
    return torch.where(mask,mean+std*noise,0.)


KINDS = ('uninformative', 'wrf_global')


class GlobalGaussianPrior:
    """Frozen TRAIN log-MSE; independent Gaussian noise on valid grid cells."""
    def __init__(self, kind, mask, global_mse=None):
        if kind not in KINDS:
            raise ValueError('Expected uninformative or wrf_global')
        self.kind = kind
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.global_mse = None if global_mse is None else float(global_mse)
        if kind == 'wrf_global' and (self.global_mse is None or not np.isfinite(self.global_mse) or self.global_mse <= 0):
            raise ValueError('Expected positive TRAIN global log-MSE')
        if kind == 'uninformative' and global_mse is not None:
            raise ValueError('Standard normal must not use fitted variance')

    @classmethod
    def from_info(cls, kind, mask, info):
        value = info['training_rainfall_mse']['log']['wrf_tccip_mse'] if kind == 'wrf_global' else None
        return cls(kind, mask, value)

    @classmethod
    def from_payload(cls, payload, mask):
        return cls(payload['kind'], mask, payload['global_mse'])

    def payload(self):
        return {'kind': self.kind, 'global_mse': self.global_mse, 'space': 'log(0.1+r)',
                'fit_split': 'train', 'noise_covariance': 'global_mse * I on valid cells'}

    def sample(self, condition, *, generator=None, noise=None):
        return sample_initial(condition, self.mask,
                              'uninformative' if self.kind == 'uninformative' else 'informative',
                              self.global_mse, generator=generator, noise=noise)
