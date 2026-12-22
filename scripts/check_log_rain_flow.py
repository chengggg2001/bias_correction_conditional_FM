#!/usr/bin/env python3
"""CPU preflight on real data, both priors, backward and short RK4 sampling."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.log_flow_data import DailyRainDataset, GlobalGaussianPrior, FULL_GRID_SCHEMA
from scripts.train_log_rain_flow import load_config, make_components, batch_loss, checkpoint
from scripts.infer_log_rain_flow import integrate
from model.LogRainFlow import LogRainVelocityUNet


def check(config_path):
    config, info = load_config(config_path, verify_hashes=True)
    model, _, mask = make_components(config, info, torch.device('cpu'))
    train_indices = np.load(Path(info['directory']) / 'split_indices.npz')['train']
    dataset = DailyRainDataset(info['directory'], train_indices[:1])
    condition, target = dataset[0]
    condition, target = condition[None], target[None]
    assert tuple(condition.shape) == (1, 41, 80, 60)
    assert torch.all((condition[:, 2::2] == 0) | (condition[:, 2::2] == 1))
    assert torch.all(condition[:, 1::2][condition[:, 2::2].bool()] == 0)
    if info['schema'] != FULL_GRID_SCHEMA:
        assert torch.all(condition[:, 2::2, ~mask] == 1)
    cases = {}
    for kind in ('uninformative', 'wrf_global'):
        prior = GlobalGaussianPrior.from_info(kind, mask, info)
        model.train()
        model.zero_grad(set_to_none=True)
        loss = batch_loss(model, prior, condition, target, mask, 2,
                          generator=torch.Generator().manual_seed(8))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            state = prior.sample(condition, generator=torch.Generator().manual_seed(9))
            missing = (~mask)[None, None].float()
            time = torch.full((1, 1), .5)
            prediction = model(state, time, missing, condition)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3000)
            payload = checkpoint(model, prior, optimizer, scheduler, config, info, 0, float(loss))
            # Verify actual serialization, including the frozen prior and new schema.
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder) / 'preflight.pt'
                torch.save(payload, file)
                loaded = torch.load(file, map_location='cpu', weights_only=False)
            restored = LogRainVelocityUNet(**loaded['velocity_config']).eval()
            restored.load_state_dict(loaded['velocity_state'])
            restored_prior = GlobalGaussianPrior.from_payload(loaded['prior'], mask)
            torch.testing.assert_close(restored(state, time, missing, condition), prediction)
            rainfall = integrate(restored, restored_prior, condition, mask, samples=2, steps=2, chunk=1)
            assert rainfall.shape == (2, int(mask.sum()))
            assert np.isfinite(rainfall).all() and np.all(rainfall >= 0)
        cases[kind] = {'fm_loss_untrained': float(loss), 'backward': 'passed',
                       'checkpoint_reload': 'passed', 'rk4_short_steps': 2,
                       'samples_shape': list(rainfall.shape), 'global_mse': prior.global_mse}
    return {'passed': True, 'device': 'cpu', 'cuda_available': torch.cuda.is_available(),
            'production_training_started': False, 'slurm_submitted': False,
            'condition_shape': list(condition.shape), 'model_input_channels': 43,
            'tccip_missing_mask': '1=missing, fixed complement of valid domain',
            'parameters': sum(p.numel() for p in model.parameters()),
            'dataset_metadata_sha256': info['metadata_sha256'], 'priors': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
