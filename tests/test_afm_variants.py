"""Behavioral checks for initial-field and conditioning comparisons."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model.InitialField import InitialField
from model.VelocityCNN import VelocityCNN
from model.VelocityMLP import VelocityMLP
from train_cnn_afm_mlp import fm_loss, evaluate
from infer_cnn_afm_mlp import flow_samples


class VariantsTest(unittest.TestCase):
    def test_parameter_free_means_and_rain_scale(self):
        wrf = torch.full((2, 3, 4, 4), 2.)
        initial = InitialField('wrf', rain_mean=1., rain_std=3.)
        self.assertEqual(list(initial.parameters()), [])
        torch.testing.assert_close(initial(wrf), torch.full((2, 1, 4, 4), np.log(7.1)))
        noise = InitialField('noise')
        self.assertEqual(list(noise.parameters()), [])
        self.assertEqual(torch.count_nonzero(noise(wrf)), 0)

    def test_five_combinations_backward_eval_and_sampling(self):
        mask = torch.tensor([[True, False, True, True]] * 4)
        wrf = torch.rand(2, 3, 4, 4)
        target = torch.rand(2, int(mask.sum()))
        times = torch.rand(2, 2, 1)
        for model in ('cnn', 'mlp'):
            for initial, conditional in (('wrf', False), ('wrf', True),
                                         ('wrf_encoder', False), ('wrf_encoder', True), ('noise', True)):
                with self.subTest(model=model, initial=initial, conditional=conditional):
                    encoder = nn.Conv2d(3, 1, 1) if initial == 'wrf_encoder' else InitialField(initial)
                    fixed = initial != 'wrf_encoder'
                    channels = 3 if conditional else 0
                    velocity = (VelocityCNN(8, 2, 0., channels) if model == 'cnn' else
                                VelocityMLP(int(mask.sum()), 8, 1, 0., channels))
                    penalty = .1 if not fixed else 0.
                    loss, _, p = fm_loss(velocity, encoder, wrf, target, mask, fixed,
                                         times, 1., penalty, model)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all()
                                        for v in velocity.parameters()))
                    if fixed:
                        self.assertEqual(p.item(), 0.)
                    else:
                        self.assertIsNotNone(encoder.weight.grad)
                    result = evaluate(velocity, encoder, [(wrf, target)], mask,
                                      torch.device('cpu'), fixed, 1., penalty, model, mc_samples=2)
                    self.assertTrue(np.isfinite(result).all())
                    velocity.eval(); encoder.eval()
                    result = flow_samples(encoder, velocity, model, wrf[:1], mask,
                                          3, 2, 1., 2, 'rk4')
                    self.assertEqual(result.shape, (3, int(mask.sum())))
                    self.assertTrue(np.isfinite(result).all())

    def test_condition_alignment_across_times(self):
        # An analytic velocity equals the per-example WRF. The target direction
        # equals WRF too, so a correct B,K expansion has zero training loss.
        class ConditionVelocity(nn.Module):
            condition_channels = 1
            def forward(self, x, t, *args):
                return args[-1] if x.ndim == 4 else args[-1][:, 0]
        mask = torch.ones(2, 2, dtype=torch.bool)
        wrf = torch.stack((torch.full((1, 2, 2), .5), torch.full((1, 2, 2), 2.)))
        target = wrf[:, 0].flatten(1).exp() - .1
        for model in ('cnn', 'mlp'):
            result = fm_loss(ConditionVelocity(), InitialField('noise'), wrf, target,
                             mask, True, torch.rand(2, 3, 1), 0., 0., model)
            self.assertLess(result[0].item(), 1e-12)

    def test_inference_condition_held_fixed_for_every_rk_stage_and_chunk(self):
        class ConditionVelocity(nn.Module):
            condition_channels = 1
            def forward(self, x, t, *args):
                return args[-1] if x.ndim == 4 else args[-1][:, 0]
        mask = torch.ones(2, 2, dtype=torch.bool)
        wrf = torch.full((1, 1, 2, 2), 2.)
        for model in ('cnn', 'mlp'):
            result = flow_samples(InitialField('noise'), ConditionVelocity(), model,
                                  wrf, mask, 5, 4, 0., 2, 'rk4')
            np.testing.assert_allclose(result, 2.)

    def test_condition_changes_velocity_but_unconditioned_weights_stay_compatible(self):
        state = torch.zeros(1, 1, 4, 4)
        for model in (VelocityCNN(8, 2, 0., 3), VelocityMLP(16, 8, 1, 0., 3)):
            model.eval()
            inputs = (state, torch.zeros(1, 1), torch.ones_like(state)) if isinstance(model, VelocityCNN) else (state.flatten(1), torch.zeros(1, 1))
            shape = (1, 3, 4, 4) if isinstance(model, VelocityCNN) else (1, 3, 16)
            a, b = model(*inputs, torch.zeros(shape)), model(*inputs, torch.ones(shape))
            self.assertGreater((a - b).abs().max().item(), 0.)
        a, b = VelocityCNN(8, 2, 0.), VelocityCNN(8, 2, 0., 0)
        b.load_state_dict(a.state_dict(), strict=True)
        a, b = VelocityMLP(16, 8, 1, 0.), VelocityMLP(16, 8, 1, 0., 0)
        b.load_state_dict(a.state_dict(), strict=True)
