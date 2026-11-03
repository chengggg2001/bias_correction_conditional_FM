"""Run with: conda run -n lab python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_cnn_afm_mlp import fm_loss, evaluate, StepTimings, masked_grid_mse, cnn_base, velocity_prediction
from infer_cnn_afm_mlp import flow_samples

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.calls = 0
    def forward(self, x):
        self.calls += 1
        return x * self.weight

class Velocity(nn.Module):
    def forward(self, x, t):
        return x

class ControlsTest(unittest.TestCase):
    def test_multiple_times_mean_and_gradient(self):
        mask = torch.ones(2, 2, dtype=torch.bool)
        wrf = torch.ones(2, 1, 2, 2)
        target = torch.full((2, 4), 2.)
        times = torch.tensor([[[.1], [.5], [.9]], [[.2], [.6], [.8]]])
        encoder = Encoder()
        losses = fm_loss(Velocity(), encoder, wrf, target, mask, False, times, 0., .3, 'mlp')
        self.assertEqual(encoder.calls, 1)
        grad = torch.autograd.grad(losses[0], encoder.weight)[0]
        singles = [fm_loss(Velocity(), encoder, wrf, target, mask, False, times[:, k], 0., .3, 'mlp') for k in range(3)]
        expected = torch.stack([v[0] for v in singles]).mean()
        torch.testing.assert_close(losses[0], expected)
        torch.testing.assert_close(grad, torch.autograd.grad(expected, encoder.weight)[0])
    def test_solvers_against_exponential(self):
        mask = torch.ones(2, 2, dtype=torch.bool)
        wrf = torch.ones(1, 1, 2, 2)
        for method, expected in [('euler', .5 * 1.1**10), ('rk4', .5 * np.e)]:
            samples = flow_samples(Encoder(), Velocity(), 'mlp', wrf, mask, 5, 10, 0., 2, method)
            self.assertEqual(samples.shape, (5, 4))
            np.testing.assert_allclose(samples, expected, rtol=2e-6)
    def test_timing_preserves_evaluation(self):
        mask = torch.ones(2, 2, dtype=torch.bool)
        loader = [(torch.ones(2, 1, 2, 2), torch.ones(2, 4))]
        encoder = Encoder()
        args = (Velocity(), encoder, loader, mask, torch.device('cpu'), False, 1., .3, 'mlp')
        torch.manual_seed(7)
        expected = evaluate(*args, mc_samples=3)
        timings = StepTimings(True, torch.device('cpu'))
        torch.manual_seed(7)
        actual = evaluate(*args, mc_samples=3, timings=timings)
        self.assertEqual(expected, actual)
        self.assertEqual(timings.rows['eval.encoder']['calls'], 1)
        self.assertEqual(timings.rows['eval.velocity_including_grid_conversion']['calls'], 3)
        self.assertEqual(timings.rows['eval.data_wait']['calls'], 1)

    def test_grid_loss_and_gradients_match_vector_reference(self):
        mask = torch.tensor([[True, False], [True, True]])
        encoder = Encoder()
        class SpatialVelocity(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 1, 3, padding=1)
            def forward(self, x, t, mask):
                return self.conv(x) + t[:, :, None, None]
        velocity = SpatialVelocity()
        wrf = torch.rand(2, 1, 2, 2)
        target = torch.rand(2, 3)
        times = torch.rand(2, 3, 1)
        result = fm_loss(velocity, encoder, wrf, target, mask, False, times, 0., .2, 'cnn')
        base = cnn_base(encoder, wrf, mask, False)
        truth = torch.log(target + .1)
        penalty = ((truth - base) / 1e-6).square().mean()
        state = times * truth[:, None] + (1-times) * base[:, None]
        prediction = velocity_prediction(velocity, 'cnn', state.flatten(0,1), times.flatten(0,1), mask)
        direction = (truth-base)[:, None].expand(-1,3,-1).flatten(0,1)
        loss = (prediction-direction).square().mean()
        reference = loss + .2 * penalty
        torch.testing.assert_close(result[0], reference)
        parameters = tuple(encoder.parameters()) + tuple(velocity.parameters())
        for actual, expected in zip(torch.autograd.grad(result[0], parameters), torch.autograd.grad(reference, parameters)):
            torch.testing.assert_close(actual, expected)
        # Nonzero noise exercises full-grid broadcasting and MC evaluation.
        values = evaluate(velocity, encoder, [(wrf,target)], mask, torch.device('cpu'), False, 1., .2, 'cnn', mc_samples=3)
        self.assertTrue(np.isfinite(values).all())
        sampled = flow_samples(encoder, velocity, 'cnn', wrf[:1], mask, 3, 2, .5, 2, 'rk4')
        self.assertEqual(sampled.shape, (3,3))
        self.assertTrue(np.isfinite(sampled).all())

    def test_masked_grid_loss_excludes_nan_and_has_correct_scale(self):
        mask = torch.tensor([[True, False], [True, False]])
        target = torch.tensor([[[[1., float('nan')], [3., float('nan')]]]])
        prediction = torch.zeros_like(target, requires_grad=True)
        loss = masked_grid_mse(prediction, target, mask)
        self.assertEqual(loss.item(), 5.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(prediction.grad[0,0,0,1].item(), 0.)

    def test_invalid_sampler(self):
        with self.assertRaises(ValueError):
            flow_samples(Encoder(), Velocity(), 'mlp', torch.ones(1,1,2,2), torch.ones(2,2,dtype=torch.bool), 1, 0, 0., 1)

if __name__ == '__main__':
    unittest.main()
