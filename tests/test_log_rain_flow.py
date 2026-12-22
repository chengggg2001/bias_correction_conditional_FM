"""Contract tests for missing data, masked FM, encoder-decoder and sampling."""
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.LogRainFlow import LogRainVelocityUNet
from model.log_flow_data import GlobalGaussianPrior
from scripts.prepare_log_rain_flow_data import expand_conditions
from scripts.train_log_rain_flow import batch_loss
from scripts.infer_log_rain_flow import integrate


class FlowTests(unittest.TestCase):
    def test_original_missing_is_distinct_from_observed_zero(self):
        raw = np.ones((1, 21, 4), dtype=np.float32)
        raw[0, 1, 1:] = [np.nan, -999, np.inf]
        values = np.zeros_like(raw)  # includes genuinely observed standardized zero
        values[0, 0] = 2
        result = expand_conditions(values, raw)
        self.assertEqual(result.shape, (1, 41, 4))
        np.testing.assert_array_equal(result[0, 1], [0, 0, 0, 0])
        np.testing.assert_array_equal(result[0, 2], [0, 1, 1, 1])
        np.testing.assert_array_equal(result[0, 0], [2, 2, 2, 2])
        np.testing.assert_array_equal(result[0, 4::2], 0)

    def test_global_mse_is_variance_and_standard_normal_is_separate(self):
        mask = torch.tensor([[True, False], [True, True]])
        condition = torch.full((2, 41, 2, 2), 3.)
        noise = torch.ones((2, 1, 2, 2))
        prior = GlobalGaussianPrior('wrf_global', mask, global_mse=4)
        sample = prior.sample(condition, noise=noise)
        torch.testing.assert_close(sample[:, 0, mask], torch.full((2, 3), 5.))
        self.assertTrue(torch.all(sample[:, 0, ~mask] == 0))
        restored = GlobalGaussianPrior.from_payload(prior.payload(), mask)
        torch.testing.assert_close(restored.sample(condition, noise=noise), sample)
        standard = GlobalGaussianPrior('uninformative', mask)
        torch.testing.assert_close(standard.sample(condition, noise=noise)[:, 0, mask], torch.ones((2, 3)))

    def test_masked_loss_and_missing_mask_polarity(self):
        mask = torch.tensor([[True, False], [True, True]])
        condition = torch.zeros((1, 41, 2, 2))
        target = torch.tensor([[1., 2., 3.]])

        class Start:
            def sample(self, condition, **kwargs):
                return torch.zeros_like(condition[:, :1])

        class ZeroVelocity:
            def __call__(inner, state, time, missing, condition):
                torch.testing.assert_close(missing.bool(), (~mask)[None, None])
                prediction = torch.zeros_like(state)
                prediction[:, :, ~mask] = 1e6  # excluded from loss
                return prediction

        loss = batch_loss(ZeroVelocity(), Start(), condition, target, mask, 3,
                          generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(loss, torch.tensor(14 / 3))

    def test_encoder_decoder_sizes_gradients_time_and_checkpoint(self):
        torch.manual_seed(4)
        model = LogRainVelocityUNet(base_channels=8, dropout=0)
        shapes = []
        hooks = [block.register_forward_hook(lambda m, a, out: shapes.append(tuple(out.shape[-2:])))
                 for block in model.encoders]
        state = torch.randn(1, 1, 80, 60)
        condition = torch.randn(1, 41, 80, 60)
        missing = torch.zeros_like(state)
        prediction = model(state, torch.zeros(1, 1), missing, condition)
        for hook in hooks:
            hook.remove()
        self.assertEqual(shapes, [(80, 60), (40, 30), (20, 15), (10, 7)])
        self.assertEqual(prediction.shape, state.shape)
        prediction.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        model.eval()
        zero_time = model(state, torch.zeros(1, 1), missing, condition)
        one_time = model(state, torch.ones(1, 1), missing, condition)
        self.assertFalse(torch.allclose(zero_time, one_time))
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = LogRainVelocityUNet(base_channels=8, dropout=0).eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(restored(state, torch.zeros(1, 1), missing, condition), zero_time)

    def test_rk4_stays_in_log_space_until_final_inverse(self):
        mask = torch.tensor([[True, False], [True, True]])
        condition = torch.zeros(1, 41, 2, 2)

        class Start:
            def sample(self, condition, **kwargs):
                return torch.full_like(condition[:, :1], -1.)

        class ConstantVelocity:
            def eval(self):
                return self

            def __call__(self, state, time, missing, condition):
                self_state = state[:, 0, mask]
                assert torch.all(self_state < 0)  # negative log states must survive
                assert torch.equal(missing.bool(), (~mask)[None, None])
                return torch.full_like(state, .2)

        result = integrate(ConstantVelocity(), Start(), condition, mask, samples=3, steps=100, chunk=2)
        np.testing.assert_allclose(result, np.exp(-.8) - .1, rtol=1e-5)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
