"""Check RAINNC log coordinates independently of other WRF channels."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from model.InitialField import InitialField
from model.UNet import RainDataset
from model.UNet_wrf_regridded import RegriddedRainDataset


class RainTransformTest(unittest.TestCase):
    def test_regridded_log_rain_other_channels_standard_and_missing_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            raw = np.full((1, 21, 2, 2), 7., dtype=np.float32)
            raw[0, 0] = [[0., 2.], [np.nan, -9999.]]
            raw[0, 1, 1, 0] = np.nan
            np.save(path / 'wrf_21ch_xesmf_bilinear_float16.npy', raw)
            np.save(path / 'tccip_005_vector.npy', np.array([[1., 2.]], dtype=np.float32))
            mean, std = np.full(21, 3.), np.full(21, 2.)
            dataset = RegriddedRainDataset(folder, np.array([0]), mean, std, rain_transform='log')
            features, target = dataset[0]
            np.testing.assert_allclose(features[0], [[np.log(.1), np.log(2.1)], [0., 0.]], rtol=1e-6)
            self.assertEqual(features[1, 0, 0].item(), 2.)
            self.assertEqual(features[1, 1, 0].item(), 0.)
            np.testing.assert_allclose(features[2:], 2.)
            np.testing.assert_array_equal(target, [1., 2.])
            initial = InitialField('wrf', rain_mean=3., rain_std=2., rain_transform='log')
            torch.testing.assert_close(initial(features[None]), features[None, :1])
            # Dataset defaults preserve legacy standardized inputs.
            legacy, _ = RegriddedRainDataset(folder, np.array([0]), mean, std)[0]
            self.assertEqual(legacy[0, 0, 0].item(), -1.5)

    def test_prepared_and_native_log_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            mean, std = np.full(21, 3.), np.full(21, 2.)
            raw = np.full((1, 21, 2, 2), 7., dtype=np.float32)
            raw[:, 0] = 2.
            np.save(path / 'wrf_native_1980_2022.npy', raw)
            np.save(path / 'tccip_005_vector.npy', np.ones((1, 2), dtype=np.float32))
            features, _ = RainDataset(path, np.array([0]), mean, std, rain_transform='log')[0]
            np.testing.assert_allclose(features[0], np.log(2.1), rtol=1e-6)
            np.testing.assert_allclose(features[1:], 2.)
            prepared = ((raw - mean[None, :, None, None]) / std[None, :, None, None]).astype(np.float16)
            np.save(path / 'wrf_21ch_zero_normalized_float16.npy', prepared)
            features, _ = RainDataset(path, np.array([0]), mean, std, rain_transform='log')[0]
            np.testing.assert_allclose(features[0], np.log(2.1), rtol=1e-3)
            grouped = np.concatenate((prepared, np.ones((1, 14, 2, 2), dtype=np.float16)), axis=1)
            np.save(path / 'wrf_35ch_xesmf_bilinear_zero_normalized_float16.npy', grouped)
            features, _ = RegriddedRainDataset(folder, np.array([0]), mean, std,
                grouped_na_masks=True, preprocessed=True, rain_transform='log')[0]
            np.testing.assert_allclose(features[0], np.log(2.1), rtol=1e-3)
            np.testing.assert_allclose(features[1:21], 2.)
            np.testing.assert_array_equal(features[21:], 1.)
