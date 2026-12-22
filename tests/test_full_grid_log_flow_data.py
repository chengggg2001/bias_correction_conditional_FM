"""Regression: target availability must never erase WRF observations."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.log_flow_data import DailyRainDataset, FULL_GRID_SCHEMA
from scripts.prepare_full_grid_log_flow_data import normalize_full, fit


class FullGridDataTests(unittest.TestCase):
    def test_true_missing_and_observed_zero_are_independent_of_domain(self):
        raw=np.ones((1,20,2,3))*10
        raw[0,0,0,2]=np.nan
        raw[0,1,1,2]=-999
        values,missing=normalize_full(raw,np.ones(20)*10,np.ones(20)*2)
        self.assertEqual(values[0,0,0,0],0)
        self.assertEqual(missing[0,0,0,0],0)
        self.assertEqual(missing[0,0,0,2],1)
        self.assertEqual(missing[0,1,1,2],1)
        self.assertEqual(values[0,0,0,2],0)

    def test_fit_uses_full_training_grid_but_not_future_dates(self):
        raw=np.ones((3,21,2,2))
        raw[0,1:]=np.array([[1,3],[5,7]])
        raw[1,1:]=np.array([[3,5],[7,9]])
        raw[2,1:]=1e9  # validation/test-like outlier is not fitted
        mean,std,count=fit(raw,np.array([0,1]),1)
        np.testing.assert_allclose(mean,5)
        np.testing.assert_allclose(std,np.sqrt(6))
        np.testing.assert_array_equal(count,8)

    def test_loader_preserves_ocean_values_and_does_not_double_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            mask=np.array([[True,False,False],[True,False,False]])
            condition=np.zeros((1,41,2,3),np.float32)
            condition[:,0]=np.log(2.1)
            condition[:,1]=7.25  # valid WRF information outside target domain
            condition[:,2]=0
            condition[0,3,0,2]=0
            condition[0,4,0,2]=1  # actual raw-variable missing value
            target=np.array([[np.log(.1),np.log(3.1)]],np.float32)
            np.save(root/'tccip_005_valid_mask.npy',mask)
            np.save(root/'wrf_conditions_full_grid.npy',condition)
            np.save(root/'tccip_log_valid.npy',target)
            meta={'schema':FULL_GRID_SCHEMA,'status':'ready','dates':1,'zero_randomization':False,
                  'log_offset':.1,'rainfall_units':'mm/day, daily accumulated rainfall',
                  'wrf_condition_layout':{'rain_already_log':True},
                  'files':{p.name:{'bytes':p.stat().st_size} for p in root.glob('*.npy')}}
            (root/'metadata.json').write_text(json.dumps(meta))
            x,y=DailyRainDataset(root,[0])[0]
            np.testing.assert_array_equal(x.numpy(),condition[0])
            np.testing.assert_array_equal(y.numpy(),target[0])
            self.assertTrue(torch.all(x[1,~torch.from_numpy(mask)]==7.25))
            self.assertTrue(torch.all(x[2,~torch.from_numpy(mask)]==0))


if __name__=='__main__': unittest.main()
