"""Analytic score checks, Slurm dependencies and an actual CPU pipeline smoke run."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model.LogRainFlow import LogRainVelocityUNet
from model.log_flow_data import GlobalGaussianPrior
from scripts.evaluate_log_rain_flow import rms_energy, central_hits, calibration_area, evaluate
from scripts.run_log_rain_flow_pipeline import slurm_graph, stage


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def fixture(root):
    data=root/'data';data.mkdir()
    mask=np.zeros((8,8),bool);mask[2:5,2:4]=True
    dates=np.array(['2022-01-01','2022-01-02'],dtype='datetime64[D]')
    rain=np.ones((2,8,8),np.float32)*2
    target=np.array([[0,1,2,3,0,4],[1,0,2,4,1,0]],np.float32)
    condition=np.zeros((2,41,8,8),np.float32);condition[:,0]=np.log(.1+rain)
    files={'dates.npy':dates,'tccip_005_valid_mask.npy':mask,'tccip_005_lat.npy':np.arange(8)*.05+20,
           'tccip_005_lon.npy':np.arange(8)*.05+120,'wrf_regridded_full_grid.npy':rain,
           'tccip_005_vector.npy':target,'tccip_log_valid.npy':np.log(.1+target),
           'wrf_conditions_full_grid.npy':condition}
    for name,value in files.items():np.save(data/name,value)
    np.savez(data/'split_indices.npz',train=np.array([],int),validation=np.array([],int),test=np.array([0,1]))
    meta={'schema':'log_rain_flow_full_grid_v2','status':'ready','dates':2,'grid_shape':[8,8],
          'valid_locations':6,'zero_randomization':False,'log_offset':.1,
          'rainfall_units':'mm/day, daily accumulated rainfall',
          'wrf_condition_layout':{'rain_already_log':True},
          'training_rainfall_mse':{'log':{'wrf_tccip_mse':2.}},
          'files':{p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
                   for p in data.iterdir()}}
    write(data/'metadata.json',meta)
    data_hash=hashlib.sha256((data/'metadata.json').read_bytes()).hexdigest()
    configs=[];torch.manual_seed(7)
    model=LogRainVelocityUNet()
    for kind in ('wrf_global','uninformative'):
        run=root/'trained'/kind;run.mkdir(parents=True)
        cfg={'schema':'log_rain_flow_experiment_v1','prior_type':kind,'dataset_dir':str(data),
             'dataset_metadata_sha256':data_hash,'rain_space':'log','velocity_condition':'wrf',
             'velocity_config':{'base_channels':32,'dropout':.1,'condition_channels':41},
             'training':{'seed':42},'output_dir':str(run)}
        prior=GlobalGaussianPrior.from_info(kind,torch.from_numpy(mask),meta)
        torch.save({'schema':'log_rain_flow_checkpoint_v1','config':cfg,
                    'dataset_metadata_sha256':data_hash,'velocity_config':cfg['velocity_config'],
                    'velocity_state':model.state_dict(),'prior':prior.payload()},run/'best.pt')
        write(run/'run_status.json',{'state':'completed'})
        path=root/(kind+'.json');write(path,cfg);configs.append(path)
    return data,configs


class ScoreTests(unittest.TestCase):
    def test_energy_and_coverage_limits(self):
        truth=np.array([0.,2.]);forecast=np.array([[1.,4.]])
        self.assertAlmostEqual(rms_energy(forecast,truth,7,9),np.sqrt(2.5))
        np.testing.assert_array_equal(central_hits(np.zeros((3,2)),np.zeros(2)),2)
        self.assertAlmostEqual(calibration_area(np.ones(101)),.5)
        self.assertAlmostEqual(calibration_area(np.linspace(0,1,101)),0)

    def test_slurm_graph_dependencies_and_retry(self):
        for skip in (False,True):
            with self.subTest(skip=skip),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);(root/'logs').mkdir()
                models=[{'label':label} for label in ('wrf_global','uninformative')]
                plan={'output_dir':str(root),'source_snapshot':str(ROOT),'python':sys.executable,
                      'evaluation_dir':str(root/'evaluation'),'models':models,
                      'request':{'skip_training':skip,'after_training':[65036,65037] if skip else []}}
                args=argparse.Namespace(prepare_only=False,partition='defq',account='basic_iss',qos='basic_qos',time_limit='1-00:00:00')
                calls=[]
                def fake(command,**kwargs):
                    if command[0]=='sbatch':
                        calls.append(command);return subprocess.CompletedProcess(command,0,stdout=str(70000+len(calls))+'\n')
                    return subprocess.CompletedProcess(command,0)
                with patch('scripts.run_log_rain_flow_pipeline.subprocess.run',side_effect=fake):
                    slurm_graph(plan,args)
                    count=len(calls);slurm_graph(plan,args)
                    self.assertEqual(count,len(calls))
                if skip:
                    self.assertEqual(count,3)
                    self.assertIn('--dependency=afterok:65036',calls[0])
                    self.assertIn('--dependency=afterok:65037',calls[1])
                    self.assertIn('--dependency=afterok:70001:70002',calls[2])
                else:
                    self.assertEqual(count,5)
                    self.assertIn('--dependency=afterok:70001',calls[2])
                    self.assertIn('--dependency=afterok:70002',calls[3])
                    self.assertIn('--dependency=afterok:70003:70004',calls[4])


class PipelineIntegrationTests(unittest.TestCase):
    def test_generation_scores_images_resume_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data,configs=fixture(root);output=root/'pipeline'
            command=[sys.executable,str(ROOT/'scripts/run_log_rain_flow_pipeline.py'),
                     '--configs',*[str(p) for p in configs],'--output-dir',str(output),
                     '--skip-training','--max-dates','2','--samples','3','--steps','2',
                     '--chunk','2','--energy-pairs','12','--plot-max-dates','1']
            env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
            result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            status=json.loads((output/'pipeline_status.json').read_text())
            self.assertEqual(status['state'],'completed')
            import csv
            rows=list(csv.DictReader(io.StringIO((output/'evaluation/comparison.csv').read_text())))
            self.assertEqual([r['method'] for r in rows],['Raw WRF','wrf_global','uninformative'])
            for row in rows:
                self.assertEqual(int(row['dates']),2)
                for key in ('mse_mean_field','crps','energy_score','variogram_score','calibration_area_physical'):
                    self.assertTrue(np.isfinite(float(row[key])))
            # Verify the evaluator uses ensemble-mean MSE rather than mean member MSE.
            sample=np.load(output/'inference/wrf_global/inference_data/2022-01-01/prediction_samples_valid.npy').astype(np.float64)
            truth=np.load(data/'tccip_005_vector.npy')[0].astype(np.float64)
            daily=list(csv.DictReader(io.StringIO((output/'evaluation/daily_metrics.csv').read_text())))
            score=next(r for r in daily if r['method']=='wrf_global' and r['date']=='2022-01-01')
            self.assertAlmostEqual(float(score['mse_mean_field']),np.mean((sample.mean(axis=0)-truth)**2))
            self.assertNotAlmostEqual(float(score['mse_mean_field']),np.mean((sample-truth)**2))
            for name in ('report.html','comparison.md','comparison.tex','mean_crps.png','calibration.png','daily_metrics.png'):
                self.assertTrue((output/'evaluation'/name).stat().st_size>0,name)
            self.assertEqual(len(list((output/'evaluation/rainfall_maps').glob('*/*.png'))),2)
            manifest=json.loads((output/'evaluation/evaluation_manifest.json').read_text())
            self.assertFalse(manifest['complete_test_year'])
            with self.assertRaisesRegex(ValueError,'all 365 dates'):
                evaluate([output/'inference/wrf_global',output/'inference/uninformative'],
                         ['wrf_global','uninformative'],data,root/'not_full_year',energy_pairs=12)
            cached=output/'inference/wrf_global/inference_data/2022-01-01/prediction_samples_valid.npy'
            before=cached.stat().st_mtime_ns
            result=subprocess.run([*command,'--resume'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertEqual(before,cached.stat().st_mtime_ns)
            self.assertIn('[resume]',result.stdout)
            # Altering the requested sampler cannot silently reuse a previous run.
            changed=command.copy();changed[changed.index('--samples')+1]='4'
            result=subprocess.run([*changed,'--resume'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('identical inputs/settings',result.stderr)
            # Changed observations are rejected even if sample files still exist.
            with self.assertRaises((ValueError,AssertionError)):
                target_file=output/'inference/wrf_global/inference_data/2022-01-01/target_valid.npy'
                old=np.load(target_file);np.save(target_file,old+1)
                evaluate([output/'inference/wrf_global',output/'inference/uninformative'],
                         ['wrf_global','uninformative'],data,root/'bad_eval',allow_partial=True,energy_pairs=12,plot_max_dates=1)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
