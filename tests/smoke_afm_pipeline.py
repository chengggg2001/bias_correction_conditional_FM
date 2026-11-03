"""Manual CPU pipeline check with current comparison widths and synthetic data.

Run: python tests/smoke_afm_pipeline.py
Creates temporary arrays/results; map rendering is mocked, no real experiment runs.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
sys.path.insert(0,str(root))
from run_afm_comparison import VARIANTS
from model.InitialField import InitialField
from model.UNet_wrf_regridded import UNetWRFRegridded
from model.VelocityCNN import VelocityCNN
from infer_cnn_afm_mlp import flow_samples
import infer_cnn_afm_mlp as inference
from model.UNet_wrf_regridded import RegriddedRainDataset
from unittest.mock import patch

torch.set_num_threads(2)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MPLBACKEND':'Agg'}
with tempfile.TemporaryDirectory(prefix='afm_variants_') as d:
    base=Path(d); arrays=base/'arrays'; arrays.mkdir()
    rng=np.random.default_rng(8)
    mask=np.zeros((80,60),dtype=bool); mask[20:50,20:40]=True
    inputs=rng.uniform(0,3,(4,21,80,60)).astype(np.float16)
    np.save(arrays/'dates.npy',np.array(['1980-01-01','2020-01-01','2021-01-01','2022-01-01'],dtype='datetime64[D]'))
    np.save(arrays/'tccip_005_vector.npy',rng.uniform(0,4,(4,int(mask.sum()))).astype(np.float32))
    np.save(arrays/'tccip_005_valid_mask.npy',mask)
    np.save(arrays/'wrf_21ch_xesmf_bilinear_float16.npy',inputs)
    np.savez(arrays/'wrf_35ch_xesmf_bilinear_zero_normalized_stats.npz',mean=np.zeros(21,dtype=np.float32),std=np.ones(21,dtype=np.float32))
    np.save(arrays/'wrf_regridded_full_grid.npy',inputs[:,0].astype(np.float32))
    np.save(arrays/'tccip_005_lat.npy',np.linspace(20,26,80))
    np.save(arrays/'tccip_005_lon.npy',np.linspace(119,123,60))
    common=['--arrays-dir',str(arrays),'--encoder-model','wrf_regridded','--velocity-model','cnn','--encoder-base-channels','16','--velocity-base-channels','64','--depth','4','--epochs','1','--batch-size','2','--num-workers','0','--train-time-samples','2','--max-train-batches','1','--max-val-batches','1','--fair-eval-samples','2','--mc-eval-samples','1','--sigma-update-interval','1']
    checkpoints={}
    def run(extra):
        proc=subprocess.run([sys.executable,str(root/'scripts/train_cnn_afm_mlp.py'),*common,*extra],env=env,cwd=root,capture_output=True,text=True)
        if proc.returncode:
            print(proc.stdout,proc.stderr,flush=True)
            raise RuntimeError(f'Training failed: {extra}')
    for initial,condition in VARIANTS:
        out=base/f'{initial}_{condition}'
        run(['--initial',initial,'--velocity-condition',condition,'--output-dir',str(out)])
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        assert ck['initial']==initial and ck['velocity_condition']==condition
        assert (ck['encoder_state'] is None)==(initial!='wrf_encoder')
        assert (ck['cnn_config'] is None)==(initial!='wrf_encoder')
        if initial!='wrf_encoder':
            assert abs(ck['sigma_updates'][0]['sigma_z']-ck['sigma_updates'][0]['sigma_current'])<1e-10
        encoder=UNetWRFRegridded(**ck['cnn_config']) if initial=='wrf_encoder' else InitialField(**ck['initial_config'])
        if ck['encoder_state'] is not None: encoder.load_state_dict(ck['encoder_state'])
        velocity=VelocityCNN(**ck['velocity_config']); velocity.load_state_dict(ck['velocity_state'])
        encoder.eval();velocity.eval()
        assert ck['wrf_rain_transform']=='log'
        stats=ck['wrf_normalization']
        dataset=RegriddedRainDataset(str(arrays),np.array([0]),np.array(stats['mean']),np.array(stats['std']),rain_transform='log')
        features,_=dataset[0]
        if initial=='wrf':
            np.testing.assert_allclose(encoder(features[None]).detach().numpy()[0,0],np.log(inputs[0,0].astype(np.float32)+.1),rtol=1e-6)
        samples=flow_samples(encoder,velocity,'cnn',features[None],torch.from_numpy(mask),3,2,ck['base_noise_std'],2,'rk4')
        assert samples.shape==(3,int(mask.sum())) and np.isfinite(samples).all()
        checkpoints[(initial,condition)]=out/'best.pt'
        argv=['infer','--arrays-dir',str(arrays),'--checkpoint',str(out/'best.pt'),'--output-dir',str(out/'inference'),'--samples','5','--steps','1','--sample-batch-size','2','--heavy-rain-threshold','0','--no-evaluate-criteria']
        with patch.object(sys,'argv',argv),patch.object(inference,'save_distribution_plot'),patch('torch.cuda.is_available',return_value=False):
            inference.main()
        import json
        meta=json.loads((out/'inference/inference_data/metadata.json').read_text())
        assert meta['wrf_rain_transform']=='log'
        print('PASS log-rain full inference entry point (map renderer mocked)',initial,condition,flush=True)
        print(f'PASS CLI train/checkpoint/reload/RK4: {initial} + {condition}',flush=True)
    for initial,condition in [('wrf_encoder','wrf'),('noise','wrf')]:
        out=base/f'resume_{initial}'
        run(['--initial',initial,'--velocity-condition',condition,'--output-dir',str(out),'--resume-checkpoint',str(checkpoints[(initial,condition)])])
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==2 and ck['global_step']==2
        print(f'PASS resume: {initial} + {condition}',flush=True)
    for extra in [['--initial','noise','--velocity-condition','none'],['--initial','wrf','--encoder-penalty-lambda','0.1']]:
        proc=subprocess.run([sys.executable,str(root/'scripts/train_cnn_afm_mlp.py'),*common,'--output-dir',str(base/'invalid'),*extra],env=env,capture_output=True,text=True)
        assert proc.returncode==2
    print('PASS invalid-combination guards',flush=True)
