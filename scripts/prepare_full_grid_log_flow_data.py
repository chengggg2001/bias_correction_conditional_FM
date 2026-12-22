#!/usr/bin/env python3
"""Rebuild all 41 WRF channels on every grid cell, independently of TCCIP validity."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.log_flow_data import file_sha256

SCHEMA = 'log_rain_flow_full_grid_v2'
# Labels supported by GroupedUNetWRFRegridded.GROUP_CHANNELS and its comments.
# Exact U/V/Z level labels are intentionally not invented without feature metadata.
LABELS = ['RAINNC_daily', 'T2', 'TC_925', 'TC_850', 'TC_700', 'TC_500']
LABELS += [f'U_slot{i}' for i in range(1, 6)] + [f'V_slot{i}' for i in range(1, 6)]
LABELS += ['W_850'] + [f'Z_slot{i}' for i in range(1, 5)]


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def observed(values):
    return np.isfinite(values) & (values > -900)


def normalize_full(raw, mean, std):
    """Do not receive or apply any TCCIP mask here."""
    valid = observed(raw)
    values = np.where(valid, (np.where(valid, raw, 0) - mean[None, :, None, None]) /
                      std[None, :, None, None], 0).astype(np.float32)
    return values, (~valid).astype(np.float32)


def fit(raw, indices, chunk):
    count = np.zeros(20, np.int64)
    mean = np.zeros(20)
    m2 = np.zeros(20)
    for begin in range(0, len(indices), chunk):
        x = np.asarray(raw[indices[begin:begin+chunk], 1:], np.float64)
        valid = observed(x)
        n = valid.sum(axis=(0, 2, 3))
        batch_mean = np.where(valid, x, 0).sum(axis=(0, 2, 3)) / np.maximum(n, 1)
        batch_m2 = np.square(np.where(valid, x - batch_mean[None, :, None, None], 0)).sum(axis=(0, 2, 3))
        total = count + n
        delta = batch_mean - mean
        mean += delta * n / np.maximum(total, 1)
        m2 += batch_m2 + delta**2 * count * n / np.maximum(total, 1)
        count = total
        if begin == 0 or begin % (chunk * 200) == 0:
            print(f'[fit full-grid train observed] {min(begin+chunk,len(indices))}/{len(indices)}', flush=True)
    std = np.sqrt(m2 / np.maximum(count, 1))
    if np.any(count == 0) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Insufficient or constant training observations')
    return mean, std, count


def prepare(source, output, chunk=16):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new directory; never overwrite existing datasets')
    if chunk < 1:
        raise ValueError('chunk-days must be positive')
    raw_path = source/'wrf_21ch_xesmf_bilinear_float16.npy'
    raw = np.load(raw_path, mmap_mode='r')
    rain = np.load(source/'wrf_regridded_full_grid.npy', mmap_mode='r')
    target = np.load(source/'tccip_005_vector.npy', mmap_mode='r')
    dates = np.load(source/'dates.npy')
    mask = np.load(source/'tccip_005_valid_mask.npy').astype(bool)
    lat, lon = (np.load(source/name) for name in ('tccip_005_lat.npy','tccip_005_lon.npy'))
    expected = np.arange('1980-01-01', '2023-01-01', dtype='datetime64[D]')
    np.testing.assert_array_equal(dates.astype('datetime64[D]'), expected)
    assert raw.shape == (len(dates),21,*mask.shape)
    assert rain.shape == (len(dates),*mask.shape)
    assert target.shape == (len(dates), int(mask.sum()))
    assert mask.shape == (len(lat),len(lon)) == (80,60)
    labels = LABELS
    names = source/'wrf_feature_names.npy'
    if names.exists():
        labels = [str(v) for v in np.load(names, allow_pickle=True).tolist()]
        assert len(labels)==21
    output.mkdir(parents=True)
    audit = output/'audit'
    audit.mkdir()
    save_json(output/'build_status.json', {'state':'building', 'training_started':False})
    split = {'train': np.flatnonzero(dates < np.datetime64('2021-01-01')),
             'validation': np.flatnonzero((dates >= np.datetime64('2021-01-01')) & (dates < np.datetime64('2022-01-01'))),
             'test': np.flatnonzero(dates >= np.datetime64('2022-01-01'))}
    mean, std, count = fit(raw, split['train'], chunk)
    np.savez(output/'normalization.npz', mean=mean, std=std,
             observed_training_count=count, source_channels=np.arange(1,21), ddof=0)
    np.savez(output/'split_indices.npz', **split)
    np.save(output/'tccip_domain_missing01.npy', (~mask).astype(np.uint8))
    conditions = np.lib.format.open_memmap(output/'wrf_conditions_full_grid.partial.npy', mode='w+',
                                           dtype=np.float32, shape=(len(dates),41,*mask.shape))
    log_target = np.lib.format.open_memmap(output/'tccip_log_valid.partial.npy', mode='w+',
                                          dtype=np.float32, shape=target.shape)
    # Independent per-variable audit of raw and standardized data, by split/domain.
    accum = {}
    for name in split:
        for domain in ('target_valid','target_unobserved'):
            accum[name,domain] = dict(count=np.zeros(21,np.int64), missing=np.zeros(21,np.int64),
                raw_sum=np.zeros(21),raw_sq=np.zeros(21), raw_min=np.full(21,np.inf), raw_max=np.full(21,-np.inf),
                model_sum=np.zeros(21),model_sq=np.zeros(21),model_min=np.full(21,np.inf),model_max=np.full(21,-np.inf),
                zeros=np.zeros(21,np.int64))
    mse_sum = 0.; mse_count = 0; max_error = 0.
    all_missing = np.zeros(20,np.int64)
    rain_bounds = [np.inf,-np.inf]
    for begin in range(0,len(dates),chunk):
        end = min(begin+chunk,len(dates))
        r = np.asarray(rain[begin:end],np.float64)
        y = np.asarray(target[begin:end],np.float64)
        if not np.isfinite(r).all() or np.any(r<0) or not np.isfinite(y).all() or np.any(y<0):
            raise ValueError('Rainfall must be finite and nonnegative; do not silently fill it')
        x = np.asarray(raw[begin:end],np.float64)
        z, missing = normalize_full(x[:,1:],mean,std)
        value = np.empty((end-begin,21,*mask.shape),np.float32)
        value[:,0] = np.log(.1+r)
        value[:,1:] = z
        conditions[begin:end,0] = value[:,0]
        conditions[begin:end,1::2] = z
        conditions[begin:end,2::2] = missing
        log_target[begin:end] = np.log(.1+y)
        all_missing += missing.sum(axis=(0,2,3),dtype=np.int64)
        valid = observed(x[:,1:])
        recon = z.astype(np.float64)*std[None,:,None,None]+mean[None,:,None,None]
        max_error = max(max_error,float(np.where(valid,np.abs((recon-x[:,1:])/std[None,:,None,None]),0).max()))
        x[:,0] = r  # source rain for audit is true daily accumulation, not the old channel 0
        validity = np.concatenate((np.ones_like(r[:,None],bool),valid),axis=1)
        for name,indices in split.items():
            selected = (indices>=begin)&(indices<end)
            local = indices[selected]-begin
            if not len(local): continue
            if name=='train':
                residual = np.log(.1+r[local][:,mask])-np.log(.1+y[local])
                mse_sum += np.square(residual).sum(dtype=np.float64); mse_count += residual.size
            for domain, area in (('target_valid',mask),('target_unobserved',~mask)):
                a = accum[name,domain]
                present = validity[local][:,:,area]
                rv = x[local][:,:,area]
                mv = value[local][:,:,area].astype(np.float64)
                a['count'] += present.sum(axis=(0,2))
                a['missing'] += (~present).sum(axis=(0,2))
                a['zeros'] += ((mv==0)&present).sum(axis=(0,2))
                for prefix, arr in (('raw',rv),('model',mv)):
                    a[prefix+'_sum'] += np.where(present,arr,0).sum(axis=(0,2))
                    a[prefix+'_sq'] += np.square(np.where(present,arr,0)).sum(axis=(0,2))
                    a[prefix+'_min'] = np.minimum(a[prefix+'_min'],np.where(present,arr,np.inf).min(axis=(0,2)))
                    a[prefix+'_max'] = np.maximum(a[prefix+'_max'],np.where(present,arr,-np.inf).max(axis=(0,2)))
        rain_bounds[0] = min(rain_bounds[0],float(r.min())); rain_bounds[1] = max(rain_bounds[1],float(r.max()))
        if begin == 0 or end==len(dates) or begin%(chunk*200)==0:
            conditions.flush()
            print(f'[full-grid write+audit] {end}/{len(dates)}',flush=True)
    conditions.flush(); log_target.flush(); del conditions, log_target
    (output/'wrf_conditions_full_grid.partial.npy').rename(output/'wrf_conditions_full_grid.npy')
    (output/'tccip_log_valid.partial.npy').rename(output/'tccip_log_valid.npy')
    for name in ('dates.npy','tccip_005_valid_mask.npy','tccip_005_lat.npy','tccip_005_lon.npy',
                 'tccip_005_vector.npy','wrf_regridded_full_grid.npy'):
        shutil.copy2(source/name,output/name)
    stats=[]
    for (name,domain),a in accum.items():
        for j,label in enumerate(labels):
            n=int(a['count'][j]); absent=int(a['missing'][j]); denom=max(n,1)
            row={'split':name,'domain':domain,'source_channel':j,'label':label,
                 'observed':n,'missing':absent,'missing_fraction':absent/(n+absent),
                 'observed_model_zero_count':int(a['zeros'][j])}
            for prefix in ('raw','model'):
                avg=float(a[prefix+'_sum'][j]/denom)
                row.update({prefix+'_min':float(a[prefix+'_min'][j]),prefix+'_max':float(a[prefix+'_max'][j]),
                            prefix+'_mean':avg,prefix+'_std':float(np.sqrt(max(0,a[prefix+'_sq'][j]/denom-avg**2)))})
            stats.append(row)
    write_csv(audit/'variable_statistics.csv',stats)
    training_sum = accum['train','target_valid']['model_sum'][1:]+accum['train','target_unobserved']['model_sum'][1:]
    training_sq = accum['train','target_valid']['model_sq'][1:]+accum['train','target_unobserved']['model_sq'][1:]
    zmean = training_sum/count; zstd=np.sqrt(training_sq/count-zmean**2)
    np.testing.assert_allclose(zmean,0,atol=1e-6,rtol=0)
    np.testing.assert_allclose(zstd,1,atol=1e-6,rtol=0)
    np.testing.assert_array_equal(count,accum['train','target_valid']['count'][1:]+accum['train','target_unobserved']['count'][1:])
    write_csv(audit/'normalization.csv',[{'source_channel':j+1,'label':labels[j+1],
        'training_mean':float(mean[j]),'training_std':float(std[j]),'observed_training_count':int(count[j]),
        'verified_standardized_mean':float(zmean[j]),'verified_standardized_std':float(zstd[j])} for j in range(20)])
    channels=[{'model_channel':0,'wrf_channel':'','source_channel':'','label':'x_t',
               'processing':'dynamic log-space flow state; zero where target is unobserved'},
              {'model_channel':1,'wrf_channel':'','source_channel':'','label':'TCCIP_missing01',
               'processing':'1=target unavailable, 0=target available; NOT a WRF mask'},
              {'model_channel':2,'wrf_channel':0,'source_channel':0,'label':labels[0],
               'processing':'log(0.1+daily WRF rain), full grid'}]
    for j in range(1,21):
        for wc,label,processing in ((2*j-1,labels[j]+'_value','train-only full-grid observed z-score; fill missing with zero'),
                                    (2*j,labels[j]+'_missing01','1=raw nonfinite or <=-900; independent of TCCIP availability')):
            channels.append({'model_channel':wc+2,'wrf_channel':wc,'source_channel':j,'label':label,'processing':processing})
    write_csv(audit/'channels_43.csv',channels)
    mse=float(mse_sum/mse_count)
    meta={'schema':SCHEMA,'status':'ready','created_at_utc':datetime.now(timezone.utc).isoformat(),
          'source_dir':str(source),'dates':len(dates),'grid_shape':list(mask.shape),'valid_locations':int(mask.sum()),
          'target_unobserved_locations':int((~mask).sum()),'split_dates':{k:len(v) for k,v in split.items()},
          'rainfall_units':'mm/day, daily accumulated rainfall','log_offset':.1,'zero_randomization':False,
          'wrf_condition_layout':{'shape':[len(dates),41,*mask.shape],'rain_already_log':True,
              'all_grid_cells_retained':True,'tccip_mask_applied_to_wrf':False,
              'normalization_domain':'all 4800 cells, training observed values only','missing01_one_means':'raw value missing'},
          'source_labels':labels,'exact_feature_names_file_available':names.exists(),
          'feature_label_note':'U/V/Z slot labels are not pressure-level identifications; original feature_names file unavailable' if not names.exists() else 'original feature names',
          'training_rainfall_mse':{'log':{'wrf_tccip_mse':mse,'wrf_tccip_rmse':float(np.sqrt(mse)),
              'observations':mse_count,'domain':'TCCIP observed positions only; training only'}},
          'model_input_channels':43,'training_started':False,'slurm_submitted':False,
          'source_files':{},'files':{}}
    for name in ('dates.npy','wrf_21ch_xesmf_bilinear_float16.npy','wrf_regridded_full_grid.npy','tccip_005_vector.npy',
                 'tccip_005_valid_mask.npy','tccip_005_lat.npy','tccip_005_lon.npy'):
        meta['source_files'][name]={'sha256':file_sha256(source/name),'bytes':(source/name).stat().st_size}
    for p in output.iterdir():
        if p.suffix in ('.npy','.npz'):
            meta['files'][p.name]={'sha256':file_sha256(p),'bytes':p.stat().st_size}
    assert meta['files']['tccip_005_vector.npy']['sha256']==meta['source_files']['tccip_005_vector.npy']['sha256']
    assert meta['files']['wrf_regridded_full_grid.npy']['sha256']==meta['source_files']['wrf_regridded_full_grid.npy']['sha256']
    save_json(output/'metadata.json',meta)
    save_json(audit/'validation.json',{'passed':True,'all_grid_cells_retained':True,
        'wrf_missingness_independent_of_target_mask':True,'train_only_full_grid_normalization_verified':True,
        'max_abs_standardized_observed_train_mean':float(np.max(np.abs(zmean))),
        'max_abs_standardized_observed_train_std_minus_one':float(np.max(np.abs(zstd-1))),
        'max_standardized_roundtrip_error':max_error,'physical_rain_range':rain_bounds,
        'target_and_daily_wrf_copy_hashes_identical':True,'global_train_log_mse':mse})
    save_json(output/'build_status.json',{'state':'ready','training_started':False,'metadata_sha256':file_sha256(output/'metadata.json')})
    print(json.dumps({'output':str(output),'shape':meta['wrf_condition_layout']['shape'],'global_train_log_mse':mse},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--chunk-days',type=int,default=16)
    args=parser.parse_args()
    prepare(args.source_dir,args.output_dir,args.chunk_days)
