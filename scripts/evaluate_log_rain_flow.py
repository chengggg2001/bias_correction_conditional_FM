#!/usr/bin/env python3
"""Evaluate full-grid flow ensembles and write PI-ready tables and rainfall maps."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.log_flow_data import daily_rain_info, file_sha256
from scripts.ensemble_crps import marginal_crps, score_grid
from scripts.evaluate_afm_ensemble_criteria import build_pairs, variogram_score, deterministic_variogram_score

ALPHA = np.linspace(0, 1, 101)
FIELDS = ('mse_mean_field', 'energy_score', 'variogram_score', 'crps', 'calibration_area_physical')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def rms_energy(samples, target, pair_count, seed):
    """Distinct-pair MC with bounded memory; deterministic forecast limit is exact."""
    first_term = np.sqrt(np.mean((samples-target)**2, axis=1)).mean()
    if len(samples) == 1:
        return float(first_term)
    rng = np.random.default_rng(seed)
    first = rng.integers(0, len(samples), pair_count)
    second = (first + rng.integers(1, len(samples), pair_count)) % len(samples)
    spread = 0.
    for begin in range(0, pair_count, 1024):
        delta = samples[first[begin:begin+1024]] - samples[second[begin:begin+1024]]
        spread += np.sqrt(np.mean(delta**2, axis=1)).sum()
    return float(first_term - .5*spread/pair_count)


def central_hits(samples, target):
    probabilities = np.concatenate(((1-ALPHA)/2, (1+ALPHA)/2))
    quantiles = np.quantile(samples, probabilities, axis=0, method='linear')
    return ((target >= quantiles[:101]) & (target <= quantiles[101:])).sum(axis=1)


def calibration_area(coverage):
    """Exact integral of the absolute piecewise-linear deviation from the diagonal."""
    deviation = coverage-ALPHA
    area = 0.
    for left, right, dx in zip(deviation[:-1], deviation[1:], np.diff(ALPHA)):
        if left*right < 0:
            area += dx*(left*left+right*right)/(2*(abs(left)+abs(right)))
        else:
            area += dx*(abs(left)+abs(right))/2
    return float(area)


def map_axis(ax, grid, mask, lat, lon, title, *, cmap='RdYlBu_r', norm=None, vmin=None, vmax=None):
    image = ax.pcolormesh(lon, lat, grid, shading='auto', cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    if mask.any() and not mask.all():
        ax.contour(lon, lat, mask.astype(float), levels=[.5], colors='black', linewidths=.45)
    ax.set(title=title, xlabel='Longitude', ylabel='Latitude')
    ax.set_aspect('equal')
    return image


def rainfall_map(path, date, label, samples, target, wrf_grid, mask, lat, lon):
    boundaries = [0,1,2,6,10,15,20,30,40,50,70,90,110,130,150,200,300,500,1000,2000]
    norm = BoundaryNorm(boundaries, 256)
    fig, axes = plt.subplots(2, 3, figsize=(13, 11), constrained_layout=True)
    values = [wrf_grid, score_grid(target, mask), score_grid(samples.mean(axis=0), mask),
              score_grid(samples[0], mask), score_grid(samples[1], mask), score_grid(samples.std(axis=0), mask)]
    titles = ['Raw WRF (complete grid)', 'TCCIP', label+' ensemble mean',
              label+' member 1', label+' member 2', label+' ensemble std']
    for i, (ax, grid, title) in enumerate(zip(axes.flat, values, titles)):
        if i == 5:
            image = map_axis(ax, grid, mask, lat, lon, title, cmap='magma', vmin=0)
            fig.colorbar(image, ax=ax, label='Std (mm/day)', shrink=.8)
        else:
            image = map_axis(ax, grid, mask, lat, lon, title, cmap='YlGnBu', norm=norm)
            fig.colorbar(image, ax=ax, label='Rainfall (mm/day)', extend='max', shrink=.8)
    fig.suptitle(f'{date}: rainfall in physical units; outline = TCCIP availability', fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140); plt.close(fig)


def evaluate(inference_dirs, labels, arrays_dir, output_dir, *, allow_partial=False,
             energy_pairs=50000, degree_cutoff=.25, variogram_power=.5, seed=20261222,
             plot_max_dates=0):
    if len(labels) != len(inference_dirs) or not labels or len(set(labels)) != len(labels) or 'Raw WRF' in labels:
        raise ValueError('Unique nonempty labels (excluding Raw WRF) must match inference directories')
    if energy_pairs < 1 or degree_cutoff <= 0 or variogram_power <= 0 or plot_max_dates < 0:
        raise ValueError('Invalid evaluation settings')
    if any(not label.replace('_','').replace('-','').isalnum() for label in labels):
        raise ValueError('Labels must use letters, digits, underscores or hyphens')
    arrays_dir, output_dir = Path(arrays_dir).resolve(), Path(output_dir).resolve()
    info = daily_rain_info(arrays_dir, verify_hashes=True)
    mask = np.load(arrays_dir/'tccip_005_valid_mask.npy').astype(bool)
    lat, lon = (np.load(arrays_dir/name) for name in ('tccip_005_lat.npy','tccip_005_lon.npy'))
    calendar = np.load(arrays_dir/'dates.npy').astype(str)
    test = np.load(arrays_dir/'split_indices.npz')['test']
    date_to_index = {date:i for i,date in enumerate(calendar)}
    targets = np.load(arrays_dir/'tccip_005_vector.npy', mmap_mode='r')
    wrf = np.load(arrays_dir/'wrf_regridded_full_grid.npy', mmap_mode='r')
    manifests, roots, dates = [], [], None
    for directory in inference_dirs:
        root = Path(directory).resolve(); meta = json.loads((root/'metadata.json').read_text())
        if (meta.get('schema') != 'log_rain_flow_inference_v1' or meta.get('state') != 'completed'
                or meta['dataset_metadata_sha256'] != info['metadata_sha256'] or meta['rainfall_units'] != 'mm/day'):
            raise ValueError('Inference is incomplete or uses another dataset/units: '+str(root))
        current = meta['dates']
        if not current or current != sorted(set(current)) or not set(current) <= set(calendar[test]):
            raise ValueError('Invalid test date list')
        if dates is not None and current != dates:
            raise ValueError('Methods must use exactly the same dates')
        if int(meta['samples']) < 2:
            raise ValueError('At least two ensemble members are required')
        actual = sorted(p.name for p in (root/'inference_data').glob('????-??-??') if p.is_dir())
        if actual != current:
            raise ValueError('Cached date directories differ from inference provenance')
        dates = current; roots.append(root); manifests.append(meta)
    complete = dates == np.arange('2022-01-01','2023-01-01',dtype='datetime64[D]').astype(str).tolist()
    if not complete and not allow_partial:
        raise ValueError('Full-year evaluation requires all 365 dates; use --allow-partial for smoke tests')
    protocol = {'schema':'log_flow_evaluation_v1','dataset_metadata_sha256':info['metadata_sha256'],
                'labels':labels,'inference_metadata_sha256':[file_sha256(p/'metadata.json') for p in roots],
                'dates':dates,'energy_pairs':energy_pairs,'degree_cutoff':degree_cutoff,
                'variogram_power':variogram_power,'seed':seed,'plot_max_dates':plot_max_dates,
                'complete_test_year':complete,'calibration':'inclusive central physical intervals; linear quantiles; pooled cases',
                'mse':'squared error of physical ensemble mean','crps':'empirical M^2 denominator',
                'es':'RMS norm; distinct member pairs MC','vs':'normalized inverse-distance weights; finite-ensemble variance/M correction'}
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir/'evaluation_manifest.json'
    if state_path.exists():
        old = json.loads(state_path.read_text())
        if any(old.get(k) != v for k,v in protocol.items()):
            raise ValueError('Existing evaluation uses another protocol')
    elif any(output_dir.iterdir()):
        raise FileExistsError('Evaluation directory is nonempty without provenance')
    write_json(state_path,{**protocol,'state':'evaluating'})
    pairs, distance, weights = build_pairs(mask, lat, lon, degree_cutoff)
    np.savez(output_dir/'variogram_pairs.npz',pairs=pairs,distance_degrees=distance,weights=weights)
    methods = ['Raw WRF', *labels]
    rows, points = [], {label:[] for label in methods}
    hits = {label:np.zeros(101,np.int64) for label in methods}
    for number, date in enumerate(dates):
        index = date_to_index[date]; target = np.asarray(targets[index],np.float64)
        wrf_grid = np.asarray(wrf[index],np.float64); baseline = wrf_grid[mask][None]
        ensembles = {'Raw WRF':baseline}
        for label,root,meta in zip(labels,roots,manifests):
            folder = root/'inference_data'/date
            day = json.loads((folder/'day_metadata.json').read_text())
            if (day['date'] != date or day['checkpoint_sha256'] != meta['checkpoint_sha256'] or
                    day['dataset_metadata_sha256'] != info['metadata_sha256']):
                raise ValueError('Date-level inference provenance differs')
            for name in ('target_valid.npy','prediction_samples_valid.npy'):
                if file_sha256(folder/name) != day['files'][name]:
                    raise ValueError('Inference file checksum mismatch: '+str(folder/name))
            np.testing.assert_array_equal(np.load(folder/'target_valid.npy'), np.asarray(targets[index],np.float32))
            sample = np.asarray(np.load(folder/'prediction_samples_valid.npy',mmap_mode='r'),np.float64)
            if sample.shape != (int(meta['samples']),int(mask.sum())):
                raise ValueError('Unexpected ensemble dimensions')
            ensembles[label] = sample
        for label,sample in ensembles.items():
            if not np.isfinite(sample).all() or np.any(sample<0) or not np.isfinite(target).all() or np.any(target<0):
                raise ValueError('Scores require finite nonnegative physical rain')
            point = marginal_crps(sample,target); points[label].append(point)
            hits[label] += central_hits(sample,target)
            vs = (deterministic_variogram_score(sample[0],target,pairs,weights,variogram_power)
                  if len(sample)==1 else variogram_score(sample,target,pairs,weights,variogram_power,512))
            rows.append({'method':label,'date':date,'ensemble_members':len(sample),
                         'mse_mean_field':float(np.mean((sample.mean(axis=0)-target)**2)),
                         'energy_score':rms_energy(sample,target,energy_pairs,seed+int(date.replace('-',''))),
                         'variogram_score':vs,'crps':float(point.mean())})
            if label != 'Raw WRF' and (not plot_max_dates or number<plot_max_dates):
                rainfall_map(output_dir/'rainfall_maps'/label/(date+'.png'), date,label,sample,target,wrf_grid,mask,lat,lon)
        print(f'[evaluate] {number+1}/{len(dates)} {date}',flush=True)
    write_csv(output_dir/'daily_metrics.csv',rows)
    summaries, calibration_rows = [], []
    np.save(output_dir/'dates.npy',np.array(dates))
    for label in methods:
        own = [row for row in rows if row['method']==label]
        coverage = hits[label]/(len(dates)*int(mask.sum()))
        summary = {'method':label,'dates':len(dates),'ensemble_members':own[0]['ensemble_members'],
                   **{key:float(np.mean([row[key] for row in own])) for key in FIELDS[:-1]},
                   'calibration_area_physical':calibration_area(coverage)}
        summaries.append(summary)
        np.save(output_dir/(label.replace(' ','_')+'_daily_crps.npy'),np.array(points[label]))
        calibration_rows += [{'method':label,'nominal_coverage':float(a),'physical_coverage':float(c),'hits':int(h),
                              'cases':len(dates)*int(mask.sum())} for a,c,h in zip(ALPHA,coverage,hits[label])]
    write_csv(output_dir/'comparison.csv',summaries)
    write_csv(output_dir/'calibration.csv',calibration_rows)
    title = 'Full-year evaluation' if complete else 'PARTIAL smoke-test evaluation (not full-year results)'
    markdown = ['# '+title,'','| Method | MSE | Energy Score | Variogram Score | CRPS | Physical calibration area |',
                '|---|---:|---:|---:|---:|---:|']
    markdown += ['| '+row['method']+' | '+' | '.join(f'{row[key]:.6f}' for key in FIELDS)+' |' for row in summaries]
    markdown += ['',f'Dates: {len(dates)}. Locations: {mask.sum()}. Lower is better for these numerical criteria.',
                 'Calibration uses physical inclusive central coverage, not historical zero-tie weighting.',
                 'Outline on maps indicates TCCIP availability; raw WRF retains its complete grid.']
    (output_dir/'comparison.md').write_text('\n'.join(markdown)+'\n')
    tex = ['\\begin{tabular}{lrrrrr}','\\toprule','Method & MSE & ES & VS & CRPS & Calibration area \\\\','\\midrule']
    tex += [row['method'].replace('_',r'\_')+' & '+' & '.join(f'{row[k]:.6f}' for k in FIELDS)+r' \\' for row in summaries]
    tex += [r'\bottomrule',r'\end{tabular}']
    (output_dir/'comparison.tex').write_text('\n'.join(tex)+'\n')
    fig, axes = plt.subplots(1,len(methods),figsize=(4*len(methods),6),squeeze=False,constrained_layout=True)
    for ax,label in zip(axes.flat,methods):
        image = map_axis(ax,score_grid(np.mean(points[label],axis=0),mask),mask,lat,lon,label,vmin=0,vmax=10)
    fig.colorbar(image,ax=list(axes.flat),label='Mean CRPS (mm/day)',extend='max',shrink=.8)
    fig.suptitle(title+'; TCCIP availability outline');fig.savefig(output_dir/'mean_crps.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,6),constrained_layout=True)
    for label in methods:ax.plot(ALPHA,hits[label]/(len(dates)*int(mask.sum())),label=label)
    ax.plot([0,1],[0,1],'k--',label='Reference');ax.set(xlabel='Nominal central coverage',ylabel='Physical coverage',title=title)
    ax.legend();ax.grid(alpha=.2);fig.savefig(output_dir/'calibration.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,key in zip(axes.flat,FIELDS[:-1]):
        for label in methods:ax.plot(dates,[r[key] for r in rows if r['method']==label],label=label,linewidth=1)
        ax.set_title(key);ax.set_xticks(np.arange(0,len(dates),max(1,len(dates)//6)))
        ax.tick_params(axis='x',labelrotation=30,labelsize=7);ax.legend(fontsize=7)
    fig.savefig(output_dir/'daily_metrics.png',dpi=150);plt.close(fig)
    body = '<html><meta charset="utf-8"><title>'+html.escape(title)+'</title><body><h1>'+html.escape(title)+'</h1>'
    body += '<pre>'+html.escape('\n'.join(markdown))+'</pre>'
    for name in ('comparison.csv','comparison.tex','daily_metrics.csv','calibration.csv','evaluation_manifest.json'):
        body += f'<p><a href="{name}">{name}</a></p>'
    for name in ('mean_crps.png','calibration.png','daily_metrics.png'):
        body += f'<p><img src="{name}" style="max-width:100%"></p>'
    body += '<h2>Generated rainfall maps</h2>'
    for file in sorted((output_dir/'rainfall_maps').glob('*/*.png')):
        relative=file.relative_to(output_dir).as_posix();body+=f'<p><a href="{relative}">{html.escape(relative)}</a></p>'
    (output_dir/'report.html').write_text(body+'</body></html>')
    write_json(state_path,{**protocol,'state':'completed'})
    print(output_dir/'comparison.md',flush=True)
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-dirs',type=Path,nargs='+',required=True)
    parser.add_argument('--labels',nargs='+',required=True)
    parser.add_argument('--arrays-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--energy-pairs',type=int,default=50000)
    parser.add_argument('--plot-max-dates',type=int,default=0,help='0 writes a rainfall map for every date and model')
    args=parser.parse_args()
    evaluate(args.inference_dirs,args.labels,args.arrays_dir,args.output_dir,
             allow_partial=args.allow_partial,energy_pairs=args.energy_pairs,plot_max_dates=args.plot_max_dates)
