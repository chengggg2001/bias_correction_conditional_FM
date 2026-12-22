#!/usr/bin/env python3
"""Version the validated daily dataset with 20 original-source missing channels."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.log_flow_data import SCHEMA, file_sha256


def expand_conditions(values, raw):
    """Distinguish missing fill-zero from an observed standardized zero."""
    if values.shape != raw.shape or values.ndim != 3 or values.shape[1] != 21:
        raise ValueError('Expected matching [days,21,locations] arrays')
    missing = ~np.isfinite(raw[:, 1:]) | (raw[:, 1:] <= -900)
    if np.any(values[:, 1:][missing] != 0):
        raise ValueError('Base standardized values are not zero at raw missing locations')
    result = np.empty((len(values), 41, values.shape[-1]), dtype=np.float32)
    result[:, 0] = values[:, 0]
    result[:, 1::2] = values[:, 1:]
    result[:, 2::2] = missing
    return result


def prepare(base_dir, raw_path, output_dir, chunk_days=32):
    base_dir, raw_path, output_dir = map(lambda p: Path(p).resolve(), (base_dir, raw_path, output_dir))
    if chunk_days < 1:
        raise ValueError('chunk_days must be positive')
    if output_dir.exists():
        raise FileExistsError('Use a fresh version directory; existing datasets are preserved')
    info = json.loads((base_dir / 'metadata.json').read_text())
    if info['schema'] != 'daily_accumulated_rain_v1' or info['status'] != 'ready':
        raise ValueError('Expected the validated daily-accumulation base dataset')
    for name, record in info['files'].items():
        if file_sha256(base_dir / name) != record['sha256']:
            raise ValueError('Base data changed: ' + name)
    values = np.load(base_dir / 'wrf_conditions_valid.npy', mmap_mode='r')
    raw = np.load(raw_path, mmap_mode='r')
    mask = np.load(base_dir / 'tccip_005_valid_mask.npy').astype(bool)
    dates = np.load(base_dir / 'dates.npy')
    if raw.shape != (len(dates), 21, *mask.shape) or values.shape != (len(dates), 21, int(mask.sum())):
        raise ValueError('Base and original raw channel shapes do not agree')
    expected_raw = info.get('source_sha256', {}).get(raw_path.name)
    raw_hash = file_sha256(raw_path)
    if expected_raw is None or raw_hash != expected_raw:
        raise ValueError('Original raw source does not match the base dataset provenance')
    split = np.load(base_dir / 'split_indices.npz')
    train_indices = split['train']
    if not len(train_indices) or np.any(dates[train_indices] >= np.datetime64('2021-01-01')):
        raise ValueError('Global MSE must use only the declared 1980--2020 training split')
    output_dir.mkdir(parents=True)
    (output_dir / 'build_status.json').write_text(json.dumps({'state': 'building', 'training_started': False}))
    out = np.lib.format.open_memmap(output_dir / 'wrf_conditions_valid.partial.npy', mode='w+',
                                   dtype=np.float32, shape=(len(dates), 41, int(mask.sum())))
    missing_counts = np.zeros(20, dtype=np.int64)
    for begin in range(0, len(dates), chunk_days):
        stop = min(begin + chunk_days, len(dates))
        expanded = expand_conditions(np.asarray(values[begin:stop]), np.asarray(raw[begin:stop])[:, :, mask])
        if not np.isfinite(expanded).all():
            raise ValueError('Nonfinite prepared conditions')
        out[begin:stop] = expanded
        missing_counts += expanded[:, 2::2].sum(axis=(0, 2), dtype=np.int64)
        if begin == 0 or stop == len(dates) or begin % (chunk_days * 100) == 0:
            print(f'[41-channel dataset] {stop}/{len(dates)}', flush=True)
    out.flush()
    del out
    (output_dir / 'wrf_conditions_valid.partial.npy').replace(output_dir / 'wrf_conditions_valid.npy')
    target = np.load(base_dir / 'tccip_005_vector.npy', mmap_mode='r')
    squared_sum, count = 0., 0
    for begin in range(0, len(train_indices), chunk_days):
        idx = train_indices[begin:begin + chunk_days]
        residual = np.log(0.1 + values[idx, 0].astype(np.float64)) - np.log(0.1 + target[idx].astype(np.float64))
        squared_sum += np.square(residual).sum(dtype=np.float64)
        count += residual.size
    global_mse = float(squared_sum / count)
    np.testing.assert_allclose(global_mse, info['training_rainfall_mse']['log']['wrf_tccip_mse'], rtol=1e-7)
    for name in info['files']:
        if name != 'wrf_conditions_valid.npy':
            shutil.copy2(base_dir / name, output_dir / name)
    info.update(schema=SCHEMA, base_dataset_dir=str(base_dir),
                base_metadata_sha256=file_sha256(base_dir / 'metadata.json'),
                original_missing_source={'path': str(raw_path), 'sha256': raw_hash},
                model_input_channels=43,
                tccip_missing_mask='fixed complement of tccip_005_valid_mask; 1=missing/outside domain',
                training_started=False)
    info['training_rainfall_mse']['log']['wrf_tccip_mse'] = global_mse
    info['training_rainfall_mse']['log']['wrf_tccip_rmse'] = float(np.sqrt(global_mse))
    info['wrf_condition_layout'] = {
        'shape': [len(dates), 41, int(mask.sum())],
        'channel_0': 'physical daily WRF mm/day; loader applies log(0.1+r) exactly once',
        'odd_channels_1_to_39': '20 train-standardized predictor values, missing filled with zero',
        'even_channels_2_to_40': 'corresponding missing01: 1=nonfinite or <=-900 in original raw source',
        'missing_count_by_predictor_all_dates': missing_counts.tolist(),
        'spatial_order': 'row-major TCCIP valid mask; values zero and missing01 one outside domain'}
    info['files'] = {p.name: {'sha256': file_sha256(p), 'bytes': p.stat().st_size}
                     for p in output_dir.iterdir() if p.suffix in ('.npy', '.npz')}
    (output_dir / 'metadata.json').write_text(json.dumps(info, indent=2) + '\n')
    (output_dir / 'build_status.json').write_text(json.dumps({
        'state': 'ready', 'training_started': False,
        'metadata_sha256': file_sha256(output_dir / 'metadata.json')}, indent=2) + '\n')
    print(json.dumps({'output_dir': str(output_dir), 'wrf_channels': 41, 'model_channels': 43,
                      'global_train_log_mse': global_mse, 'missing_counts': missing_counts.tolist()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, required=True)
    parser.add_argument('--raw-wrf', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--chunk-days', type=int, default=32)
    args = parser.parse_args()
    prepare(args.base_dir, args.raw_wrf, args.output_dir, args.chunk_days)
