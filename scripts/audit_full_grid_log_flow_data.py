#!/usr/bin/env python3
"""Readable tables, complete sample grids and plots for full-grid WRF review."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.log_flow_data import DailyRainDataset, daily_rain_info, GlobalGaussianPrior, file_sha256
from model.LogRainFlow import LogRainVelocityUNet
import torch


def csv_file(path,rows):
    iterator=iter(rows); first=next(iterator)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(first));writer.writeheader();writer.writerow(first);writer.writerows(iterator)


def audit(directory):
    info=daily_rain_info(directory,verify_hashes=True)
    root=Path(directory); out=root/'audit'; source=Path(info['source_dir'])
    raw=np.load(source/'wrf_21ch_xesmf_bilinear_float16.npy',mmap_mode='r')
    daily=np.load(source/'wrf_regridded_full_grid.npy',mmap_mode='r')
    truth=np.load(root/'tccip_005_vector.npy',mmap_mode='r')
    prepared=np.load(root/'wrf_conditions_full_grid.npy',mmap_mode='r')
    mask=np.load(root/'tccip_005_valid_mask.npy').astype(bool)
    lat=np.load(root/'tccip_005_lat.npy');lon=np.load(root/'tccip_005_lon.npy')
    dates=np.load(root/'dates.npy'); params=np.load(root/'normalization.npz')
    mean,std=params['mean'],params['std'];labels=info['source_labels']
    samples=['1980-01-01','2020-12-31','2021-01-01','2021-12-31','2022-01-01','2022-11-07','2022-12-31']
    records=[]; torch.set_num_threads(2)
    for date in samples:
        idx=int(np.flatnonzero(dates==np.datetime64(date))[0])
        x=np.asarray(raw[idx],np.float64)
        valid=np.isfinite(x[1:])&(x[1:]>-900)
        expected=np.where(valid,(np.where(valid,x[1:],0)-mean[:,None,None])/std[:,None,None],0).astype(np.float32)
        a=np.array(prepared[idx],copy=True)
        np.testing.assert_array_equal(a[1::2],expected)
        np.testing.assert_array_equal(a[2::2],(~valid).astype(np.float32))
        np.testing.assert_array_equal(a[0],np.log(.1+np.asarray(daily[idx],np.float64)).astype(np.float32))
        np.testing.assert_array_equal(a[2::2][:,~mask],(~valid).astype(np.float32)[:,~mask])
        condition,target=DailyRainDataset(root,[idx])[0]
        np.testing.assert_array_equal(condition.numpy(),a)
        np.testing.assert_array_equal(target.numpy(),np.log(.1+np.asarray(truth[idx],np.float64)).astype(np.float32))
        record={'date':date,'loader_exactly_preserves_all_41_channels':True,
                'rain_log_applied_exactly_once':True,
                'observed_wrf_values_outside_tccip_domain':int(valid[:,~mask].sum()),
                'missing_wrf_values_outside_tccip_domain':int((~valid[:,~mask]).sum()),
                'outside_domain_daily_rain_min':float(daily[idx][~mask].min()),
                'outside_domain_daily_rain_max':float(daily[idx][~mask].max())}
        records.append(record)
        if date!='2022-11-07':continue
        valid_t=torch.from_numpy(mask)
        model=LogRainVelocityUNet().eval()
        example_states={}
        target_field=torch.zeros(1,1,*mask.shape);target_field[0,0,valid_t]=target
        for kind in ('wrf_global','uninformative'):
            prior=GlobalGaussianPrior.from_info(kind,valid_t,info)
            start=prior.sample(condition[None],generator=torch.Generator().manual_seed(42))
            state=.5*start+.5*target_field
            full=torch.cat((state,(~valid_t)[None,None].float(),condition[None]),dim=1)
            np.save(out/f'input43_{date}_{kind}_t0.5.npy',full[0].numpy())
            example_states[kind]=state[0,0].numpy()
            with torch.no_grad():
                output=model(state,torch.tensor([[.5]]),(~valid_t)[None,None].float(),condition[None])
                assert output.shape==(1,1,*mask.shape) and torch.isfinite(output).all()
        full=np.load(out/f'input43_{date}_wrf_global_t0.5.npy')
        csv_file(out/f'input43_{date}_wrf_global_t0.5.csv',(
            dict(row=i,column=j,latitude=float(lat[i]),longitude=float(lon[j]),
                 **{f'channel_{c:02d}':float(full[c,i,j]) for c in range(43)})
            for i in range(len(lat)) for j in range(len(lon))))
        csv_file(out/f'raw_to_model_{date}.csv',(
            {'row':i,'column':j,'latitude':float(lat[i]),'longitude':float(lon[j]),
             'tccip_available':int(mask[i,j]),'source_channel':k,'label':labels[k],
             'raw_source_value':float(daily[idx,i,j] if k==0 else x[k,i,j]),
             'model_value':float(a[0 if k==0 else 2*k-1,i,j]),
             'wrf_missing01':0 if k==0 else int(a[2*k,i,j])}
            for k in range(21) for i in range(len(lat)) for j in range(len(lon))))
        fig,axes=plt.subplots(7,6,figsize=(19,20),constrained_layout=True)
        for c,ax in enumerate(axes.flat):
            if c>=41:ax.axis('off');continue
            is_missing=c>0 and c%2==0
            src=0 if c==0 else (c+1)//2
            values=a[c]
            title=f'WRF {c:02d}: {labels[src]}' + (' missing01' if is_missing else ' log rain' if c==0 else ' z-score')
            if is_missing:
                image=ax.imshow(values,cmap='gray_r',vmin=0,vmax=1)
            else:
                masked=values if c==0 else np.ma.masked_where(a[c+1]==1,values)
                image=ax.imshow(masked,cmap='RdBu_r',vmin=-3,vmax=3)
            ax.contour(mask.astype(float),levels=[.5],colors='black',linewidths=.35)
            ax.set_title(title,fontsize=9);ax.tick_params(labelsize=6)
            fig.colorbar(image,ax=ax,shrink=.65)
        fig.suptitle(f'{date}: all 41 WRF channels; outline = TCCIP availability, not WRF mask',fontsize=14)
        fig.savefig(out/f'wrf_channels41_{date}.png',dpi=130);plt.close(fig)
        fig,axes=plt.subplots(1,4,figsize=(15,6),constrained_layout=True)
        items=[((~mask).astype(float),'TCCIP missing01','gray_r',0,1),
               (a[0],'WRF log daily rain: full grid','viridis',None,None),
               (a[4],f'{labels[2]} missing01: raw WRF only','gray_r',0,1),
               (a[3],f'{labels[2]} standardized value','RdBu_r',-3,3)]
        for ax,(values,title,cmap,lo,hi) in zip(axes,items):
            im=ax.imshow(values,cmap=cmap,vmin=lo,vmax=hi);ax.set_title(title,fontsize=10)
            ax.contour(mask.astype(float),levels=[.5],colors='black',linewidths=.6)
            fig.colorbar(im,ax=ax,shrink=.6)
        fig.savefig(out/'target_mask_vs_wrf_context.png',dpi=150);plt.close(fig)
    csv_file(out/'sample_readback_checks.csv',records)
    inventory=[]
    for p in sorted(root.iterdir()):
        if not p.is_file():continue
        row={'file':p.name,'bytes':p.stat().st_size,'shape':'','dtype':'','sha256':''}
        if p.suffix=='.npy':
            array=np.load(p,mmap_mode='r');row.update(shape=str(array.shape),dtype=str(array.dtype))
        elif p.suffix=='.npz':
            with np.load(p) as array:
                row.update(shape='; '.join(f'{k}:{array[k].shape}' for k in array.files),dtype='; '.join(f'{k}:{array[k].dtype}' for k in array.files))
        row['sha256']=info['files'].get(p.name,{}).get('sha256','')
        inventory.append(row)
    csv_file(out/'file_inventory.csv',inventory)
    validation=json.loads((out/'validation.json').read_text())
    source_checks={name:file_sha256(source/name)==item['sha256'] for name,item in info['source_files'].items()}
    assert all(source_checks.values())
    report=['# 完整 WRF 網格資料重建與稽核','',
        f'資料位置：`{root}`','',
        'WRF 保留全部 4,800 網格；TCCIP 有真值 1,412 格、無真值 3,388 格。後者不等同 WRF 缺值或全部為海洋。',
        'WRF 每變量只依自己的原始缺值判定；數值 channel 在真正缺值時補零，missing01=1。',
        '20 個變量的 mean/std 以 1980–2020 全網格實際觀測值重新估計；不沿用只在 TCCIP domain 擬合的舊統計。',
        'WRF rain 及 TCCIP 模型目標已儲存為 log(0.1+r)，loader 不再作 log；原始物理量另存，供稽核及評估。',
        'Gaussian 的全域 log-MSE 仍只用訓練期 TCCIP 有真值位置估計，未引入海上不存在的目標。','',
        '## 所有資料檔','', '| 檔名 | shape | dtype | bytes |','|---|---|---|---:|']
    report += [f"| {r['file']} | {r['shape']} | {r['dtype']} | {r['bytes']} |" for r in inventory]
    report += ['', '## 43 個輸入通道（零起算）','', '| 模型 channel | WRF channel | 原始 channel | 變量 | 處理 |','|---:|---:|---:|---|---|']
    with (out/'channels_43.csv').open() as f:
        report += [f"| {r['model_channel']} | {r['wrf_channel']} | {r['source_channel']} | {r['label']} | {r['processing']} |" for r in csv.DictReader(f)]
    report += ['', '## 可直接檢查的產物','',
        '- `variable_statistics.csv`：全部 21 個來源變量 × train/validation/test × TCCIP 有／無真值區，列出 raw/model 的 min/max/mean/std、缺值及有效零值數。',
        '- `normalization.csv`：20 個變量的訓練期 mean/std/count 及轉換後全網格觀測值均值與標準差。',
        '- `raw_to_model_2022-11-07.csv`：該日全部 4,800 格、21 個變量，共 100,800 列的 raw→model 對照。',
        '- `input43_2022-11-07_wrf_global_t0.5.csv`：該日全部格點的 43-channel 示範輸入。第 0 channel 是固定 seed=42、t=0.5 的稽核示例，不是正式推論產物。',
        '- 兩種 prior 的 `input43_...npy`：可直接讀取完整 43×80×60 tensor。',
        '- `wrf_channels41_2022-11-07.png`：全部條件通道；黑線只是 TCCIP 真值範圍。value 的顏色限於 [-3,3]，未裁切儲存值。',
        '- `target_mask_vs_wrf_context.png`：對照目標缺值與實際 WRF context。',
        '- `sample_readback_checks.csv`：七個跨 split 日期，全網格寫入後讀回與原始資料逐值核對。','',
        '## 驗證結果','', '```json',json.dumps(validation,indent=2),'```','',
        '## 名稱／單位的來源限制','',
        '原資料目錄缺少 metadata 指向的 `wrf_feature_names.npy`。已能從 repo 分組程式確認 RAINNC、T2、TC_925/850/700/500、W_850 及 U/V/Z 群組；U/V/Z 各 slot 的確切壓力層未假造，需原始 feature_names 檔才能補齊。其他氣象變量的物理單位亦未在目前 metadata 明載；CSV 保留來源值與原始 channel 編號供核對。','',
        '所有原始來源檔於重建完成後再次核對 hash，均未改動。新資料尚未用於正式訓練，未更新既有 config、未提交新工作、未取消舊工作。']
    (out/'README_zh.md').write_text('\n'.join(report)+'\n')
    save={'sample_dates_verified':samples,'source_files_unchanged':source_checks,
          'loader_preserves_full_grid':True,'both_prior_43channel_forward_checks_passed':True,
          'training_started':False,'slurm_submitted':False}
    (out/'readback_validation.json').write_text(json.dumps(save,indent=2)+'\n')
    print(json.dumps(save,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    args=parser.parse_args();audit(args.dataset_dir)
