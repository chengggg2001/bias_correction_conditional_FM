> HISTORICAL DOCUMENT. This describes a superseded implementation. Start with [the current README](../../README.md).

# WRF-conditioned Flow Matching 降雨生成：方法、進度與 PI 稿件素材

更新日期：2026-12-22。新版資料與模型已實作並通過 CPU preflight，尚未正式訓練；下列方法段落是已實作規格，並非新版效能結論。

## 1. 研究問題

給定 WRF 預報，生成與 TCCIP 網格一致的日降雨 ensemble。以 log-rainfall flow 作為基準，後續另研究是否能以隨機化處理降雨在零的 point mass，改善分布預測。當前版本不對零值做隨機化。

## 2. 已定案且實作的方法

- WRF 與 TCCIP 日雨量皆使用 log(0.1+r)；訓練目標、Gaussian 初始分布、linear path 和 ODE 積分全部在此 log 空間。
- 其餘 20 個 WRF 變量使用訓練期觀測值逐變量標準化，缺值補零，並各附一個 missing01 channel（1=缺值）。指標來自原始未補值資料，不從標準化後是否為零反推。
- WRF condition 共 41 channels：日雨量 1 + (標準化 value, missing01) × 20。
- 速度場空間輸入共 43 channels：當前 flow state x_t、固定 TCCIP domain 的 missing01、41 WRF channels；另提供時間 t。真實 TCCIP x_1 只作為訓練終點，不是生成時的 condition。
- 網格張量採 H×W=80×60（寬×高即 60×80），有效位置 1412。延續既有 domain：WRF 條件只保留這些位置，網格外數值補零、missing01=1。
- Encoder-decoder 有三次下採樣，80×60→40×30→20×15→10×7，通道 32→64→128→256；搭配 skip connections 上採樣還原。每個 block 含兩層 3×3 卷積、GroupNorm、GELU、dropout=0.1，最後輸出一個 velocity channel。時間注入每個 encoder level。模型共有 2,049,697 個參數。

## 3. 兩種起始分布與 loss

A. uninformative：有效位置上獨立 N(0,1)。

B. wrf_global：有效位置上獨立 N(log(0.1+WRF), sigma²)。其中 sigma² 為訓練期所有日期、所有有效位置的 WRF–TCCIP log 殘差平方平均；不使用當日測試 TCCIP，不按日更新尺度。

    sigma² = mean_train,valid [log(0.1+WRF) - log(0.1+TCCIP)]²
           = 2.8519295291123217
    sigma = sqrt(sigma²) = 1.688765682121804

兩者皆採線性路徑、均勻時間、終點零噪音：

    x_t = (1-t)x_0 + t x_1
    target = x_1-x_0
    loss = E[sum_valid (u_theta(x_t,t,c,missing)-target)² / N_valid]

每個 pair 共用一個 Gaussian start，抽八個時間樣本。全域 variance 在資料建立時重算並凍結於 metadata；checkpoint 保存 prior 定義與數值。

## 4. 訓練與生成設定

- Split：1980–2020 訓練、2021 驗證、2022 測試。標準化與 variance fitting 只使用訓練期。
- 目前 config 延續 AdamW、lr=0.001、weight decay=1e-5、cosine decay 到 0.01 倍、batch=32、最多 3000 epochs、early stopping patience=100、seed=42。
- 使用重新抽樣估計的 validation FM loss 選 best.pt。
- 生成使用 RK4 100 steps，預設每日 1000 members。log 狀態不在積分中裁切；最後以 max(exp(x)-0.1,0) 輸出物理雨量供評估。
- 此網路較舊 CNN 大；當前環境無 CUDA，正式 batch 的 GPU 記憶體與工時尚未量測。

## 5. 資料與程式交付位置

Repo：`/home/peter102723/bias_correction_conditional_FM`。

- 模型：`model/LogRainFlow.py`。
- 資料 loader／prior：`model/log_flow_data.py`。
- 資料建立：`scripts/prepare_log_rain_flow_data.py`。
- 訓練／生成：`scripts/train_log_rain_flow.py`、`scripts/infer_log_rain_flow.py`。
- 兩份 config：`configs/log_flow_uninformative.json`、`configs/log_flow_wrf_global.json`。
- 英文方法與操作說明：`docs/LOG_RAIN_FLOW.md`。
- 測試／真實資料 preflight：`tests/test_log_rain_flow.py`、`scripts/check_log_rain_flow.py`。

新資料：`/home/peter102723/test/afm_grid_setup/datasets/log_flow_41ch_20261222`。

磁碟保存 `[15706,41,1412]` 條件資料；TCCIP 真值另存。43-channel tensor 必須在每個 flow time 以 x_t 與 mask 動態組合，不能將真實 TCCIP 預先拼成生成條件。資料保留原始單位的雨量，loader 僅做一次 log 轉換。

完整來源 checksum、標準化資訊、缺值統計、train-only log-MSE 與新 schema 均存於 dataset metadata。舊資料與舊 VelocityCNN 保留，舊 checkpoint 不可載入新模型。

## 6. 驗證進度

五項自動測試通過：缺值／真實標準化零的區別、Gaussian variance 與 std、masked FM loss／mask polarity、實際各層空間尺寸與梯度／時間條件／checkpoint 重載，以及 100-step RK4 在負 log 狀態下的解析案例。

兩種 prior 都以真實 80×60 資料通過 forward/backward、checkpoint 序列化重載，以及兩步 RK4 短推論；這些不代表已完成模型訓練或全年推論。

Preflight 記錄：`/home/peter102723/test/afm_grid_setup/experiments/log_flow_20261222/checks/preflight.json`。

## 7. 既有結果與觀察

舊版原始資料實驗（365 天、1412 位置）有以下描述性結果，尚不可當作新版 encoder-decoder 的結果：

| Method | MSE | CRPS | ES | VS |
|---|---:|---:|---:|---:|
| Raw WRF | 154.519059 | 4.444259 | 8.826429 | 2.038966 |
| afm005 | 98.029851 | 2.424840 | 4.690044 | 0.885840 |
| afm039 | 96.388641 | 2.448398 | 4.741590 | 0.866830 |

來源為 `reports/poster/afm005_afm039_poster_package_2026-12-04/package_metadata.json`。舊版本的 channels／速度場架構與新方法不同，且僅一個 training seed，不據此宣稱新版效能或顯著性。

研究者指出，既有全域 RMSE 設定的 calibration 診斷呈現預測分布變異不足。乾燥樣本比例高、共用全域尺度對降雨情境偏小，是待檢驗的可能解釋；不是此次新模型的結果或已確認因果關係。保留這項觀察，作為後續 noise／零值 point-mass 隨機化實驗的動機。

## 8. PI 稿件後續素材與尚待完成項目

新版尚需完成 GPU 訓練、checkpoint 選取、全年生成與評估。五項主評估為 ensemble-mean MSE、Energy Score、Variogram Score、pointwise CRPS 與 marginal calibration。

評估在原始物理雨量空間，以同一批日期／位置及原始 WRF baseline 比較。既有 evaluator 的 ES 使用 RMS-scaled norm 與 distinct-pair Monte Carlo；VS 使用 p=0.5、0.25 度 cutoff、正規化 inverse-distance weights 與 finite-ensemble correction；CRPS 使用 empirical M² denominator。Marginal calibration 有 physical coverage 與零值加權兩種歷史版本，論文需明確選定並記錄。新 inference 尚未串接自動評估，不能假設舊工具直接相容。

供 PI 撰文的交付項目為此方法文件、定案 config／Git SHA、實驗結果表、CRPS 空間圖、calibration 圖與降雨案例，並附完整資料及 checkpoint provenance。此輪完成資料與模型修改；尚未提交 Slurm，尚無新版訓練結果。
