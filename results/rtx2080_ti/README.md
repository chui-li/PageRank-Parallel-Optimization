# RTX 2080 Ti 伺服器平台結果

由吳靜雯 (314581002) 於 2026-11-26 在實驗室伺服器 EVA-241-123 上以 `run_server.sh` 執行，使用與其他平台相同的共用程式。這台機器負責報告中的跨 GPU 檢查、1 到 10 核心的 CPU 分析、收斂研究，以及與 GAP 的外部比對。

## 環境

| 項目 | 設定 |
|---|---|
| CPU | 2 × Intel Xeon Silver 4210（每顆 10 核心、2.2 GHz），只用第一顆的 10 個實體核心（`taskset -c 0-9,20-29`） |
| GPU | NVIDIA GeForce RTX 2080 Ti（11 GB），GPU 0 |
| 記憶體 | 125 GiB |
| 軟體 | Ubuntu 22.04、g++ 11.4、CUDA 11.8（`ARCH=sm_75`）、驅動 535.288.01 |
| 計時 | CPU：固定 20 輪 × 5 次取中位數，threads = 1、2、4、8、10；GPU：block 256，每次量測前暖機 100 次，20 輪 × 10 次取中位數，CUDA events 計時 |

沒有安裝 `numactl`，所以只用 `taskset` 綁核心，記憶體配置靠 first touch。伺服器是共用的，執行期間 load average 曾到 2.99（見 `run_server.log`）。

## GPU：三種映射與門檻掃描

每輪 kernel 時間（ms，中位數）。粗體為該圖最快的設定。最後兩欄：thread 時間 ÷ T64 時間（大於 1 代表 hybrid 較快），以及 warp 時間 ÷ thread 時間（小於 1 代表 warp 較快）。

| 圖 | thread | warp | T8 | T16 | T32 | T64 | T128 | T64 加速 | warp ÷ thread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roadNet-CA | **0.378** | 9.831 | 0.388 | 0.382 | 0.382 | 0.382 | 0.382 | 0.99× | 26.01 |
| web-Google | 0.364 | 2.820 | 0.621 | 0.384 | 0.271 | 0.258 | **0.250** | 1.41× | 7.75 |
| soc-LiveJournal1 | 5.364 | 15.850 | 6.852 | 5.454 | **4.951** | 5.015 | 5.198 | 1.07× | 2.95 |
| com-Orkut | 22.852 | 16.534 | 15.379 | 14.548 | **13.867** | 14.996 | 18.187 | 1.52× | 0.72 |
| cit-Patents | **1.305** | 12.385 | 2.863 | 1.684 | 1.396 | 1.359 | 1.352 | 0.96× | 9.49 |
| wiki-Talk | **0.413** | 7.885 | 0.567 | 0.479 | 0.436 | 0.424 | 0.424 | 0.97× | 19.10 |

- warp 在 RoadNet 比 thread 慢 26.0 倍；唯一 warp 比 thread 快的是 com-Orkut（0.72）。這點和 RTX 4090（1.51）、RTX 3060 Laptop（1.03）不同，原因未量測。
- hybrid T64 在 web-Google、soc-LiveJournal1、com-Orkut 比 thread 快 1.07–1.52 倍，在三張平坦圖上為 0.96–0.99 倍，方向與另外兩張 GPU 一致。
- 這台機器上 com-Orkut 與 soc-LiveJournal1 最快的門檻是 T32，web-Google 是 T128。

## GPU：20 輪的分段成本

單位 ms。`kernel` 為 20 輪合計；`合計` = 分組 + H2D + kernel + D2H，不含 CUDA 初始化與讀檔。

| 圖 | 映射 | 分組 | H2D | kernel | D2H | 合計 |
|---|---|---:|---:|---:|---:|---:|
| roadNet-CA | thread | 0.00 | 8.87 | 7.56 | 1.72 | 18.15 |
| roadNet-CA | T64 | 3.63 | 11.22 | 7.65 | 1.59 | 24.09 |
| web-Google | thread | 0.00 | 6.51 | 7.28 | 0.82 | 14.60 |
| web-Google | T64 | 1.18 | 7.85 | 5.17 | 0.78 | 14.98 |
| soc-LiveJournal1 | thread | 0.00 | 70.26 | 107.28 | 4.25 | 181.79 |
| soc-LiveJournal1 | T64 | 9.92 | 75.38 | 100.30 | 4.57 | 190.17 |
| com-Orkut | thread | 0.00 | 214.48 | 457.05 | 2.65 | 674.17 |
| com-Orkut | T64 | 7.75 | 217.86 | 299.92 | 2.55 | 528.10 |
| cit-Patents | thread | 0.00 | 21.82 | 26.09 | 3.27 | 51.18 |
| cit-Patents | T64 | 6.04 | 25.89 | 27.18 | 3.18 | 62.29 |
| wiki-Talk | thread | 0.00 | 9.21 | 8.25 | 2.06 | 19.53 |
| wiki-Talk | T64 | 2.97 | 11.96 | 8.48 | 1.92 | 25.33 |

20 輪時，只有 com-Orkut 的 hybrid 在加計分組與傳輸後總時間較短（674.17 → 528.10 ms）；其他五張圖的 hybrid 合計都比 thread 長。

## CPU：OpenMP 排程（10 核心）

加速比相對於同一台機器的 serial 版本；imbalance = 最慢執行緒時間 ÷ 平均執行緒時間（1.00 為完全平衡）。dynamic 的 chunk 為 256。

| 圖 | serial ms | static ms | static 加速 | static imbalance | dynamic ms | dynamic 加速 | dynamic imbalance |
|---|---:|---:|---:|---:|---:|---:|---:|
| roadNet-CA | 14.87 | 2.40 | 6.21× | 1.06 | 2.63 | 5.64× | 1.00 |
| web-Google | 20.95 | 2.85 | 7.34× | 1.20 | 2.51 | 8.33× | 1.00 |
| soc-LiveJournal1 | 220.09 | 70.04 | 3.14× | 2.65 | 26.79 | 8.21× | 1.00 |
| com-Orkut | 652.23 | 126.66 | 5.15× | 1.63 | 73.26 | 9.13× | 1.00 |
| cit-Patents | 73.40 | 12.62 | 5.82× | 1.49 | 9.45 | 7.77× | 1.00 |
| wiki-Talk | 17.93 | 5.37 | 3.34× | 2.36 | 3.16 | 5.67× | 1.00 |

- soc-LiveJournal1 在 static 下最慢的執行緒做了平均的 2.65 倍；改用 dynamic 後降到 1.00，每輪時間減少 61.7%（只看 pull 迴圈為 62.8%）。
- 平坦的 roadNet-CA 在 2 到 10 執行緒時 static 都比 dynamic 快 10–16%，static 的 imbalance 最多 1.06。
- 10 核心 dynamic 相對 serial 的加速比為 5.6–9.1 倍。完整的 1、2、4、8、10 執行緒數據在 `omp_scalability.csv`。

## 正確性

與同輪數（20 輪）FP64 serial 參考比較，六張圖中的最大 L1 誤差與最小前 100 名重疊率：

| 版本 | 最大 L1 | 前 100 名重疊 |
|---|---:|---:|
| serial_fp32 | 3.52e-07 | 1.00 |
| omp_static_8t | 3.52e-07 | 1.00 |
| omp_dynamic_8t | 3.52e-07 | 1.00 |
| gpu_thread | 3.51e-07 | 1.00 |
| gpu_warp | 1.92e-07 | 1.00 |
| gpu_hybrid_T8 | 1.92e-07 | 1.00 |
| gpu_hybrid_T32 | 1.92e-07 | 1.00 |
| gpu_hybrid_T64 | 1.92e-07 | 1.00 |
| gpu_hybrid_T128 | 1.92e-07 | 1.00 |

## 收斂研究

六個版本（serial FP64、serial FP32、OpenMP dynamic 8t、GPU thread、warp、hybrid T64）都跑到 tol = 1e-4，並與 FP64 固定點（tol = 1e-12）比較。六個版本在每張圖上需要的輪數完全相同：

| 圖 | 收斂輪數 | 與固定點的最大 L1 | 前 100 名重疊 |
|---|---:|---:|---:|
| roadNet-CA | 34 | 4.32e-05 | 1.00 |
| web-Google | 35 | 1.88e-04 | 1.00 |
| soc-LiveJournal1 | 24 | 3.18e-04 | 1.00 |
| com-Orkut | 21 | 3.21e-04 | 1.00 |
| cit-Patents | 10 | 3.65e-05 | 1.00 |
| wiki-Talk | 13 | 4.45e-04 | 1.00 |

## 與 GAP 的外部比對

GAP 用原地更新且捨棄 dangling 質量，所以我們以 `--dangling ignore` 算到收斂（FP64）再比較分數；計時為 8 執行緒、20 輪的每輪時間（ms）。

| 圖 | L1 | 前 100 名重疊 | GAP | 我們 static | 我們 dynamic |
|---|---:|---:|---:|---:|---:|
| roadNet-CA | 2.0e-06 | 1.00 | 2.76 | 2.49 | 2.88 |
| web-Google | 2.4e-06 | 1.00 | 2.91 | 3.35 | 2.99 |
| soc-LiveJournal1 | 2.0e-06 | 1.00 | 32.08 | 83.00 | 32.21 |
| com-Orkut | 2.6e-06 | 1.00 | 89.99 | 140.68 | 90.63 |
| cit-Patents | 9.5e-08 | 1.00 | 10.56 | 14.81 | 10.99 |
| wiki-Talk | 9.2e-07 | 1.00 | 3.04 | 5.45 | 3.55 |

我們的 dynamic 版本比 GAP 慢 0–17%（差最多的是 wiki-Talk）。GAP 的原始輸出在 `gap_logs/`。

## Sentinel（GPU 狀態檢查）

每個 GPU 步驟前後都跑一次 roadNet-CA 的 thread 版本，確認 GPU 狀態沒有改變（容忍 10%）。第一次執行時 `gpu_after`（0.391 ms）比基準（0.524 ms）快了 25%，判定為失敗；原因不確定（可能是 GPU 閒置時的降頻或 CPU 競爭）。加入熱機與時脈記錄後刪除基準重跑，之後的三次量測為 0.378、0.387、0.379 ms，時脈 1845–1905 MHz、P0，全部通過。正式結果（`gpu.csv`）來自重跑那次。

## 已知限制

- 伺服器沒有開放 GPU 效能計數器（`ERR_NVGPUCTRPERM`），所以這台機器沒有 Nsight Compute 資料。
- 伺服器是共用的，CPU 計時可能受其他使用者影響；跨機器請比較比例，不要比較絕對時間。
- CPU 結果中的 serial 每張圖各有兩列（`omp_scalability.csv` 內兩組排程各自重跑一次 serial 基準），兩者相差不到 3%。

## 檔案

| 檔案 | 內容 |
|---|---|
| `gpu.csv` | GPU 三種映射 × 門檻的計時與分段成本（42 列） |
| `omp_scalability.csv` | OpenMP static / dynamic × 1、2、4、8、10 執行緒 |
| `serial.csv` | serial FP32 / FP64 基準 |
| `correctness.csv` | 各版本與 FP64 參考的 L1、最大誤差、前 100 名重疊 |
| `convergence.csv` | 收斂研究 |
| `graph_stats.csv` | 六張圖的入度統計（D_skew、U_thread、U_warp、各門檻的高度數比例） |
| `time_vs_gap.csv` | 與 GAP 的每輪時間比較（原檔無表頭，已補上欄名） |
| `gap_logs/` | GAP 的原始輸出 |
| `sentinel.csv` | sentinel 紀錄（後幾列多了時脈欄位，已補上欄名） |
| `sentinel_baseline.txt` | sentinel 基準值 |
| `machine_server.txt` | 硬體與軟體資訊（lscpu、nvidia-smi、nvcc、g++） |
| `run_server.log` | 完整執行紀錄，包含失敗與重跑的部分 |
| `graph_samples/` | `scripts/graph_samples.py` 在這台伺服器上產生的六張圖入度分布與 150 點抽樣（報告 Figure 1、3 的資料） |
