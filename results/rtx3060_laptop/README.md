# RTX 3060 Laptop 實驗結果

這個資料夾是 PageRank 專題在 **RTX 3060 Laptop** 筆電上的完整量測結果，包含 CPU（serial、OpenMP）與 GPU（thread、warp、hybrid）兩部分。專題背景與演算法見[專案 README](../../README.md)，重跑步驟見[操作手冊](../../docs/RUNBOOK.md)。

## 重點

- **hybrid（T=64）在有 hub 的圖上比 thread 版快**：Orkut 1.36×、Google 1.26×、LiveJournal 1.07×。在平坦圖上持平或略慢（0.96–1.00×）。
- **warp 版在每張圖上都比 thread 版慢**，RoadNet 慢 26.5×，Orkut 只慢 3%。
- **算進前處理與傳輸後，跑 20 輪時只有 Orkut 的 hybrid 划算**，總時間少 19%。
- **CPU 用 dynamic 排程能消除負載不均**：LiveJournal 8 threads 的 imbalance 從 2.11 降到 1.03，每輪時間少 33%。
- **GPU 每輪比 8 threads 的 CPU 快 3.5–6.3×**（hybrid T=64 對 static、dynamic 中較快者）。
- **所有版本都正確**：與 FP64 參考的 L1 誤差最大 3.5e-7，前 100 名完全重疊。

## 測試環境

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop（6 GB，30 SMs，以 `sm_86` 編譯） |
| CPU | Intel Core i7-11375H，4 核 8 緒 |
| 系統 | Windows 11 + WSL2 Ubuntu |
| PageRank | FP32，固定 20 輪，d = 0.85 |
| GPU 計時 | 暖機 10 輪，重複 10 次取中位數，block size 256 |
| CPU 計時 | 暖機 1 輪，重複 5 次取中位數，`OMP_PROC_BIND=close OMP_PLACES=cores` |

除非另外註明，下面的時間都是**整輪時間**（ms/iter），不含前處理與資料傳輸。

## GPU：thread、warp、hybrid

| 圖 | thread | warp | hybrid T=64 | warp ÷ thread | hybrid 加速比 |
|---|---:|---:|---:|---:|---:|
| roadNet-CA | 0.864 | 22.943 | 0.866 | 26.5 | 1.00× |
| cit-Patents | 3.095 | 28.873 | 3.186 | 9.3 | 0.97× |
| wiki-Talk | 0.848 | 18.328 | 0.888 | 21.6 | 0.96× |
| web-Google | 0.811 | 6.723 | 0.641 | 8.3 | **1.26×** |
| soc-LiveJournal1 | 9.452 | 37.097 | 8.867 | 3.9 | **1.07×** |
| com-Orkut | 41.378 | 42.733 | 30.396 | 1.03 | **1.36×** |

hybrid 加速比 = thread 時間 ÷ hybrid 時間。前三張是平坦圖，後三張有 hub。

### 門檻 T 的影響

| 圖 | T=8 | T=16 | T=32 | T=64 | T=128 |
|---|---:|---:|---:|---:|---:|
| roadNet-CA | 0.874 | 0.868 | 0.867 | **0.866** | 0.868 |
| cit-Patents | 6.686 | 4.075 | 3.284 | 3.186 | **3.184** |
| wiki-Talk | 1.217 | 1.021 | 0.925 | 0.888 | **0.881** |
| web-Google | 1.485 | 1.000 | 0.697 | 0.641 | **0.637** |
| soc-LiveJournal1 | 16.222 | 12.440 | 9.812 | **8.867** | 9.145 |
| com-Orkut | 40.054 | 37.667 | 33.815 | **30.396** | 33.258 |

T=64 在每張圖上與最佳值的差距都不到 1%。T 太小會把低入度頂點也交給 warp kernel，LiveJournal 在 T=8 時反而比 thread 版慢 72%。

### 含前處理與傳輸的總時間（20 輪，ms）

| 圖 | thread | hybrid T=64 |
|---|---:|---:|
| roadNet-CA | **27.5** | 35.9 |
| cit-Patents | **86.4** | 101.1 |
| wiki-Talk | **28.3** | 45.4 |
| web-Google | **23.1** | 31.8 |
| soc-LiveJournal1 | **256.1** | 260.6 |
| com-Orkut | 1013.3 | **818.5** |

依這組數據，hybrid 的額外成本在 Orkut 約 3 輪回本，LiveJournal 約 28 輪，Google 約 72 輪。前處理時間在各次執行間變動很大（約 0.7–29 ms），小圖的回本輪數因此只能當參考：Google 改用 T=128 那筆數據計算，只要約 20 輪。

## CPU：static 與 dynamic（8 threads）

| 圖 | static | dynamic | dynamic 省下的時間 | static imbalance | dynamic imbalance |
|---|---:|---:|---:|---:|---:|
| roadNet-CA | 3.07 | 3.49 | −14% | 1.16 | 1.06 |
| cit-Patents | 33.60 | 19.71 | 41% | 1.50 | 1.06 |
| wiki-Talk | 6.42 | 4.01 | 37% | 2.00 | 1.02 |
| web-Google | 5.07 | 3.63 | 29% | 1.36 | 1.06 |
| soc-LiveJournal1 | 83.45 | 55.80 | 33% | 2.11 | 1.03 |
| com-Orkut | 178.85 | 155.85 | 13% | 1.30 | 1.01 |

dynamic 的 chunk 為 256。imbalance 是最慢 thread 的忙碌時間 ÷ 平均值，1.00 代表完全平均。這臺只有 4 個實體核心，8 threads 是每核心 2 個 thread（SMT），不能當成 8 核心的擴展性。1、2、4 threads 的數據在 `omp_scalability.csv`。

## Nsight Compute：為什麼 hybrid 有效

| 圖 | 版本 | 活躍 lane（最多 32） | 占用率 | DRAM 頻寬使用率 | kernel 時間 |
|---|---|---:|---:|---:|---:|
| com-Orkut | thread | 9.17 | 72.7% | 49.9% | 41.4 ms |
| com-Orkut | warp | 12.78 | 90.6% | 28.4% | 49.2 ms |
| com-Orkut | hybrid，thread 部分 | 19.09 | 93.6% | 48.8% | 11.0 ms |
| com-Orkut | hybrid，warp 部分 | 14.62 | 88.3% | 56.5% | 18.8 ms |
| roadNet-CA | thread | 25.38 | 92.7% | 15.9% | 1.0 ms |
| roadNet-CA | warp | 8.33 | 96.9% | 0.5% | 31.3 ms |

- **Orkut**：thread 版平均只有 9 條 lane 在工作，因為同一個 warp 要等入度最大的頂點。把高入度頂點分出去後，thread 部分升到 19 條。
- **RoadNet**：最大入度只有 12，warp 版的 32 條 lane 大多閒置。

ncu 會鎖定基本頻率，所以這裡的時間只適合比較版本間的相對差異。

## 延伸實驗：頂點編號順序

同一張圖用原始、依入度遞減、隨機三種編號，比較 thread 版與 hybrid（T=64）：

| 圖 | thread 原始 | thread 依入度 | thread 隨機 | hybrid 原始 | hybrid 依入度 | hybrid 隨機 |
|---|---:|---:|---:|---:|---:|---:|
| roadNet-CA | 0.871 | 0.876 | 1.318 | 0.878 | 0.893 | 1.336 |
| cit-Patents | 3.218 | 3.598 | 4.935 | 3.271 | 3.642 | 4.972 |
| wiki-Talk | 0.865 | 0.843 | 0.963 | 0.907 | 0.891 | 0.980 |
| web-Google | 0.864 | 0.989 | 0.819 | 0.725 | 0.680 | 0.711 |
| soc-LiveJournal1 | 9.495 | 14.134 | 20.339 | 8.918 | 11.609 | 20.027 |
| com-Orkut | 41.273 | 58.077 | 65.485 | 30.646 | 37.029 | 58.386 |

依入度排序讓同一個 warp 內的工作量幾乎相等（U_thread 都在 0.97 以上），但 LiveJournal 與 Orkut 的 thread 版反而慢了 49% 與 41%。我們推測是重新編號破壞了原本的記憶體區域性；重排後的圖沒有量快取計數器，所以尚未證實。

## 正確性

每個版本都與同樣跑 20 輪的 FP64 serial 結果比較。六張圖的所有 CPU 與 GPU 版本，L1 誤差在 6.3e-8 到 3.5e-7 之間，前 100 名重疊皆為 1.0。重新編號的實驗中，L1 誤差最大為 8.4e-7，前 100 名重疊同樣為 1.0。

## 檔案說明

| 檔案 | 內容 |
|---|---|
| `graph_stats.csv` | 六張圖的入度統計、U_thread、U_warp、各門檻的高入度比例 |
| `serial.csv` | serial 的 FP32 與 FP64 時間 |
| `omp_scalability.csv` | **CPU 主要數據**：static、dynamic × 1/2/4/8 threads |
| `omp_rerun.csv`、`omp_scalability_old.csv` | roadNet-CA 的重跑紀錄，與換入重跑數據前的舊表 |
| `gpu.csv` | **GPU 主要數據**：roadNet-CA、web-Google、soc-LiveJournal1、com-Orkut |
| `gpu_holdout.csv` | **GPU 主要數據**：cit-Patents、wiki-Talk |
| `gpu_cold.csv` | 暖機不足的第一輪量測，只供對照 |
| `gpu_holdout_slow.csv` | GPU 處於降速狀態時的量測，只供對照 |
| `ncu_summary.csv` | Nsight 計數器的平均值 |
| `ncu/<圖>_<版本>.csv` | Nsight 原始輸出 |
| `ncu/locality_<圖>.csv` | thread 版的 L2 命中率、DRAM 讀取量等記憶體計數器 |
| `*_reorder.csv` | 頂點編號實驗，圖名格式為 `<圖>:<順序>` |
| `correctness.csv` | 各版本對 FP64 參考的誤差 |
| `ref/<圖>_fp64_20.f64` | FP64 參考排名向量（`gpu.f64`、`tmp.f64` 是暫存檔） |
| `logs/` | OpenMP 與重排實驗的執行紀錄、CPU 資訊 |

## 解讀數據時請注意

- **cit-Patents 的 dynamic 加速比偏高。** `omp_scalability.csv` 中這組的 serial 基準是 85.5 ms，static 那組只有 52.9 ms，所以檔案裡的 4.34× 不可靠。改用 52.9 ms 計算約為 2.7×。
- **CPU 時間在不同次執行間會變動。** 重排實驗的原始編號等於再量一次：LiveJournal 與 Orkut 仍是 dynamic 較快，但 web-Google 變成 static 較快（3.13 對 3.66 ms）。小圖上兩種排程的差距不宜過度解讀。
- **筆電 GPU 會降速。** 降速時 cit-Patents 的 thread 版從 3.09 ms 變成 19.78 ms。重跑時請先確認 roadNet-CA 的 thread 版約為 0.86 ms/iter。
- **跨機器只比較比例**，不要比較絕對時間。

## 重跑

在 WSL2 的專案根目錄執行，完整步驟見[操作手冊](../../docs/RUNBOOK.md)。腳本會寫到 `results/`，不會寫進這個資料夾，跑完要自行搬移。`--csv` 是附加寫入，重跑前請先移走舊檔。

```bash
make ARCH=sm_86
scripts/prepare_datasets.sh
scripts/run_scalability.sh

for g in roadNet-CA cit-Patents wiki-Talk web-Google soc-LiveJournal1 com-Orkut; do
  for v in thread warp hybrid; do
    build/pr_gpu data/$g.bin --name $g --version $v --thresholds 8,16,32,64,128 \
      --warmup 10 --repeat 10 --csv results/gpu.csv
  done
done

scripts/nsight_profile.sh roadNet-CA com-Orkut 64 && python3 bench/ncu_summary.py
scripts/verify_all.sh
scripts/run_reorder.sh
```
