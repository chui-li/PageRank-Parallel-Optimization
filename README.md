# Parallel PageRank and Load Balancing: From OpenMP to CUDA

平行程式設計 期末專題 第 7 組：李宜蓁 (314581005)、吳承恩 (314581033)、吳靜雯 (314581002)

這個專題研究**入度偏斜（in-degree skew）如何影響 PageRank 的平行化**：同一個 pull 式 PageRank，在 CPU 上比較 OpenMP `static` 與 `dynamic` 排程，在 GPU 上比較「一個 thread 算一個頂點」、「一個 warp 算一個頂點」與依入度分流的 **hybrid**，並量測 hybrid 的前處理與資料搬移成本何時值得。完整分析請見期末報告 `PageRank_Final_Report.pdf`。

**課程規則**：所有平行化都是自己寫的，沒有使用 Thrust、CUB、cuGraph 或任何內建平行的函式庫。CUDA 端只用 `cudaMalloc`/`cudaMemcpy`，全域加總用自己寫的 warp shuffle 加 `atomicAdd`。GAP Benchmark Suite 只當作外部對照，不屬於我們的設計。

---

## 主要結果（細節與解釋見報告）

| 問題 | 結果 |
|---|---|
| **CPU：static 還是 dynamic？** | 偏斜圖上 static 的負載不均嚴重（10 核心主機上 LiveJournal 的 imbalance 為 2.65），dynamic（chunk 256）降到 1.00，每輪時間縮短 58.8%（8 核心）到 62.3%（10 核心）。平坦圖上兩者差不多。 |
| **CPU 擴展性** | 8 核心加速比 3.0–7.0×（Wiki-Talk 3.0×，Orkut 7.0×），沒有任何一張圖達到 8×。 |
| **GPU：thread / warp / hybrid** | RTX 4090 上，warp 版在 RoadNet 比 thread 版慢 24.8×，因為入度太小，32 條 lane 大多閒置。hybrid（T=64）在有 hub 的圖上比 thread 版快：Google 1.64×、LiveJournal 1.19×、Orkut 1.21×；在平坦圖上持平或略慢（RoadNet 1.01×、Patents 0.97×、Wiki-Talk 0.93×）。 |
| **跨三代 GPU** | RTX 4090、RTX 2080 Ti、RTX 3060 Laptop 上 hybrid 的優劣方向一致（Google、LiveJournal、Orkut 受益）。大小因機器而異；Orkut 上 Warp 對 Thread 的比值在三張卡之間差很多（約 0.72 到 1.51），原因未量測。 |
| **總成本** | GPU 每輪計算比 8 核心 CPU 快 24–38×。hybrid 的分組加傳輸成本在 Orkut 約 10 輪、Google 約 25 輪、LiveJournal 約 60 輪回本，收斂所需輪數為 21、35、24，所以端到端只有 Orkut 與 Google 划算。 |
| **正確性** | CPU 與三種 GPU 版本對同輪數 FP64 參考的 L1 誤差在 1e-7 量級，前 100 名重疊為 1.0，與 GAP 在收斂時的排名一致。dangling 加總若用 FP32，L1 誤差 0.069；改用 FP64 累加後降到 1e-7 量級。 |

---

## 資料集

SNAP 的六張圖，由 `scripts/prepare_datasets.sh` 下載並轉成二進位 CSC。RoadNet-CA 與 com-Orkut 是無向圖，載入時每條邊視為兩條有向邊。

| 圖 | 頂點 | 邊 | 最大入度 | 入度 ≥ 64 的頂點擁有的邊 |
|---|---|---|---|---|
| roadNet-CA | 1.97M | 5.53M | 12 | 0.0% |
| cit-Patents | 3.77M | 16.5M | 779 | 2.3% |
| wiki-Talk | 2.39M | 5.02M | 3,311 | 17.2% |
| web-Google | 0.88M | 5.11M | 6,326 | 28.0% |
| soc-LiveJournal1 | 4.85M | 68.5M | 13,905 | 39.7% |
| com-Orkut | 3.07M | 234.4M | 33,313 | 77.4% |

前三張稱為平坦圖（flat），後三張稱為有 hub 的圖。資料檔不放在這個壓縮檔裡，請執行下面的腳本下載。

---

## 目錄結構

```
src/
  graph.{hpp,cpp}        載入器：SNAP 邊列表 → 去重、去自迴圈 → CSC，並寫二進位快取
  graphconv.cpp          邊列表轉二進位 CSC
  graphstat.cpp, stats.* 入度統計、D_skew、U_thread、U_warp、各門檻的高度數比例
  pr_serial.cpp          serial pull PageRank（FP32 / FP64，固定輪數或收斂）
  pr_omp.cpp             OpenMP 版（static / dynamic / guided），內含 serial 基準與 imbalance 量測
  hybrid.{hpp,cpp}       hybrid 前處理：依入度分組（兩趟計數、前綴和、搬移，保持原順序）
  gpu/mapping.hpp        thread / warp / hybrid 的索引運算（kernel 與 CPU 模擬共用）
  gpu/pr_gpu.cu          CUDA 版：thread、warp、hybrid 三種映射
  rankcmp.cpp            比較兩個排名向量（L1、最大誤差、前 K 名重疊）
  graphexport.cpp        把清理後的圖匯出成邊列表，給 GAP 使用
scripts/                 資料下載、擴展性掃描、正確性總表、Nsight、GAP 對照
bench/                   run_all.py（統一測試框架）、collect.py、plot.py、ncu_summary.py
tests/                   make test 的測試與獨立 Python 參考實作
docs/                    ARCHITECTURE.md（架構與介面）、RUNBOOK.md（從零重跑）、GAP.md
results/                 本專案實際跑出的 CSV 與 Nsight 原始輸出（見下方說明）
```

---

## 編譯與測試

需求：g++（支援 C++17 與 OpenMP）、Python 3；GPU 版需要 nvcc 與 NVIDIA 驅動。Windows 請用 WSL2 Ubuntu。

```bash
sudo apt install -y build-essential python3 gzip     # CUDA toolkit 另外安裝，見 docs/RUNBOOK.md
make                  # 編譯 build/ 下所有 CPU 工具；找到 nvcc 時一併編譯 pr_gpu
make test             # 應顯示 ALL TESTS PASSED
```

`ARCH` 預設是 `sm_89`（RTX 4090）。其他 GPU 每次編譯都要指定：RTX 2080 Ti 用 `make ARCH=sm_75`，RTX 30 系列用 `make ARCH=sm_86`；`make test` 也要帶同樣的 `ARCH`。

## 快速開始

```bash
scripts/prepare_datasets.sh                              # 下載六張圖、轉檔、輸出 results/graph_stats.csv
build/pr_serial data/web-Google.bin --name web-Google    # serial 基準
export OMP_PROC_BIND=close OMP_PLACES=cores              # 固定執行緒位置，數字才穩
build/pr_omp data/web-Google.bin --name web-Google --threads 1,2,4,8 --schedule dynamic --chunk 256
build/pr_gpu data/web-Google.bin --name web-Google --version hybrid --thresholds 32,64,128 --warmup 10
```

重現完整實驗：

```bash
scripts/run_scalability.sh          # CPU：所有圖 × static/dynamic × 1/2/4/8 threads
python3 bench/run_all.py            # 統一框架：所有版本 × 所有圖，輸出 results/*.csv 與 run_manifest.json
scripts/verify_all.sh               # 每個版本對同輪數 FP64 參考的正確性總表
scripts/nsight_profile.sh roadNet-CA com-Orkut 64    # Nsight Compute 計數器（需要 ncu 權限）
scripts/gap_compare.sh web-Google   # 與 GAP 在收斂時比對排名（需要先取得 GAP 原始碼，見 docs/GAP.md）
python3 bench/collect.py && python3 bench/plot.py    # 彙整與繪圖
```

在 Windows 筆電上從零開始的逐步操作與常見錯誤，請看 `docs/RUNBOOK.md`。

## 工具一覽

| 工具 | 用途 |
|---|---|
| `graphconv in.txt[.gz] out.bin [--undirected]` | SNAP 邊列表轉二進位 CSC |
| `graphstat g.bin [--name N] [--csv f] [--thresholds 8,16,32,64,128]` | 入度統計、D_skew、U_thread、U_warp |
| `pr_serial g.bin [--precision fp32\|fp64] [--iters 20] [--repeat 5] [--tol T --max-iters N] [--dump f] [--csv f]` | serial PageRank |
| `pr_omp g.bin [--threads 1,2,4,8] [--schedule static\|dynamic\|guided] [--chunk N] [--csv f] [--dump f]` | OpenMP PageRank，輸出加速比、效率、imbalance |
| `pr_gpu g.bin --version thread\|warp\|hybrid [--thresholds ...] [--block 256] [--warmup 10] [--csv f] [--dump f]` | CUDA PageRank |
| `kernel_emul g.bin` | 在 CPU 上模擬 GPU 三種映射，沒有 GPU 也能檢查索引運算 |
| `rankcmp a.f64 b.f64 [--k 100]` | 兩個排名向量的 L1、最大誤差、前 K 名重疊 |
| `graphexport g.bin out.el` | 匯出清理後的圖，餵給 GAP |

---

## 演算法與設計決策

- **Pull 式、double buffering。** 每個頂點 `v` 讀入邊來源的 contribution `c_u = r_u / outdeg(u)`，只寫自己的 `r'[v]`，所以沒有 race、不需要 atomic。公式為 `r'_v = (1-d)/n + d (D/n + Σ c_u)`，`d = 0.85`，`D` 是 dangling 頂點的分數總和。
- **數值精度。** 分數與每個頂點的邊累加用 FP32（CPU 與 GPU 一致）；全域 reduction（dangling 總和、L1 差）一律 FP64。單一頂點的邊累加順序固定，所以逐頂點結果與 thread 數無關。dangling 加總與 L1 用 OpenMP reduction，最後幾個 bit 可能隨 thread 數改變，測試中 FP64 的 1 與 8 threads L1 差為 0。
- **頂點編號保持原始順序。** 載入器只壓縮不存在的 id，不重排；U_thread 以連續 32 個編號為一個 warp，編號順序本身就是實驗條件。
- **資料清理。** 移除自迴圈與重複邊，清理數量會印出。
- **Threshold 語意。** 入度 `d_v >= T` 交給 warp kernel，其餘交給 thread kernel。報告掃描 T ∈ {8, 16, 32, 64, 128}，T=64 在所有圖上與最佳值相差不超過 6.68%，所以當作預設值。
- **計時。** 固定 20 輪、先暖機再重複取中位數。GPU 用 CUDA events，效能實驗至少暖機 10 輪（筆電 GPU 冷啟動會降頻，暖機 10 輪 vs 100 輪的變異從 8.76% 降到 0.30%）。CPU 與 GPU 都量「整輪時間」與「只有 pull 迴圈」兩種。
- **與 GAP 比對。** GAP 用原地更新（Gauss-Seidel）且捨棄 dangling 質量，與我們的 Jacobi 版本不同，所以只在收斂時以 `--dangling ignore` 比較排名，不比較固定輪數的分數。細節見 `docs/GAP.md`。

## 驗證

`make test` 涵蓋：稀疏 id、重複邊、自迴圈、有向與無向、`.gz` 與純文字輸入；各種排程與 thread 數的 OpenMP 輸出對獨立的 Python 參考實作；GPU 索引運算在 CPU 上的模擬；有 GPU 時另跑 GPU 測試。真實圖上的正確性由 `scripts/verify_all.sh` 產生，結果在 `results/correctness.csv`。

---

## 這個壓縮檔裡的實驗數據

`results/` 內的 CSV 是在 **RTX 3060 Laptop（i7-11375H，4 核 8 緒，WSL2）**上跑的，四張圖：roadNet-CA、web-Google、soc-LiveJournal1、com-Orkut。報告中的 RTX 4090 與 RTX 2080 Ti 數據是各自在實驗室共用伺服器上用同一份原始碼跑的，不在這個壓縮檔裡。

- `omp_scalability.csv`：CPU 掃描；`omp_scalability_old.csv`、`omp_rerun.csv` 是較早的與重跑的紀錄，保留作為變異的證據。
- `gpu.csv`、`gpu_cold.csv`：暖機後與冷啟動的 GPU 時間。
- `ncu/`、`ncu_summary.csv`：Nsight Compute 原始輸出與摘要。
- `correctness.csv`：每個版本對同輪數 FP64 的誤差。

## 已知限制

- 8 核心的加速比在筆電上有一半是 SMT：`OMP_PLACES=cores` 下 1、2、4 threads 各占一個實體核心，8 threads 是每核心 2 個，解讀時要分開看。
- 兩台實驗室伺服器是共用的，計時會受其他使用者影響。報告中記錄了 CV、load average 與 sentinel 重跑；跨機器請比較比例，不要比較絕對時間。
- 2080 Ti 沒有 Nsight Compute 權限，所以 lane 活躍度只在 RTX 3060 Laptop（Orkut）上量過；4090 上沒有量記憶體頻寬，報告中把相關解釋標為推測。
- Orkut 上 Warp 與 Thread 的相對快慢在三張卡之間不一致，原因沒有查明。
- 沒有做 edge-balanced 的 CPU 靜態分割，也沒有重排頂點編號，這些列在報告的 Future work。
- 沒有在 macOS 上編譯測試。

## 與作業三的關係

CPU 的 OpenMP pull 式 PageRank 與作業三的做法同源。本專題新增的部分是：排程與負載不均的量測、三種 GPU 映射與 hybrid、跨三張 GPU 的比較、總成本分析與收斂對照。

## 分工

- **李宜蓁 (314581005)**：共用的 PageRank 程式（CPU 與 GPU 版本）、hybrid 實驗、benchmark 框架與 Nsight 分析（RTX 3060 Laptop）。
- **吳承恩 (314581033)**：CUDA 平行化與 RTX 4090 的正式 benchmark、正確性驗證、Xeon Gold 6430 的多核心 CPU 分析、簡報製作。
- **吳靜雯 (314581002)**：RTX 2080 Ti 實驗（跨 GPU 檢查與 10 核心 CPU 分析）、收斂研究、與 GAP 的外部驗證。

## 參考資料

[1] S. Beamer, K. Asanović, D. Patterson. *The GAP Benchmark Suite.* arXiv:1508.03619, 2015。
[2] J. Leskovec, A. Krevl. *SNAP Datasets: Stanford Large Network Dataset Collection.* http://snap.stanford.edu/data, 2014。
其餘參考文獻（PageRank、Ligra、Gunrock、virtual warps、Merrill 的 BFS）見報告。
