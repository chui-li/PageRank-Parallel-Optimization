# 程式架構（對照提案圖 1）

提案的資料流是「同一張圖、同一組參數，交給不同平行化策略計算，再由同一套驗證與量測流程比較」。
程式碼照這個流程切成五層，每一層只透過檔案或小型介面溝通。

```
 data/*.txt.gz ──P1──► data/*.bin (CSC)  ──┬─P2──► results/graph_stats.csv
                                           │
                                           ├─C1 pr_serial ──┐
                                           ├─C2/C3 pr_omp ──┤
                                           └─G1–G3 pr_gpu ──┤   (P3 hybrid 分組在 pr_gpu 內呼叫)
                                                            ▼
                         rankcmp (P4) ◄── 各版本 --dump 的 float64 排名向量 ◄── FP64 serial 參考答案
                                                            │
        bench/run_all.py（測試框架）── 呼叫上面所有工具，統一參數，寫 results/*.csv + logs + manifest
                                                            ▼
                         bench/collect.py → summary.csv → bench/plot.py → 圖與選擇表
                         scripts/nsight_profile.sh（G4）→ bench/ncu_summary.py
```

## 檔案與提案元件、負責人

| 提案元件 | 檔案 | 負責 | 狀態 |
|---|---|---|---|
| P1 圖載入、CSR/CSC | `src/graph.{hpp,cpp}`, `src/graphconv.cpp` | A | 已測 |
| P2 圖特徵統計 | `src/stats.{hpp,cpp}`, `src/graphstat.cpp` | C | 已測 |
| P3 hybrid 分組 | `src/hybrid.{hpp,cpp}` | C | 已測（含分割性質） |
| P4 正確性驗證 | `src/rankcmp.cpp`, `tests/ref.py`, `scripts/verify_omp.sh` | A | 已測 |
| C1 serial | `src/pr_serial.cpp` | A | 已測 |
| C2/C3 OpenMP、scalability | `src/pr_omp.cpp`, `scripts/run_scalability.sh` | A | 已測（2 核心環境；4 核 8 緒 i7-11375H 上四張真實圖） |
| C4 與 GAP 比對 | `scripts/gap_compare.sh`, `src/graphexport.cpp`, `docs/GAP.md` | A | 已在小圖與 100 萬點圖測過；需網路 |
| G1/G2/G3 kernels | `src/gpu/pr_gpu.cu`, `src/gpu/mapping.hpp` | B（G1/G2）、C（G3） | 已在 RTX 3060 Laptop（sm_86，WSL2）編譯執行；四張真實圖 L1 < 4e-7、前 100 名重疊 1.0 |
| G4 CUDA Events / Nsight | `pr_gpu.cu` 內的 events、`scripts/nsight_profile.sh`, `bench/ncu_summary.py` | B | 已在 RTX 3060 Laptop 執行（ncu 需先開放 GPU 計數器權限，見下方限制） |
| 測試框架 | `bench/run_all.py` | C | CPU 路徑已測 |
| 分析與繪圖 | `bench/collect.py`, `bench/plot.py` | C | 已用合成 GPU 資料測繪圖流程 |

## 介面約定（改這些會影響所有人）

1. **圖格式**：`CscGraph{n, m, in_ptr[n+1] (uint64), in_idx[m] (uint32), out_deg[n] (uint32)}`。入邊清單在每個頂點內遞增排序；已移除自迴圈與重複邊；頂點編號只做「依原 id 遞增壓縮」，**不重排**（編號順序是實驗變數，因為 U_thread 看連續 32 個編號）。GPU 端把 `in_ptr` 轉成 uint32，所以 m 須小於 2³²。
2. **演算法與數值**：d = 0.85，初值 1/n，pull 式，dangling 質量平均分給所有頂點；FP32 做每頂點累加，全域 reduction（dangling、L1）用 double（CPU）或 double + warp shuffle + atomicAdd（GPU）。效能實驗固定 20 輪；收斂驗證另用 `--tol`。
3. **每個程式都有同樣的選項**：`--name --iters --repeat --warmup --csv --dump --precision`（GPU 只有 fp32）。`--dump` 輸出 raw float64，所有版本共用 `rankcmp`。
4. **GPU 映射只寫一份**：每個頂點「做什麼」放在 `src/gpu/mapping.hpp`（`sum_thread`、`sum_lane`、`finish`），CUDA kernel 與主機端模擬測試 `tests/kernel_emul.cpp` 呼叫同一份程式碼。改 kernel 的索引運算時改這裡。
5. **hybrid 語意**：入度 `< T` 走 thread kernel，`>= T` 走 warp kernel；兩份清單都依頂點 id 遞增，合起來恰好涵蓋每個頂點一次。

## CSV 欄位

- `cpu_serial.csv`：`graph,version,precision,n,m,iters,repeats,total_ms,iter_ms,pull_iter_ms,teps`
- `cpu_omp.csv`：`graph,version,schedule,chunk,threads,precision,n,m,iters,repeats,total_ms,iter_ms,pull_iter_ms,teps,serial_iter_ms,speedup,pull_speedup,efficiency,imbalance`（每次執行先有一列 `serial`）
- `gpu.csv`：`graph,version,threshold,block,precision,n,m,iters,repeats,kernel_ms,kernel_iter_ms,pull_iter_ms,prep_ms,h2d_ms,d2h_ms,e2e_with_prep_ms,e2e_no_prep_ms,teps`
- `graph_stats.csv`：`graphstat` 輸出（n, m, 平均/最大入度、P50/P95/P99、dskew、U_thread、U_warp、各 T 的高度數比例…）
- `correctness.csv`：`graph,version,l1,max_abs,top100_overlap`（對同輪數 FP64 serial）
- `summary.csv`：`collect.py` 合併後的總表（含對 serial 的 speedup 與圖統計），圖與選擇表都從這裡畫

## 一次完整實驗

```bash
make                                   # CPU 工具；有 nvcc 時一併編 build/pr_gpu（預設 ARCH=sm_89；RTX 30 系列用 make ARCH=sm_86）
make test                              # 全部測試（沒有 GPU 時，GPU 部分只做模擬與型別檢查）
bash scripts/prepare_datasets.sh       # 下載四到六張圖、轉 .bin、算統計
python3 bench/run_all.py --repeat 5    # 所有版本 × 所有圖，寫 results/*.csv、logs、manifest
python3 bench/collect.py && python3 bench/plot.py
bash scripts/nsight_profile.sh <低偏斜圖> <高偏斜圖> 32 && python3 bench/ncu_summary.py
```

## 驗證分層與限制（請在報告中如實寫）

| 層次 | 做了什麼 | 證明了什麼 | 沒證明什麼 |
|---|---|---|---|
| CPU 程式 | 對獨立 Python 實作比對；四張真實圖對同輪數 FP64 | 演算法與資料處理正確 | 8 個實體核心機器上的效能（目前只量過 4 核 8 緒） |
| `kernel_emul` | 主機端逐 thread/lane 模擬同一份映射與 hybrid 清單 | 每頂點恰好寫一次、結果與 serial 一致、清單切分正確 | CUDA 排程、shuffle、atomic 在真 GPU 上的行為 |
| `check_cu_syntax.sh` | 用假的 CUDA 標頭以 g++ 做型別檢查 | 沒有拼字、參數數量、型別錯誤 | **不是 nvcc 編譯**；仍可能有 CUDA 專屬錯誤 |
| 真 GPU 測試 | `tests/run_tests.sh` 在 `build/pr_gpu` 存在時自動跑；四張真實圖以 `rankcmp` 對同輪數 FP64 | RTX 3060 Laptop（sm_86）上三種 kernel 正確 | 4090（sm_89）上尚未執行 |

換到 4090 時：`make`（預設 sm_89）、`make test`，確認三種 kernel 的 L1 誤差都 < 1e-5。

量測時的注意事項（在 RTX 3060 Laptop + WSL2 上遇到的）：

- **GPU 冷啟動**：GPU 閒置時會降頻，`--warmup 1` 在小圖上不夠（roadNet-CA 第一次執行慢約 37%）。效能實驗用 `--warmup 10 --repeat 10`。
- **Nsight 權限**：WSL 上 `ncu` 會回 `ERR_NVGPUCTRPERM`，需在 Windows 的 NVIDIA 控制面板「開發人員 → 管理 GPU 效能計數器」允許所有使用者，然後重新開機。
- **ncu 會鎖定基本頻率**，kernel 時間比 CUDA Events 長；ncu 結果只用來比較版本間的相對差異，絕對時間以 `gpu.csv` 為準。

## 已知的設計取捨與可擴充點

- hybrid 的兩個 kernel 在同一個 stream 上依序執行；用兩個 stream 讓它們重疊是可能的優化，但提案沒有要求，放在延伸。
- `k_pull_warp` 用「每 warp 一個頂點」，沒有 block-per-vertex（提案列為延伸）。
- GPU 的 `kernel_ms` 包含每輪的 memset 與 `k_contrib`，`pull_iter_ms` 只含 pull kernels；兩者分開才能看出 pull 佔多少。
- OpenMP 的 dynamic 版只是 static 的對照；若要 edge-balanced 的靜態切分，可在 `pr_omp.cpp` 加一個依 `in_ptr` 等分邊數的分割。
- 取代 Thrust/CUB 的部分：dangling 與 L1 的 reduction 都是自己寫的 warp shuffle + atomicAdd；沒有使用任何帶平行化的函式庫。
