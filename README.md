# PageRank 專題：完整程式架構

**先讀 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**：元件對照提案圖 1、A/B/C 分工、介面約定、CSV 欄位、一次完整實驗的指令，以及哪些部分已驗證、哪些沒有。下面是各工具的細節。要在 Windows 筆電（WSL2）上從零重跑所有實驗，照 [`docs/RUNBOOK.md`](docs/RUNBOOK.md) 的步驟做。

對應提案（v5）的前處理 P1、P2、P4 與 CPU 的 C1（serial PageRank）。所有程式碼皆為自行撰寫，未使用 Thrust、CUB 或任何平行函式庫；唯一的平行化（OpenMP）只用在載入器的「每個頂點入邊清單排序」，與 PageRank 本身無關。

## 編譯與測試

```bash
make            # 產生 build/ 下的 graphconv graphexport graphreorder graphstat pr_serial pr_omp rankcmp kernel_emul (需要 g++ 與 OpenMP)；有 nvcc 時另編 pr_gpu
make test       # 以獨立的純 Python 參考實作驗證，應顯示 ALL TESTS PASSED
```

> 注意：在 Linux（g++ 13）與 Windows 的 WSL2 Ubuntu 上編譯並測試過。Windows 請用 WSL（`sudo apt install build-essential python3 gzip`）；macOS 的 clang 預設沒有 OpenMP，請改用 `CXX=g++-13 make`，或把 Makefile 的 `-fopenmp` 拿掉（載入器會變成單執行緒，仍可正常運作）。
>
> GPU：Makefile 預設 `ARCH=sm_89`（RTX 4090）。其他 GPU 每次編譯都要指定架構，例如 RTX 30 系列用 `make ARCH=sm_86`、`make test ARCH=sm_86`。

## 工具

| 工具 | 用途 |
|---|---|
| `graphconv in.txt[.gz] out.bin [--undirected]` | SNAP 邊列表轉成二進位 CSC 快取 |
| `graphstat g.bin [--name N] [--csv f] [--thresholds 8,16,32,64,128]` | 入度統計、D_skew、U_thread、U_warp、各 threshold 的高度數比例 |
| `pr_serial g.bin [--name N] [--precision fp32\|fp64] [--iters 20] [--repeat 5] [--warmup 1] [--tol 1e-4 --max-iters 200] [--dump f] [--csv f]` | serial pull PageRank |
| `pr_omp g.bin [--name N] [--threads 1,2,4,8] [--schedule static\|dynamic\|guided] [--chunk N] [--precision fp32\|fp64] [--iters 20] [--repeat 5] [--warmup 1] [--csv f] [--dump f]` | OpenMP pull PageRank（提案 C2/C3）；同一個程式內附 serial 基準，輸出 speedup、效率、負載不均 |
| `pr_gpu g.bin --version thread\|warp\|hybrid [--name N] [--thresholds 8,16,32,64] [--block 256] [--iters 20] [--repeat 5] [--warmup 1] [--csv f] [--dump f]` | CUDA 版 G1–G3（需 nvcc 與 GPU；已在 RTX 3060 Laptop 上驗證）。效能實驗建議 `--warmup 10`，筆電 GPU 冷啟動會降頻 |
| `kernel_emul g.bin` | 在 CPU 上模擬 GPU 三種映射（與 kernel 共用 `src/gpu/mapping.hpp`） |
| `graphexport g.bin out.el` | 把清理後的圖匯出成邊列表（餵給 GAP 用，見 `docs/GAP.md`） |
| `graphreorder in.bin out.bin --by indeg\|random [--seed 1] [--perm new2old.u32]` | 重新編號頂點：依入度遞減，或隨機排列（對照組）；`--perm` 輸出新→舊編號，供 `rankcmp --perm` 對回原始編號。整套實驗見 `scripts/run_reorder.sh` |
| `rankcmp a.f64 b.f64 [--k 100] [--perm new2old.u32]` | 比較兩個排名向量：L1 誤差、最大誤差、前 K 名重疊率；`--perm` 先把 a（重排後的圖）換回原始編號 |

典型流程：

```bash
scripts/prepare_datasets.sh                 # 下載、轉換、統計（見下方說明）
build/pr_serial data/roadNet-CA.bin --name roadNet-CA --csv results/serial.csv
# 正確性：FP32 與同樣 20 輪的 FP64 比較
build/pr_serial data/wiki-Talk.bin --precision fp64 --iters 20 --repeat 1 --warmup 0 --dump r64.f64
build/pr_serial data/wiki-Talk.bin --precision fp32 --iters 20 --repeat 1 --warmup 0 --dump r32.f64
build/rankcmp r32.f64 r64.f64               # l1=...  top100_overlap=...
```

## 成員 A：OpenMP 版（`pr_omp`）

```bash
export OMP_PROC_BIND=close OMP_PLACES=cores            # 固定執行緒位置，數字才穩
build/pr_omp data/wiki-Talk.bin --name wiki-Talk --threads 1,2,4,8 --schedule static  --csv results/omp.csv
build/pr_omp data/wiki-Talk.bin --name wiki-Talk --threads 1,2,4,8 --schedule dynamic --chunk 256 --csv results/omp.csv
scripts/run_scalability.sh          # 對 data/*.bin 全部跑 static 與 dynamic，輸出 results/omp_scalability.csv
scripts/verify_omp.sh               # 真實圖上 FP32 OpenMP 對 FP64 serial（同樣 20 輪）的 L1 與前 100 名重疊
```

輸出欄位：`speedup` = serial 整輪時間 ÷ OpenMP 整輪時間；`pull spd` 只看 pull 迴圈；`effic.` = speedup ÷ threads；
`imbalance` = 各輪「最慢執行緒的 pull 時間」總和 ÷「平均執行緒 pull 時間」總和，1.0 表示完全平衡。
CSV 每次執行先寫一列 serial 基準，再寫每個 thread 數一列。

設計決策：

1. **平行化方式**：外層對目的頂點 `v` 平行（`omp for schedule(runtime)`），每個 `v` 只寫 `rn[v]`，不需要 atomic；單一頂點的入邊累加仍是循序，所以 FP64 結果與 thread 數無關（測試中 1 與 8 threads 的 L1 差為 0）。dangling 總和與 L1 用 OpenMP reduction（double），最後幾個 bit 可能隨 thread 數改變。
2. **排程**：pull 迴圈用 `schedule(runtime)`，由 `--schedule/--chunk` 設定。`static --chunk 0` 是每個 thread 一整塊連續區間；`dynamic`/`guided` 預設 chunk 為 1，建議實測 64–1024。contribution 迴圈每個頂點工作量一樣，固定用 static。
3. **serial 基準放在同一支程式**：同編譯參數、同 warm-up 與 repeat 規則，speedup 才不會被編譯或載入差異影響。它與 `pr_serial` 是同一套演算法。
4. **負載不均量測**：每個 thread 在 pull 迴圈內自己計時（寫入各自獨立的 cache line），不影響其他 thread。
5. **threads 超過邏輯核心數時**程式仍會執行（測試就是這樣），但時間沒有意義；`pr_omp` 會印出邏輯 CPU 數，若系統給的 thread 比要求少會顯示警告。

測試（`make test` 新增段落）：2 種圖（有向/無向）× FP64/FP32 × 5 種排程設定 × 1/2/4/8 threads 全部對 Python 參考實作，FP64 L1 < 1e-12、FP32 L1 < 1e-5；另測 1 vs 8 threads 的 FP64 一致、收斂模式、CSV 格式。

我在 2 核心的雲端環境量到的現象（只作為程式行為的 sanity check，**不是你們的結果**）：一張 100 萬點、800 萬邊、入度偏斜的合成圖上，static 2 threads 的 imbalance 約 1.4–1.46，dynamic 256 約 1.0，加速比從 1.35–1.6 提高到 1.9–2.0。該環境的計時波動約 ±15%，1 thread 的 speedup 有時高於、有時低於 1。

尚未做或要自己確認：

- **8 個實體核心的機器上沒量過**。目前量過的是 4 核 8 緒的 i7-11375H（WSL2）：`OMP_PLACES=cores` 下 1/2/4 threads 各占一個實體核心，8 threads 是每核心 2 個（SMT），報告中請分開標示。請用 `lscpu` 確認你的機器並寫進報告。
- 沒有做 NUMA first-touch 最佳化（單路桌機 CPU 通常不需要）；沒有做 edge-balanced 的靜態分割（若 static 在高偏斜圖上 imbalance 很高，這是下一個可加的對照，但提案把它列為小型對照，不是主線）。

## 設計決策（請讀，影響後面實驗的解讀）

1. **頂點編號保持原始順序。** 載入器只做「依原始 id 由小到大的壓縮」（去掉 SNAP 檔案中不存在的 id），不重排。因為 U_thread 以「連續 32 個編號」為一個 warp，編號順序就是實驗變數（提案的「威脅有效性」）。`graphstat` 另外輸出 `u_thread_sorted`：若頂點依入度排序後的 U_thread，可直接看出編號順序造成的差距。
2. **資料清理。** 移除自迴圈與重複邊；`--undirected` 把每條邊視為兩條有向邊（roadNet-CA 與 com-Orkut 需要）。清理數量會印出，請把它們寫進報告的資料集表。
3. **Threshold 語意。** 「高度數」定義為入度 `d_v >= T`（交給 warp），其餘交給 thread。
4. **百分位數**採 nearest-rank：排序後第 ceil(p/100·n) 個。`D_skew = P99 / max(P50, 1)`。
5. **U_thread** 的最後一個不滿 32 的 warp 仍以 32 條 lane 計；全為 0 入度的 warp 分母為 0，略過。**U_warp** 分母為 Σ 32·⌈d_v/32⌉。
6. **serial PageRank 的數值選擇。** 每個頂點的邊累加用工作型別（FP32 版就是 float，與之後 GPU 版一致）；全域 reduction（dangling 總和、L1 差）用 double 累加。這是 serial 版的選擇，GPU 版的 reduction 會是 FP32 的 warp shuffle + atomicAdd，兩者的差異會落在 L1 誤差裡，請在報告中說明。
7. **驗證要用同樣輪數的 FP64。** FP32 跑 20 輪與「完全收斂的 FP64」之間的差距主要來自**迭代數不足**（0.85^20 ≈ 0.04），不是精度。要隔離精度誤差，請拿 `--iters 20` 的 FP64 當參考；要驗證演算法正確，則另外用 `--tol 1e-10` 的收斂模式。
8. **計時。** 固定迭代模式下不計算 L1（不計時）；整輪時間與「僅 pull 迴圈」分開回報；先 warm-up 再重複，取中位數。TEPS 以 m × 迭代數 ÷ 時間。

## 已驗證的內容（`make test`）

- 稀疏 id、重複邊、自迴圈、註解行、只出不進與只進不出的頂點
- 有向與無向兩種模式
- `.gz` 輸入與純文字輸入產生完全相同的二進位檔
- PageRank：FP64 與獨立 Python 實作的 L1 誤差約 1e-16；FP32 約 1e-7
- 統計：24 個欄位（含 U_thread、U_warp、百分位數、各 threshold 比例）與參考實作完全一致
- 規模：100 萬頂點、800 萬邊的隨機圖，轉換約 0.7 秒；serial FP32 每輪約 29 ms

## 尚未驗證 / 你們要自己做的

- **與 GAP 比對**：見 `docs/GAP.md` 與 `scripts/gap_compare.sh`（GAP 的更新方式與 dangling 處理和我們不同，腳本已處理）。
- **RTX 4090（sm_89）上沒有執行過**；目前只在 RTX 3060 Laptop（sm_86）上驗證。
- macOS 的編譯沒有測試。

已在 WSL2（4 核 8 緒、WSL 記憶體 7.6 GB、RTX 3060 Laptop 6 GB）上完成：`prepare_datasets.sh` 6 張圖全部下載轉換成功（含 com-Orkut）；roadNet-CA、web-Google、soc-LiveJournal1、com-Orkut 四張圖上，serial、OpenMP 與三種 GPU 版本對同輪數 FP64 的 L1 < 4e-7，前 100 名重疊皆為 1.0；`nsight_profile.sh` 可正常收集計數器。
