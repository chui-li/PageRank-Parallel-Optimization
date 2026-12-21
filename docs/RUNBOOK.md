# 操作手冊：在 Windows 筆電（WSL2）上從零跑完所有實驗

這份是實際跑過的完整步驟，機器是 i7-11375H（4 核 8 緒）+ RTX 3060 Laptop，Windows 11 + WSL2 Ubuntu。
換機器時照順序做；每一步都附上「應該看到什麼」與遇過的錯誤。產出的數據與分析見線上報告。

除了第 0 步和第 7.1 步在 Windows 操作，其他指令都在 **WSL 的 Ubuntu 終端機**裡執行（不是 PowerShell）。

---

## 0. 準備 WSL（Windows 端，只做一次）

- 安裝 WSL2 Ubuntu，Windows 上裝好 NVIDIA 驅動。**不要在 WSL 裡另外裝 NVIDIA 驅動**。
- 忘記 WSL 密碼：在 PowerShell 執行 `wsl -u root` 以 root 進入，再 `passwd <你的帳號>` 重設。
  有多個發行版時先 `wsl -l -v`，再 `wsl -d Ubuntu -u root`。
- 量測時插電、Windows 電源模式設「最佳效能」，關掉背景程式（Overwolf 之類）。

## 1. 進專案目錄

```bash
cd /mnt/c/Users/.../pagerank_project/pagerank_project
```

Windows 路徑要寫成 `/mnt/c/...`，不能貼 `C:\Users\...`（bash 會吃掉反斜線）。
之後每開一個新終端機都要先做這一步。

## 2. 安裝工具

```bash
sudo apt update
sudo apt install -y build-essential python3 gzip
g++ --version
```

CUDA toolkit（選 WSL-Ubuntu 版）：

```bash
cd ~
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
nvcc --version
which ncu          # 應顯示 /usr/local/cuda/bin/ncu
```

Nsight 摘要要用 pandas：

```bash
sudo apt install -y python3-pandas python3-matplotlib
```

> 有裝 Anaconda 時，提示字元前面會有 `(base)`，`python3` 會用 conda 的版本而找不到 pandas。
> 二選一：`conda deactivate` 改用系統 Python，或 `conda install -y pandas matplotlib`。

記錄機器規格（寫進報告）：

```bash
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"
free -h
nvidia-smi
```

## 3. 編譯與測試

```bash
cd /mnt/c/Users/.../pagerank_project/pagerank_project
make ARCH=sm_86
make test ARCH=sm_86
```

- 最後應顯示 `ALL TESTS PASSED`，且有 GPU 測試段落（`build/pr_gpu` 存在時自動跑）。
- `ARCH` 依 GPU 而定：RTX 30 系列 `sm_86`、RTX 4090 `sm_89`（Makefile 預設，直接 `make`）。
  **每次** `make` 都要帶同樣的 `ARCH`。
- `g++: No such file or directory` → 第 2 步的 `build-essential` 沒裝。

## 4. 下載與轉換資料集

```bash
bash scripts/prepare_datasets.sh
```

下載 6 張 SNAP 圖、轉成 `data/*.bin`、寫 `results/graph_stats.csv`。com-Orkut 最大，需要一些時間與記憶體
（WSL 預設只拿到一半的 RAM，本機為 7.6 GB，夠用）。

以下實驗只用核心四張圖：

```bash
G="roadNet-CA web-Google soc-LiveJournal1 com-Orkut"
```

（新開終端機要重新設定 `G`。）

## 5. CPU：serial 基準

```bash
for g in $G; do
  for p in fp32 fp64; do
    build/pr_serial data/$g.bin --name $g --precision $p --csv results/serial.csv
  done
done
```

→ `results/serial.csv`（8 列）。

## 6. CPU：OpenMP

```bash
export OMP_PROC_BIND=close OMP_PLACES=cores

# 正確性：FP32 OpenMP 對同樣 20 輪的 FP64 serial（第一次會順便產生 results/ref/*_fp64_20.f64）
bash scripts/verify_omp.sh $G

# scalability：1/2/4/8 threads × static / dynamic(256)
bash scripts/run_scalability.sh $G
```

→ `results/omp_scalability.csv`、`results/logs/`。

- `OMP_PLACES=cores` 就好，不用改成 `threads`：4 核機器上 1/2/4 threads 各占一個實體核心，8 threads 是 SMT。
- serial 基準在重複執行之間會浮動約 ±10%。某一組數字看起來異常時，重跑同一張圖幾次再決定。
  本次 roadNet-CA 的做法：

```bash
for run in 1 2 3; do
  for cfg in "static 0" "dynamic 256"; do
    set -- $cfg
    build/pr_omp data/roadNet-CA.bin --name roadNet-CA --threads 1,2,4,8 \
      --schedule $1 --chunk $2 --precision fp32 --iters 20 --repeat 5 --warmup 1 \
      --csv results/omp_rerun.csv
  done
done
```

  再把選定的那一組（本次是 `omp_rerun.csv` 第 17–26 列）換進主表，舊表留備份：

```bash
cp results/omp_scalability.csv results/omp_scalability_old.csv
{ grep -v '^roadNet-CA,' results/omp_scalability_old.csv; sed -n '17,26p' results/omp_rerun.csv; } > results/omp_scalability.csv
grep -c '^roadNet-CA,' results/omp_scalability.csv    # 應顯示 10
```

  行號依你的 `omp_rerun.csv` 而定，先打開確認要哪幾列。

## 7. GPU：thread / warp / hybrid

```bash
for g in $G; do
  build/pr_gpu data/$g.bin --name $g --version thread --warmup 10 --repeat 10 --csv results/gpu.csv
  build/pr_gpu data/$g.bin --name $g --version warp   --warmup 10 --repeat 10 --csv results/gpu.csv
  build/pr_gpu data/$g.bin --name $g --version hybrid --thresholds 8,16,32,64,128 --warmup 10 --repeat 10 --csv results/gpu.csv
done
```

→ `results/gpu.csv`（28 列）。

- **一定要 `--warmup 10`。** 筆電 GPU 閒置時降頻，用預設 `--warmup 1` 時 roadNet-CA 第一次慢約 37%。
  本次第一輪就是這樣量的，舊資料改名為 `results/gpu_cold.csv` 留作對照。
- `--csv` 是附加寫入。要重跑整組時先把舊檔改名，不然會混在一起。

### 7.1 Nsight Compute（G4）

第一次在 WSL 跑 `ncu` 會出現 `ERR_NVGPUCTRPERM`，要先在 **Windows** 開放 GPU 計數器：

- 方法 A：NVIDIA 控制面板 →（上方選單）桌面 → 啟用開發人員設定 → 開發人員 → 管理 GPU 效能計數器 → 「允許所有使用者存取 GPU 效能計數器」。
- 方法 B：系統管理員 PowerShell 設登錄值
  `HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak` 下的 DWORD `RmProfilingAdminOnly = 0`。

設好後 **重新開機**（只 `wsl --shutdown` 不夠）。然後在 WSL：

```bash
cd /mnt/c/Users/.../pagerank_project/pagerank_project
bash scripts/nsight_profile.sh roadNet-CA com-Orkut 64
python3 bench/ncu_summary.py
```

→ `results/ncu/*.csv`、`results/ncu_summary.csv`。

- `ncu: command not found` → `source ~/.bashrc`（第 2 步的 PATH）。
- `No kernels were profiled` → 確認 `scripts/nsight_profile.sh` 裡是 `--iters 10`（舊版是 3，會被 `--launch-skip 4` 全部跳過）。
- ncu 會鎖定基本頻率，時間比 `gpu.csv` 長；只用來比較版本間的相對差異。

## 8. 正確性總表

```bash
bash scripts/verify_all.sh $G
```

→ `results/correctness.csv`（每張圖 8 列：serial_fp32、omp static/dynamic、gpu thread/warp、hybrid T=8/32/128）。
只做正確性，不會動任何計時 CSV。預期 L1 都在 1e-7 量級、`top100_overlap=1.0000`。

## 8.5 延伸實驗：頂點編號順序

每張圖用三種編號（原始、依入度遞減、隨機）各跑一次 OpenMP 8 threads static/dynamic 與 GPU 三種版本：

```bash
bash scripts/run_reorder.sh            # 預設六張圖；也可只列幾張
```

→ `results/graph_stats_reorder.csv`、`omp_reorder.csv`、`gpu_reorder.csv`、`correctness_reorder.csv`；
重排後的圖在 `data/reordered/`（不放在 `data/` 下，免得被其他腳本的 `data/*.bin` 抓到）。
CSV 裡圖名是 `<圖>:<順序>`，例如 `web-Google:indeg`。腳本前後各跑一次 roadNet-CA 哨兵，兩次都應約 0.86 ms/iter。

## 9. 產出檔案一覽

| 檔案 | 來自 |
|---|---|
| `results/graph_stats.csv` | 第 4 步 |
| `results/serial.csv` | 第 5 步 |
| `results/omp_scalability.csv`、`omp_rerun.csv`、`omp_scalability_old.csv`、`logs/` | 第 6 步 |
| `results/gpu.csv`、`gpu_cold.csv` | 第 7 步 |
| `results/ncu/`、`ncu_summary.csv` | 第 7.1 步 |
| `results/correctness.csv`、`ref/*_fp64_20.f64` | 第 6、8 步 |
| `results/*_reorder.csv`、`logs/reorder.log`、`data/reordered/` | 第 8.5 步 |

本次沒有用 `bench/run_all.py`：它的 GPU 部分固定 `--warmup 1`，在筆電上會量到冷啟動的數字。
`bench/collect.py` 與 `bench/plot.py` 依賴它的輸出，所以也還沒跑。

## 常見錯誤速查

| 錯誤訊息 | 原因 | 解法 |
|---|---|---|
| `cd: C:Users...: No such file` | 在 bash 貼了 Windows 路徑 | 用 `/mnt/c/...` |
| `lscpu`／`free` 找不到 | 在 PowerShell 而不是 WSL 執行 | 開 Ubuntu 終端機 |
| `g++: No such file or directory` | 沒裝編譯器 | `sudo apt install -y build-essential` |
| `nvcc`／`ncu: command not found` | PATH 沒設 | 第 2 步的 `~/.bashrc`，再 `source ~/.bashrc` |
| `ModuleNotFoundError: pandas` | conda 的 Python 在前面 | `conda deactivate` 或 `conda install pandas` |
| `ERR_NVGPUCTRPERM` | GPU 計數器只開放給管理員 | 第 7.1 步，設完重開機 |
| `No kernels were profiled` | `--iters` 太少 | `nsight_profile.sh` 用 `--iters 10` |
| GPU 第一筆特別慢 | 冷啟動降頻 | `--warmup 10` |
