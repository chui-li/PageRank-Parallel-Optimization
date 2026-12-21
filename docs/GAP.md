# 與 GAP 比對（提案 C4）

GAP 只當外部參考，不是我們的設計。比對用 `scripts/gap_compare.sh <圖名> [threads] [tol]`，它會自動下載並編譯 GAP（需要網路連到 GitHub），
把我們清理後的圖用 `build/graphexport` 匯出成邊列表，讓兩邊吃到**完全相同的圖**。

## 我讀了 GAP 的 `src/pr.cc`，與我們不同的地方

| | GAP `pr.cc` | 我們 |
|---|---|---|
| 更新方式 | 原地更新（Gauss-Seidel，新值立刻可見）；多執行緒下結果與執行順序有關 | Jacobi：整輪讀舊向量、寫新向量，結果確定 |
| dangling（無出邊）頂點 | **質量直接丟掉**，`base = (1-d)/n`，分數總和小於 1 | 平均分給所有頂點，總和為 1 |
| 每輪結構 | contribution 計算與 pull 融合在同一個迴圈，每輪都算誤差 | contribution 與 pull 分開兩個迴圈，誤差只在最後一輪算 |
| 排程 | `schedule(dynamic, 16384)` | static 與 dynamic 兩種，dynamic 預設 chunk 256 |
| 精度 | FP32 分數、double 誤差 | FP32（與 GAP 相同）、double 全域 reduction |
| 停止 | 誤差 < tol 或 `-i` 輪 | 固定 20 輪，另有 `--tol` 收斂模式 |

因此**固定 20 輪後的分數本來就不會一樣**，直接比會得到沒意義的誤差。腳本做兩件事：

1. **分數**：兩邊都跑到收斂（GAP `-t tol -i 2000`；我們 `pr_serial --dangling ignore --precision fp64 --tol 1e-12`）。
   收斂後固定點與更新順序無關，所以可比。`--dangling ignore` 只用在這個比較，主要實驗仍用 uniform。輸出 L1、最大誤差、前 100 名重疊率。
2. **時間**：GAP `-n 5 -i 20 -t 0`（固定 20 輪、5 次平均）對上我們 `pr_omp` 的 static 與 dynamic。這是「外部實作的參考時間」，
   因為每輪結構不同（融合迴圈、Gauss-Seidel），**不能當成誰比較快的排名**，提案 1 節也是這樣寫的。

## 我實際跑過的結果（2 核心雲端環境，僅證明腳本可用，不是你們的結果）

- 3,001 點、13,575 邊的測試圖：與 GAP 的分數 L1 = 2.0e-6（tol = 1e-6），前 100 名重疊率 1.0。
- 100 萬點、797 萬邊的偏斜合成圖：L1 = 2.7e-6，重疊率 1.0。
- 負向對照：同一張小圖若我們用預設的 uniform dangling，與 GAP 的 L1 變成 1.7e-2，約差 4 個數量級，確認 `--dangling ignore` 這個開關真的有影響。
- 2 threads 時每輪時間：GAP 15.4 ms；我們 static 23.9 ms、dynamic 15.4 ms（偏斜圖上 static 較慢，GAP 自己用的也是 dynamic）。

## 限制

- 需要 GAP 看到的頂點數等於我們的頂點數。若某頂點的唯一一條邊是自迴圈，清理後它在邊列表中消失，GAP 的 n 會比較小；腳本會偵測並停止分數比較。
- GAP 的 `.el` 讀取沒有處理註解行，匯出檔沒有註解，所以沒問題；不要直接餵原始 SNAP 檔。
- 沒有在 8 核心機器和四張真實圖上跑過。
- 上面的 L1 約等於 tol 的量級，但我沒有推導嚴格誤差界；報告只寫實測值。
