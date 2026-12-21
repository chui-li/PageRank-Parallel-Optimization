# RTX 4090 實驗紀錄

我們用單張 RTX 4090（CUDA 12.4，sm_89）比較三種分工方式。每組暖機 100 次，再量 10 次，每次 20 輪。下表是每輪 GPU 計算時間的中位數（ms），不含分組與傳輸。比值大於 1 代表 hybrid 較快。

| 圖 | thread | warp | hybrid（T=64） | thread 時間 ÷ hybrid 時間 |
|---|---:|---:|---:|---:|
| roadNet-CA | 0.138189 | 3.433216 | 0.136454 | 1.01× |
| web-Google | 0.211763 | 1.034650 | 0.129280 | 1.64× |
| soc-LiveJournal1 | 1.091379 | 5.657702 | 0.913614 | 1.19× |
| com-Orkut | 3.669658 | 5.541222 | 3.034117 | 1.21× |
| cit-Patents | 0.354765 | 4.390092 | 0.364134 | 0.97× |
| wiki-Talk | 0.195070 | 2.827162 | 0.208949 | 0.93× |

## 結果

- [gpu.csv](gpu.csv) 每列彙整 10 次量測。六張圖各測 thread、warp 和五種 hybrid 門檻（8、16、32、64、128），共 42 組、420 次計時。整輪看 `kernel_iter_ms`，只看入邊加總用 `pull_iter_ms`。
- [correctness.csv](correctness.csv) 比較 thread、warp、hybrid（T=64）與同樣跑 20 輪的 FP64 參考結果。18 組都通過，最大 L1 誤差為 3.511093e-07，前 100 名的成員完全相同。
- [graph_stats.csv](graph_stats.csv) 記錄圖的規模與入度分布。`T64_high_edge_frac` 表示目的頂點入度至少為 64 的邊占全部邊的比例。
- [pilot_results.csv](pilot_results.csv) 收錄預試。比較暖機次數時只取 `stage=warmup_test` 的六筆。
- [sentinel.csv](sentinel.csv) 記錄正式量測前後的 roadNet-CA thread 時間，變化約 −0.67%。

## 試跑 web-Google

依照[專案說明](../../README.md)完成編譯與資料準備後，在專案根目錄執行下列指令。結果會印在終端機，不會覆蓋這裡的 CSV。

```bash
for version in thread warp hybrid; do
  build/pr_gpu data/web-Google.bin --name web-Google --version "$version" --thresholds 8,16,32,64,128 --block 256 --iters 20 --warmup 100 --repeat 10
done
```
