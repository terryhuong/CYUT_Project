# 手語辨識實驗產物索引

依驗證方式、資料整理版本、訓練輪數與 seed 分類。檔案內容與檔名保留，僅搬移路徑。

```text
experiments/
├─ loso_3fold/                  三折留一人驗證
│  ├─ original/                 素材整理前的歷史實驗
│  │  ├─ e30_s0/
│  │  └─ e60_s0/
│  └─ sorted/                   整理後的實驗
│     ├─ e30_s0/
│     └─ e30_s10/
└─ session_5fold/               依錄製批次分組的五折
   └─ e30_s10/
```

每次實驗內包含：

- `ce/`：對照組的模型、metrics JSON、逐筆 OOF 預測及文字報告。
- `supcon/`：實驗組的相同四類產物。
- `comparison/`：比較報告及逐詞 CSV；僅在已產生比較報告的實驗中存在。

| 實驗 | 比較報告 |
|---|---|
| 三折、整理前、30 輪、seed 0 | [產物](loso_3fold/original/e30_s0/)；尚無保存的比較報告 |
| 三折、整理前、60 輪、seed 0 | [比較報告](loso_3fold/original/e60_s0/comparison/comparison_loso_e60_s0.md) |
| 三折、整理後、30 輪、seed 0 | [比較報告](loso_3fold/sorted/e30_s0/comparison/comparison_loso_e30_sorted_s0.md) |
| 三折、整理後、30 輪、seed 10 | [比較報告](loso_3fold/sorted/e30_s10/comparison/comparison_loso_e30_sorted_s10.md) |
| 五折、30 輪、seed 10 | [比較報告](session_5fold/e30_s10/comparison/comparison_session_f5_e30_s10.md) |

`original`、`sorted` 沿用既有實驗檔名所標示的版本；精確比較仍應核對 metrics JSON 中的資料、程式指紋及實驗協定。

## 重新產生比較報告

在專案根目錄執行，以整理後三折、30 輪、seed 10 為例：

```powershell
python -X utf8 22.compare_experiments.py data/experiments/loso_3fold/sorted/e30_s10/ce/baseline_loso_e30_sorted_s10_metrics.json data/experiments/loso_3fold/sorted/e30_s10/supcon/supcon_loso_e30_sorted_s10_metrics.json --threshold 0.6 --out data/experiments/loso_3fold/sorted/e30_s10/comparison/comparison_loso_e30_sorted_s10.md
```

metrics JSON 與其 `predictions_file` 指向的 OOF 必須留在同一個方法資料夾。搬移後已驗證五組 CE／SupCon 的逐筆配對仍可讀取。

## 新實驗與模型使用

新訓練請將 `--out` 指向對應方法資料夾，使用新的輪數／seed／版本名稱，避免覆蓋歷史產物。所有比較期間應保持資料與程式一致。

分類後的實驗產物會納入 Git；直接輸出於 experiments 第一層的未分類新檔預設忽略。
`index.json` 保存本次 48 個原始檔案的搬移前後路徑、大小與 SHA-256，供核對使用。

網頁使用的獨立模型是 `data/supcon_loso_e30_sorted_s10.pkl`，本次分類不會切換網頁模型。
