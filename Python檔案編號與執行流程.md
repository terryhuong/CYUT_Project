# Python 檔案編號與執行流程

更新日期：2026-12-01。

根目錄的入口檔以「階段編號.原名稱.py」命名；`src/`、`tests/` 的模組保留原檔名。編號用於排序與辨識用途，不代表每次都要從 01 執行到 32。

## 入口檔案對照

| 新檔名 | 原檔名 | 什麼時候使用 |
|---|---|---|
| `01.setup_env.py` | `setup_env.py` | Windows 收集包第一次使用時設定環境，通常由收集包的「開始.bat」呼叫 |
| `02.start.py` | `start.py` | 操作選單：收集、訓練、測試、翻譯與資料健檢 |
| `03.make_collect_kit.py` | `make_collect_kit.py` | 產生給組員使用的收集包 |
| `04.collect_data.py` | `collect_data.py` | 用攝影機錄製手語素材 |
| `05.merge_data.py` | `merge_data.py` | 將組員傳回的資料合併到主專案 |
| `10.check_dataset.py` | `check_dataset.py` | 檢查素材品質，找出可疑樣本 |
| `20.start_training.py` | `start_training.py` | 一鍵訓練入口，先檢查環境與資料，再呼叫 21 |
| `21.train_model.py` | `train_model.py` | 實際執行模型訓練、交叉驗證與實驗結果保存 |
| `22.compare_experiments.py` | `compare_experiments.py` | 比較 CE 與 SupCon 實驗報告 |
| `23.search_dropout.py` | 新增 | 固定其他條件自動搜尋Dropout，只跑CV，支援預覽、續跑及多種子彙總 |
| `24.resume_dropout.py` | 新增 | 核對Dropout完成狀態；在產物完整但子程序非零退出時，有限度自動續跑 |
| `25.compare_dropout_ensemble.py` | 新增 | 重用六組單模型的逐筆預測，比較五種 Dropout 集成並輸出總表 |
| `30.test_model.py` | `test_model.py` | 使用 OpenCV 視窗與攝影機測試手語辨識 |
| `31.web.py` | `web.py` | 啟動手語翻譯網頁 |
| `32.eval_semantic.py` | `eval_semantic.py` | 評測詞彙轉中文句子的語義修正效果 |

原檔名已改為上表的新檔名。先前聊天或外部筆記中的舊指令，請依此表替換。

## 資料準備流程

```text
需要發收集包時：03.make_collect_kit.py
    → 組員雙擊收集包「開始.bat」
    → 01.setup_env.py → 02.start.py → 04.collect_data.py
    → 收集包選單打包資料，傳回主專案
    → 05.merge_data.py → dynamic_dataset/

自己在主專案收集：02.start.py 選「收集」，或直接執行 04.collect_data.py
    → dynamic_dataset/

資料準備好後：10.check_dataset.py → 人工確認可疑素材 → 訓練
```

收集包也會使用相同編號的入口名稱，並保持純收集模式。這次沒有改動另一個既有的收集包專案；要發新版收集包時，請重新產生。

## 一般訓練流程

```text
開始訓練.bat / 開始訓練.command
    → 20.start_training.py
    → 21.train_model.py
    → src/trainer.py：載入、分組交叉驗證、訓練
        ├─ src/features.py：正規化、資料增強、速度特徵
        ├─ src/model.py：ConvLSTM / LSTM
        ├─ src/contrastive.py：選用的 SupCon 損失
        └─ src/experiment.py：保存驗證預測與實驗指標
    → data/model.pkl（預設）或 --out 指定位置
```

若已有設定好的 RUI 環境，可直接執行：

```powershell
python 21.train_model.py
```

## 優先測試項目 1：CE 與 SupCon 比較

維持同樣資料、程式、種子、5 折切分、訓練輪數、模型數與兩個增強視圖，依序執行：

```powershell
python -X utf8 21.train_model.py --epochs 30 --ensemble 1 --train-views 2 --cv-checkpoint last --contrastive-weight 0 --out data/experiments/loso_3fold/sorted/e30_s0/ce/baseline_loso_e30_sorted_s0.pkl
```

```powershell
python -X utf8 21.train_model.py --epochs 30 --ensemble 1 --train-views 2 --cv-checkpoint last --contrastive-weight 0.1 --out data/experiments/loso_3fold/sorted/e30_s0/supcon/supcon_loso_e30_sorted_s0.pkl
```

```powershell
python -X utf8 22.compare_experiments.py data/experiments/loso_3fold/sorted/e30_s0/ce/baseline_loso_e30_sorted_s0_metrics.json data/experiments/loso_3fold/sorted/e30_s0/supcon/supcon_loso_e30_sorted_s0_metrics.json --out data/experiments/loso_3fold/sorted/e30_s0/comparison/comparison_loso_e30_sorted_s0.md
```

完整說明見 [監督式對比學習實驗操作](監督式對比學習實驗操作.md)。程式改名會改變實驗的程式指紋；若已有舊版程式產生的結果，請兩組都使用本版程式重跑，避免將改名前後的實驗混用。

## 即時翻譯流程

```text
翻譯.command → 開始.command → 02.start.py --web → 31.web.py
或直接執行 31.web.py --open
    → src/video.py：開啟攝影機
    → src/camera.py：累積動作視窗、辨識與穩定確認
        → src/features.py：關鍵點處理
        → src/model.py + data/model.pkl：預測詞彙
    → src/translate.py：詞彙整理成中文
        → src/local_llm.py（本機）或 src/gemini_api.py（選用）
    → src/tts.py：轉成語音
```

上圖是簡化的資料流；網頁擷取、翻譯和朗讀實際以執行緒分工。

```powershell
python 31.web.py --open
```

`30.test_model.py` 主要測動作辨識；`32.eval_semantic.py` 測句子修正，兩者的分數代表不同能力。

## 共用模組與自動測試

- `src/vocab.py`：讀取詞彙、比法提示與示範影片。
- `src/font_utils.py`：中文字型與影像文字繪製。
- `src/version.py`：產品名稱與版本。
- `tests/`：自動檢查特徵、模型、對比損失、實驗比較、網頁、詞彙與語音。
- `tests/entrypoints.py`：供測試依路徑載入有數字前綴的入口；不是另一個操作入口。

有數字與句點的入口可以用 `python 31.web.py` 執行；Python 的一般 `import` 語法不適合這種檔名，因此共用模組保持原名，測試則依明確檔案路徑載入入口。

```powershell
python -X utf8 -m unittest discover -s tests -t . -v
```

一般開翻譯網頁時不會依序執行這些測試，也不需要重新訓練模型。


## Final 新增操作入口

| 編號 | 檔案 | 功能 |
|---|---|---|
| 11 | 11.diagnose_low_recall.py | 低召回詞與素材診斷 |
| 23 | 23.search_dropout.py | 自動搜尋 Dropout |
| 24 | 24.resume_dropout.py | 核對並恢復搜尋 |
| 25 | 25.compare_dropout_ensemble.py | 比較五種集成並匯出混合 OOF |
| 26 | 26.train_final.py | 五折、完整重訓、診斷與啟用 |
| 27 | 27.compare_confidence.py | 分析信心門檻 |
| 28 | 28.compare_augmentation.py | handdrop、noise、rotation 成對比較 |

完整指令見 [Final整合操作.md](Final整合操作.md)。
