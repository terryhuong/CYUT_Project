# Final 整合操作

所有指令請在 `RUI057\final` 執行，先啟用原本的 Conda 環境。

## 這次採用的設定

`final_config.json` 是正式整合設定，所有正式訓練參數都會寫入模型與 OOF 報告。

| 項目 | 整合設定與理由 |
|---|---|
| 驗證 | 錄製批次五折、固定末輪、30 輪。用於開發比較，不代表陌生人辨識率 |
| 多模型集成 | Dropout 0.2／0.2／0.3，依序配 seed 0／10／20；三個 softmax 機率平均 |
| 分類損失 | CE + 0.1 × SupCon；每筆兩個增強視圖 |
| handdrop | 保留原本 20% 嘗試遮蔽一手的方式。兩個 CE 實驗關閉後分別退步約 1.23、0.89 百分點 |
| noise | 保留 0.008。改 0.004 的兩個種子分別 +0.18、−0.24 百分點，尚未穩定改善 |
| rotation | 保留整段 ±0.20 rad。縮至 ±0.10 的已完成比較退步約 0.62 百分點；手形局部旋轉仍沿用原設定 |
| confidence | 由本次三模型平均的 OOF 校準門檻，沿用目標接受後正確率 85% 的規則；同時輸出各門檻覆蓋率與錯誤率 |
| low-recall | 產生低召回詞、混淆詞、A／B／C 筆數、手部缺幀與重複素材診斷及實測表；人工複查後才決定是否修素材 |

handdrop 保留實驗當時的抽樣方式：可能抽到原本就不存在的手，因此不會每次都產生有效遮蔽。這不是新增「優先遮蔽活動手」的未驗證變體。noise、rotation、handdrop 只用於訓練增強，驗證與攝影機推論不隨機破壞輸入。

過去混合集成 OOF 正確率 82.86%，全 0.3 集成為 82.64%，差 0.22 百分點。各實驗有不同素材量、損失與程式版本，不能把增益相加。整合後需要重新跑同一流程，才有這個版本自己的分數。

## 1. 檢查，不訓練

```powershell
conda activate D:\conda_envs\RUI
python -X utf8 26.train_final.py --check-only
```

會讀取素材、檢查五折切分與裝置。`[裝置] cuda` 代表訓練會使用 GPU。正式訓練依序跑三個成員，避免同時占用 GPU 記憶體。

選單 `02.start.py` 的訓練功能，以及 `20.start_training.py`／雙擊「開始訓練」也已改用這套 final 流程。舊的一般訓練入口保留為 `20.start_training.py --legacy ...`，用於獨立實驗，不會自動啟用其輸出。

只看將執行的完整指令：

```powershell
python -X utf8 26.train_final.py --dry-run
```

## 2. 訓練整合模型，完成後自動啟用

```powershell
python -X utf8 26.train_final.py --train
```

三個成員各跑五折驗證，再各用全部素材重訓一次，共 **18 次模型訓練，每次 30 輪**。不使用驗證折挑選最佳輪數，也不開 early stopping。

預設產物在 `data/final_runs/recommended/`：

- `final.pkl`：三個完整模型的權重、成員 Dropout／seed、詞彙順序、增強設定與校準門檻。
- `final_metrics.json`、`final_oof.npz`、`final_report.txt`：整合後的五折結果。
- `confidence.md`、`confidence.json`：各門檻的接受比例、接受後正確率、被擋下的正確預測。
- `low_recall/`：低分詞報告、可追查素材、混淆詞與實測記錄範本。
- `recipe.json`、`activation.json`：本次設定與啟用記錄。

模型、OOF、目前素材、程式版本、成員設定與信心門檻核對通過後，才寫入 `data/active_model.json`。若資料夾已有產物，請用新路徑，避免覆蓋：

```powershell
python -X utf8 26.train_final.py --train --run-dir data/final_runs/recommended_v2
```

若遇到 Windows 子行程退出錯誤，程式只在完整模型與報告核對通過時繼續；缺檔時會停止。若模型已完整寫出、但後續診斷中斷，可重新核對並完成啟用，不重新訓練：

```powershell
python -X utf8 26.train_final.py --activate
```

此指令要求目前素材、程式與設定都符合該次訓練。它不會拿歷史 CV-only 結果冒充完整模型。

## 3. 開網頁實測

```powershell
python -X utf8 31.web.py --open
```

先關閉原本的網頁伺服器，再重新啟動。首頁與終端會顯示實際啟用的模型；尚未完成上述訓練時會明確標示「舊模型；尚未啟用整合版」。

切換模型後會依權重 SHA-256 更新設定識別，避免舊網頁儲存的信心值覆蓋新模型的校準值；其他使用者偏好仍按原本機制保留。

## 繼續做各項實驗

### 自動搜尋 Dropout

```powershell
python -X utf8 23.search_dropout.py --cv-mode session --folds 5 --epochs 30 --values 0.2 0.3 --seeds 0 10 20 --out-dir data/experiments/dropout_search/final_session_f5_e30
```

完成後有 `summary.md`。搜尋已支援 `--noise-std`、`--rotation-max-rad`、`--no-hand-dropout`，會記錄在協定中。每次只改一項參數，保持其他條件相同。

本版已直接處理「子行程退出非零、但完整產物核對通過」的情況。需要續跑時：

```powershell
python -X utf8 24.resume_dropout.py --out-dir data/experiments/dropout_search/final_session_f5_e30
```

舊程式跑出的搜尋結果保留為歷史紀錄，不能混入新版續跑；請使用新的輸出資料夾。

### 比較五種集成

先查看已匯入的六個歷史單模型結果，這一步不訓練：

```powershell
python -X utf8 25.compare_dropout_ensemble.py
```

預設讀 `data/experiments/imported/dropout/ensemble_session_f5_e30_3seeds/`，重新輸出 `ensemble_summary.json`，以及可交給 confidence／low-recall 的 `mixed_metrics.json`、`mixed_oof.npz`。沒有輸出可部署的 `.pkl`。

比較新版搜尋結果：

```powershell
python -X utf8 25.compare_dropout_ensemble.py --out-dir data/experiments/dropout_search/final_session_f5_e30
```

### confidence、low-recall

正式訓練已會自動產生兩類報告，也可以另外指定 OOF 重新分析：

```powershell
python -X utf8 27.compare_confidence.py data/final_runs/recommended/final_metrics.json --thresholds 0.5 0.6 0.7 0.8 0.9
python -X utf8 11.diagnose_low_recall.py --metrics data/final_runs/recommended/final_metrics.json --require-match
```

`--metrics` 表示只分析這一個模型，不會把它標成 CE 對 SupCon。指紋不符時，不會硬把歷史錯誤對到目前素材。

### handdrop、noise、rotation 成對比較

```powershell
python -X utf8 28.compare_augmentation.py handdrop --seed 10
python -X utf8 28.compare_augmentation.py noise --seed 10
python -X utf8 28.compare_augmentation.py rotation --seed 10
```

每個指令跑兩組單模型、相同五折與種子。固定 Dropout 0.2、兩個視圖與 SupCon 0.1；只改指定增強參數。可用 `--seed 0` 再確認；用 `--dry-run` 僅列指令，或 `--check-only` 僅檢查素材。結果屬於本版新的對照，不與舊版不同條件的成績混算。

## 檔案與歷史證據

新增入口：`11` 低分詞、`23` Dropout 搜尋、`24` 搜尋恢復、`25` 集成比較、`26` final 訓練與啟用、`27` confidence、`28` 增強比較。

匯入的實驗報告與 OOF 放在 `data/experiments/imported/`，`index.json` 記錄原始路徑、大小與 SHA-256。原實驗專案保留。low-recall 是診斷，沒有自動修正原始素材；rotation 第二個種子若未產生比較報告，仍視為尚未完成。

套用前的 final 檔案備份在 `.integration-backups/`。這是本機檔案備份，不是 Git commit；完整備份與原始蒐集包不納入 GitHub。


## 已完成的 after_1205 模型

本版附帶 `data/final_runs/after_1205/` 的完整模型與報告。`data/active_model.json` 已指向它，下載後可直接啟動 `31.web.py --open`，不需要先重新訓練。資料共 16,886 筆、112 個詞；開發用五折準確率 84.44%、Macro F1 83.03%。這不是獨立現場測試成績。

本機備份、原始蒐集包、個人網頁設定及資料整理的完整檔名對照表未上傳。


## 完整環境安裝入口

先準備 Python 3.11，再在專案資料夾執行：

```powershell
python -X utf8 01.setup_env.py
```

主專案會建立／重用專用 venv，安裝 `requirements.txt` 與其引用的核心套件，包含收集、訓練、FastAPI 網頁、gTTS 朗讀、本機語義修正、繁簡轉換及 Gemini SDK。設定成功後進入選單，從選單啟動網頁可確保使用同一個環境。

若已啟用 Conda 環境，直接裝到該環境：

```powershell
python -X utf8 01.setup_env.py --current-env
```

其他選項：

```powershell
python -X utf8 01.setup_env.py --current-env --no-menu
python -X utf8 01.setup_env.py --check-only
```

`--no-menu` 設定完成後離開；`--check-only` 只檢查目前 Python 環境，不建立環境、不安裝套件。每次檢查都會實際匯入套件、建立 MediaPipe 偵測器並執行 `pip check`。若 CUDA 可用，會執行一次小型 GPU 計算確認可運作。

若要指定 GPU 版 PyTorch，可從 [PyTorch 官方安裝頁](https://pytorch.org/get-started/locally/) 取得適合該電腦的 CUDA wheel 索引，透過 `--torch-index-url` 傳入。僅在明確指定此參數時，才會從該官方索引重新安裝 torch。驅動仍由作業系統／NVIDIA 安裝；此程式不變更驅動。指定 CUDA 索引卻無法實際使用 GPU 時，會回報失敗，不會標成安裝完成。

套件清單或其引用檔案有變更，以及舊環境缺套件時，會自動重新補裝並檢查。純收集包仍只安裝收集用的 `requirements-core.txt`，不會多裝訓練與網頁套件。

本機語言模型的權重不是 pip 套件，會在首次使用語義修正時另外下載。安裝自我檢查不會下載語言模型或開啟攝影機。
