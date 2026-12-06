# Dropout 自動搜尋操作

本次實作研究計畫第2項。只搜尋一個共用 Dropout，作用在 LSTM 層間、時間池化後及分類層內；原本的預設值仍為0.3。沒有變更既有資料增強、損失定義或網頁固定使用的模型。

## 第一輪的固定條件

- 候選：0、0.1、0.2、0.3、0.5，包含共同基準0.3。
- 依計畫先用錄製批次五折、30輪、seed 10、單一模型。
- 沿用 SupCon：CE + 0.1 × SupCon、溫度0.1、每筆兩個增強視圖、batch size 32。
- 每個候選從頭訓練，各折固定使用最後一輪，不依該折挑輪數，不提前停止。
- 僅執行交叉驗證，不為每個候選再做全資料重訓，也不產生部署用pkl。
- 主排序為各折等權平均準確率，再以 Macro F1、保留0.3、較小Dropout處理同分。單一最高分不代表已證明最佳。

每個候選都會重新訓練：預設5個候選 × 5折 × 30輪，共750輪，不是只訓練一次。程式依序執行，避免候選搶同一張GPU。

## 先查看指令，不訓練

在 RUI 環境、專案根目錄執行：

```powershell
python -X utf8 23.search_dropout.py --dry-run
```

只列出候選指令，不載入素材、不建立實驗輸出。實際執行前建議確認沒有其他長時間訓練占用GPU。

## 執行粗搜

```powershell
python -X utf8 23.search_dropout.py --values 0 0.1 0.2 0.3 0.5 --seeds 10 --epochs 30 --cv-mode session --folds 5 --contrastive-weight 0.1 --contrastive-temperature 0.1 --train-views 2 --batch-size 32 --out-dir data/experiments/dropout_search/coarse_session_e30_s10
```

如果這一輪想固定使用CE，需將所有候選共用的 `--contrastive-weight` 改成0，並使用另一個新的輸出資料夾；不要把兩種損失的結果當成只改Dropout的比較。

## 中斷後續跑

重新執行完全相同的指令，加上 `--resume`：

```powershell
python -X utf8 23.search_dropout.py --resume
```

上例只適用於完全使用預設粗搜條件與預設路徑。自訂條件時，原本的全部參數必須一起帶回。
完整結果必須同時有metrics、OOF、文字報告；未完整產生的一個候選會從頭重跑，不是接續未完成的epoch。
續跑會重新核對素材指紋、程式指紋、全部搜尋條件及Python／套件／裝置。任一不同就拒絕混用舊結果。
未指定 `--resume` 時，非空資料夾會被拒絕，避免覆蓋先前搜尋。

### 已完成並存檔，子程序卻以非零代碼退出

若畫面已印出「僅交叉驗證完成」，隨後出現子程序非零退出碼，先核對：

```powershell
python -X utf8 24.resume_dropout.py --status
```

再使用恢復入口：

```powershell
python -X utf8 24.resume_dropout.py
```

恢復入口會依 `search_config.json` 還原本次全部條件，呼叫原本搜尋的 `--resume`。
只有子程序退出後「新增完整、且通過原一致性檢查的候選結果」時，才自動重啟主流程以略過該候選。
沒有新增有效結果就停止，不無限重試。不能確認的錯誤不會被當作成功，也不會跳過尚未完成的候選。
自訂資料夾請加 `--out-dir 原搜尋資料夾`。
此獨立入口不更動既有訓練／搜尋程式，因此保留已訓練結果的程式指紋。
仍需所有候選完成後才產生 `summary.md`，不會以部分結果假裝完成搜尋。

## 查看結果

輸出結構：

```text
dropout_search/coarse_session_e30_s10/
├─ search_config.json
├─ p_0/seed_10/cv_metrics.json、cv_oof.npz、cv_report.txt
├─ p_0p1/seed_10/...
├─ p_0p2/seed_10/...
├─ p_0p3/seed_10/...             本輪重新訓練的0.3基準
├─ p_0p5/seed_10/...
├─ comparisons/                各候選對0.3的完整比較與逐詞CSV
├─ runs.csv                    各候選、各seed的整體指標與耗時
├─ folds.csv                   各折分數及相對0.3的差異
├─ per_class.csv               各詞召回率、F1及與0.3的差異
├─ ranking.csv                 跨seed平均、標準差與排名
├─ summary.json
└─ summary.md                  先看這份
```

新搜尋目錄依目前Git規則預設忽略，尚未自動推送GitHub。每次更動程式後，請用新資料夾從頭重跑全部候選，包含0.3；不能沿用先前CE／SupCon比較的0.3模型。

## 細搜與三種子確認

假設粗搜值得在0.3附近細查，可執行：

```powershell
python -X utf8 23.search_dropout.py --values 0.25 0.3 0.35 --seeds 10 --out-dir data/experiments/dropout_search/fine_session_e30_s10
```

假設入選值是0.2，再與基準以三個相同種子確認：

```powershell
python -X utf8 23.search_dropout.py --values 0.2 0.3 --seeds 0 10 20 --out-dir data/experiments/dropout_search/confirm_session_e30_3seeds
```

這些只是操作範例，並不是已知道0.2或0.3最好。報告會顯示所有種子，不只取最高分的一次；跨種子標準差為ddof=0，單一種子的0不能代表已證明穩定。

## 單次訓練與受控比較

一般訓練現在可明確指定 `--dropout`，會寫入模型檔與protocol。舊模型沒記錄此欄位時，推論端維持使用0.3以保持相容。

```powershell
python -X utf8 21.train_model.py --dropout 0.2 --cv-only --cv-mode session --folds 5 --epochs 30 --ensemble 1 --seed 10 --train-views 2 --contrastive-weight 0.1 --cv-checkpoint last --out data/experiments/dropout_search/manual_p02/cv.pkl
```

`--cv-only` 的 `--out` 是產物前綴；上例產生 `cv_metrics.json`、`cv_oof.npz`、`cv_report.txt`，不產生 `cv.pkl`。
選定參數並通過保留資料確認後，另用相同Dropout拿掉 `--cv-only`，才會全資料重訓並輸出模型。若正式部署要集成，候選與0.3也須在相同集成條件下比較。

比較工具只有明確指定 `--allow-difference dropout` 才允許Dropout不同；資料、程式、種子、輪數、其他訓練設定、損失函數與逐筆預測對齊仍必須一致。搜尋器會自動產生這些受控比較。

## 評估界線

五折搜尋回答的是開發資料上的跨錄製批次調參表現。部分舊素材日期為人工補入，批次分組仍受原始資訊限制。
也可用 `--cv-mode signer` 改為三折，必須另取輸出路徑；但用三位組員分數選Dropout後，同一批分數就成了調參分數，不能再宣稱是未參與選參數的測試成績。
若要作未見使用者結論，需在每個外層保留者以外的兩人資料內做批次交叉驗證選參數，再評估外層保留者；此工具沒有自動執行巢狀驗證。
優先檢查重要詞的退步與混淆，再使用搜尋期間未用過的新錄製資料確認；不要只因排名第一就自動替換成品。

## 本次驗證

使用小型合成資料驗證候選訓練、僅CV不做最終重訓、兩個種子彙總、續跑不重訓、拒絕不一致條件、模型Dropout參數與舊權重相容性。
沒有啟動完整素材的搜尋訓練；目前尚無新的Dropout準確率結論。
