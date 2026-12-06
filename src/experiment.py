"""可核對的交叉驗證產物：資料/程式指紋、逐筆 OOF 預測與比較指標。

OOF = 該筆資料由未用它訓練的那一折模型預測。這是開發用交叉驗證，非獨立測試集。
"""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def dataset_fingerprint(X, y, groups, classes):
    digest = hashlib.sha256()
    for a in (X, y):
        a = np.ascontiguousarray(a)
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast("B"))
    digest.update(json.dumps([list(groups), list(classes)], ensure_ascii=False).encode())
    return digest.hexdigest()


def code_fingerprints():
    root = Path(__file__).resolve().parent.parent
    names = ("21.train_model.py", "src/model.py", "src/trainer.py", "src/features.py",
             "src/contrastive.py", "src/experiment.py", "src/dataset.py",
             "23.search_dropout.py", "src/dropout_search.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def metrics(proba, true, fold, keep, classes):
    pred = proba.argmax(1)
    labels = np.arange(len(classes))
    return {
        "all_accuracy": float(np.mean(pred == true)),
        "evaluable_accuracy": float(np.mean(pred[keep] == true[keep])) if keep.any() else None,
        "macro_f1": float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
        "fold_accuracy": {str(int(k)): float(np.mean(pred[fold == k] == true[fold == k]))
                          for k in np.unique(fold)},
        "per_class": classification_report(true, pred, labels=labels, target_names=classes,
                                            output_dict=True, zero_division=0),
    }


def save_cv_results(out, protocol, method, classes, groups, y, proba, true, fold, indices,
                    evaluable, environment):
    indices = np.asarray(indices)
    if not np.array_equal(np.sort(indices), np.arange(len(y))):
        raise ValueError("OOF 預測必須完整且不重複地涵蓋所有樣本")
    order = np.argsort(indices)
    proba, true, fold = proba[order], true[order], fold[order]
    if not np.array_equal(true, y):
        raise ValueError("OOF 標籤與原始樣本順序不一致")
    keep = evaluable[true]
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = path.with_name(path.stem + "_oof.npz")
    summary_path = path.with_name(path.stem + "_metrics.json")
    np.savez_compressed(predictions_path, proba=proba, true=true, fold=fold,
                        evaluable=keep, classes=np.asarray(classes), groups=np.asarray(groups))
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "method": method,
        "environment": {"python": platform.python_version(), **environment},
        "predictions_file": predictions_path.name,
        "metrics": metrics(proba, true, fold, keep, classes),
        "evaluation_note": "開發用 OOF 交叉驗證；調參後仍需保留的新場次或新使用者測試。",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary_path, predictions_path


def load_results(path):
    path = Path(path)
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != 1:
        raise ValueError("不支援的實驗報告格式")
    with np.load(path.parent / summary["predictions_file"], allow_pickle=False) as a:
        arrays = {key: a[key].copy() for key in a.files}
    return summary, arrays


def validate_comparison(baseline, candidate, allow_difference=None):
    b, ba = baseline
    c, ca = candidate
    limits = {"dropout": (0, 1), "noise_std": (0, None), "rotation_max_rad": (0, np.pi)}
    if allow_difference not in (None, "dropout", "noise_std", "hand_dropout", "rotation_max_rad"):
        raise ValueError("不支援的受控差異")
    bp, cp = dict(b["protocol"]), dict(c["protocol"])
    if allow_difference is not None:
        for protocol in (bp, cp):
            value = protocol.pop(allow_difference, None)
            if allow_difference == "hand_dropout":
                valid = isinstance(value, bool)
            else:
                low, high = limits[allow_difference]
                valid = (isinstance(value, (float, int)) and np.isfinite(value) and value >= low
                         and (high is None or value < high or (allow_difference != "dropout" and value == high)))
            if not valid:
                raise ValueError(f"比較需要有效的 {allow_difference} 紀錄")
        if b["method"] != c["method"]:
            raise ValueError("受控比較的損失設定必須相同")
    if bp != cp:
        keys = sorted(k for k in set(b["protocol"]) | set(c["protocol"])
                      if b["protocol"].get(k) != c["protocol"].get(k))
        raise ValueError("比較條件不一致：" + "、".join(keys))
    for key in ("classes", "true", "fold", "groups", "evaluable"):
        if not np.array_equal(ba[key], ca[key]):
            raise ValueError("逐筆預測無法配對：" + key)
    n, n_classes = len(ba["true"]), len(ba["classes"])
    for data in (ba, ca):
        pr = data["proba"]
        if (pr.shape != (n, n_classes) or not np.isfinite(pr).all()
                or np.any(pr < 0) or not np.allclose(pr.sum(1), 1, atol=1e-4)):
            raise ValueError("預測機率的形狀、範圍或總和不正確")


def comparison_report(baseline, candidate, threshold=0.6, allow_difference=None):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("信心門檻必須在 0 到 1 之間")
    validate_comparison(baseline, candidate, allow_difference)
    b, ba = baseline
    c, ca = candidate
    classes = ba["classes"].tolist()
    true, keep, fold = ba["true"], ba["evaluable"], ba["fold"]
    bp, cp = ba["proba"].argmax(1), ca["proba"].argmax(1)
    bm = metrics(ba["proba"], true, fold, keep, classes)
    cm = metrics(ca["proba"], true, fold, keep, classes)
    description = ("兩組僅允許指定參數不同；資料、程式、切分、種子及損失設定均相同。"
                   if allow_difference == "dropout" else "兩組使用相同資料、切分、種子、素材視圖數與訓練設定。")
    lines = ["# 手語辨識實驗比較", "", description,
             "此報告是開發用交叉驗證，不能取代未參與調參的測試。", "",
             f"- 基準：{json.dumps(b['method'], ensure_ascii=False)}",
             f"- 實驗：{json.dumps(c['method'], ensure_ascii=False)}", "",
             "| 指標 | 基準 | 實驗 | 差異（百分點） |", "|---|---:|---:|---:|"]
    for key, label in (("all_accuracy", "全部樣本正確率"),
                       ("evaluable_accuracy", "可評估詞正確率"), ("macro_f1", "Macro F1")):
        x, z = bm[key], cm[key]
        if x is not None and z is not None:
            lines.append(f"| {label} | {x:.2%} | {z:.2%} | {(z-x)*100:+.2f} |")
    if allow_difference is not None:
        label = "Dropout" if allow_difference == "dropout" else allow_difference
        lines += ["", f"{label}：基準 {b['protocol'][allow_difference]}；候選 {c['protocol'][allow_difference]}"]
    lines += ["", "## 各折結果", "", "| 折 | 基準 | 實驗 | 差異（百分點） |",
              "|---|---:|---:|---:|"]
    for k, x in bm["fold_accuracy"].items():
        z = cm["fold_accuracy"][k]
        names = b['protocol'].get('fold_groups', {}).get(k, [])
        label = f"{k}（保留 {','.join(names)}）" if names else k
        lines.append(f"| {label} | {x:.2%} | {z:.2%} | {(z-x)*100:+.2f} |")
    bmean, cmean = np.mean(list(bm['fold_accuracy'].values())), np.mean(list(cm['fold_accuracy'].values()))
    lines.append(f"| 各折等權平均 | {bmean:.2%} | {cmean:.2%} | {(cmean-bmean)*100:+.2f} |")
    fixed = int(np.sum((bp != true) & (cp == true)))
    broken = int(np.sum((bp == true) & (cp != true)))
    lines += ["", f"原本錯、現在對：{fixed} 筆；原本對、現在錯：{broken} 筆。",
              "", f"## 相同信心門檻 {threshold:.3f}", "",
              "以下只評估單一動作視窗，未套用攝影機的動作門檻與連續確認。", "",
              "| 組別 | 接受比例 | 接受後正確率 |", "|---|---:|---:|"]
    for name, a in (("基準", ba), ("實驗", ca)):
        accepted = keep & (a["proba"].max(1) >= threshold)
        coverage = float(accepted.sum() / keep.sum()) if keep.any() else 0.0
        precision = f"{np.mean(a['proba'].argmax(1)[accepted] == true[accepted]):.2%}" if accepted.any() else "無接受樣本"
        lines.append(f"| {name} | {coverage:.2%} | {precision} |")
    bcm = confusion_matrix(true, bp, labels=np.arange(len(classes)))
    ccm = confusion_matrix(true, cp, labels=np.arange(len(classes)))
    pairs = [(int(bcm[i, j]), i, j) for i in range(len(classes))
             for j in range(len(classes)) if i != j and bcm[i, j]]
    pairs.sort(reverse=True)
    lines += ["", "## 基準最常混淆的詞對", "", "| 真實 → 預測 | 基準錯誤數 | 實驗錯誤數 |",
              "|---|---:|---:|"]
    for count, i, j in pairs[:15]:
        lines.append(f"| {classes[i]} → {classes[j]} | {count} | {int(ccm[i, j])} |")
    rows = []
    for word in classes:
        x, z = bm["per_class"][word], cm["per_class"][word]
        rows.append({"詞彙": word, "樣本數": int(x["support"]),
                     "基準召回率": x["recall"], "實驗召回率": z["recall"],
                     "召回率差異_百分點": (z["recall"] - x["recall"]) * 100,
                     "基準F1": x["f1-score"], "實驗F1": z["f1-score"]})
    lines += ["", "## 解讀限制", "",
              "- 分數上升、各折方向一致，以及混淆詞減少，比單看信心值更有意義。",
              "- 建議以相同的另一組種子重跑兩組；微小差異不代表已證明改善。",
              "- 反覆依本報告調參會造成評估偏樂觀；最終要用保留的新場次確認。",
              ("- 本次依 A/B/C 留一人驗證；身分對應依使用者確認，僅三位組員，仍不能代表所有新使用者。"
               if b['protocol'].get('cv_mode') == 'signer' else
               "- 本次按錄製批次切分，不能當成未見使用者測試。"),
              "- 接受比例與正確率須一起看，不能靠少回答來宣稱辨識變好。"]
    if b["environment"] != c["environment"]:
        lines += ["- 注意：兩組的執行環境不同，請先排除套件版本或裝置差異。"]
    if b["protocol"]["cv_checkpoint"] == "best":
        lines += ["- 注意：使用同一驗證折挑最佳輪數再評估，分數可能偏樂觀；建議兩組改用 last。"]
    if b["method"]["contrastive_weight"] != 0 or c["method"]["contrastive_weight"] <= 0:
        lines += ["- 注意：這組比較並非「無對比損失 vs. 有對比損失」，請確認實驗設計。"]
    return "\n".join(lines) + "\n", rows
