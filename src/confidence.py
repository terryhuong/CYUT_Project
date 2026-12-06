"""Evaluate confidence thresholds on saved, out-of-fold predictions."""
import hashlib
from pathlib import Path

import numpy as np

from src.experiment import load_results, validate_comparison


def summarize_thresholds(data, thresholds, mask):
    mask = np.asarray(mask, dtype=bool)
    true = data["true"][mask]
    proba = data["proba"][mask]
    correct = proba.argmax(1) == true
    confidence = proba.max(1)
    total = len(true)
    rows = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        accepted_correct = int((accepted & correct).sum())
        accepted_wrong = accepted_count - accepted_correct
        rejected_correct = int((~accepted & correct).sum())
        rows.append({
            "threshold": float(threshold),
            "total": total,
            "accepted": accepted_count,
            "accepted_correct": accepted_correct,
            "accepted_wrong": accepted_wrong,
            "rejected": total - accepted_count,
            "rejected_correct": rejected_correct,
            "rejected_wrong": int((~accepted & ~correct).sum()),
            "coverage": accepted_count / total if total else None,
            "accepted_accuracy": accepted_correct / accepted_count if accepted_count else None,
            "correct_output_rate": accepted_correct / total if total else None,
            "wrong_output_rate": accepted_wrong / total if total else None,
        })
    return rows


def evaluate(source, thresholds=(0.5, 0.6, 0.7)):
    source = Path(source).resolve()
    thresholds = sorted(set(float(value) for value in thresholds))
    if not thresholds or any(not np.isfinite(t) or not 0 <= t <= 1 for t in thresholds):
        raise ValueError("門檻須為 0 到 1 之間的有限數值")
    result = load_results(source)
    summary, data = result
    validate_comparison(result, result)
    true, fold, classes = data["true"], data["fold"], data["classes"]
    count = len(true)
    if (not count or true.ndim != 1 or true.dtype.kind not in "iu"
            or classes.ndim != 1 or len(classes) < 2 or len(set(classes.tolist())) != len(classes)
            or np.any(true < 0) or np.any(true >= len(classes))):
        raise ValueError("類別或真實標籤不合法")
    if (fold.shape != true.shape or fold.dtype.kind not in "iu" or np.any(fold < 1)
            or data["groups"].shape != true.shape
            or data["evaluable"].shape != true.shape or data["evaluable"].dtype.kind != "b"):
        raise ValueError("折號、錄製組或可評估標記不合法")
    predictions = source.parent / summary["predictions_file"]
    report = {
        "source_metrics": str(source),
        "source_predictions": str(predictions),
        "source_sha256": {
            "metrics": hashlib.sha256(source.read_bytes()).hexdigest(),
            "predictions": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        },
        "protocol": summary["protocol"],
        "method": summary["method"],
        "environment": summary["environment"],
        "sample_count": count,
        "class_count": len(classes),
        "raw_accuracy": float(np.mean(data["proba"].argmax(1) == true)),
        "thresholds": thresholds,
        "all": summarize_thresholds(data, thresholds, np.ones(count, dtype=bool)),
        "evaluable": summarize_thresholds(data, thresholds, data["evaluable"]),
        "folds": {},
        "per_class": {},
    }
    for k in np.unique(fold):
        key = str(int(k))
        report["folds"][key] = {
            "held_out_groups": summary["protocol"].get("fold_groups", {}).get(key, []),
            "rows": summarize_thresholds(data, thresholds, fold == k),
        }
    for i, word in enumerate(classes.tolist()):
        report["per_class"][word] = summarize_thresholds(data, thresholds, true == i)
    return report


def format_report(report):
    def percentage(value):
        return "—" if value is None else f"{value:.2%}"

    def table(rows):
        lines = [
            "| 門檻 | 總筆數 | 接受筆數 | 接受比例 | 接受後正確率 | 正確輸出／全部 | 錯誤輸出／全部 | 擋下正確筆數 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['threshold']:g} | {row['total']} | {row['accepted']} | "
                f"{percentage(row['coverage'])} | {percentage(row['accepted_accuracy'])} | "
                f"{percentage(row['correct_output_rate'])} | {percentage(row['wrong_output_rate'])} | "
                f"{row['rejected_correct']} |"
            )
        return lines

    lines = [
        "# 信心門檻比較", "",
        f"資料來源為 `{report['source_metrics']}`。",
        f"共有 {report['sample_count']} 筆素材與 {report['class_count']} 個詞。",
        f"套用門檻前的整體正確率為 {report['raw_accuracy']:.2%}。",
        "接受條件為最高預測機率大於或等於門檻。", "",
        "## 全部素材", "",
    ]
    lines += table(report["all"])
    lines += ["", "## 可評估素材", ""] + table(report["evaluable"])
    for fold, values in report["folds"].items():
        groups = "、".join(values["held_out_groups"])
        label = f"第 {fold} 折" + (f"（保留 {groups}）" if groups else "")
        lines += ["", f"## {label}", ""] + table(values["rows"])
    lines += [
        "", "## 判讀方式", "",
        "- 接受比例的分母為該表全部素材。接受後正確率的分母為接受筆數。",
        "- 正確輸出／全部與錯誤輸出／全部，分別使用該表全部素材作分母。",
        "- 擋下正確筆數記錄原本分類正確、但未達門檻的素材。",
        "- 接受筆數為零時，接受後正確率顯示 —。空的評估範圍以 — 表示比例。",
        "- JSON 報告另含各詞、各門檻的完整筆數與比例。",
        "- 這份結果以單段素材為單位。網頁實測還會受到動作門檻、確認幀數與攝影機追蹤影響。",
        "- 用這份資料選門檻後，應以新的保留錄製資料確認現場表現。",
    ]
    return "\n".join(lines) + "\n"
