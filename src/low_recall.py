"""Trace low-recall OOF predictions to source clips after verifying dataset identity."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.dataset import sample_files, recording_group
from src.experiment import dataset_fingerprint, load_results, validate_comparison
from src.features import HAND_DIM, VALID_DIMS, clean_hand_tracks, hands_only, hand_motion, longest_hand_gap
from src.vocab import get_all_labels

DEFAULT_BASE = Path("data/experiments/session_5fold/e30_s10")
DEFAULT_CE = DEFAULT_BASE / "ce/baseline_session_f5_e30_s10_metrics.json"
DEFAULT_SUPCON = DEFAULT_BASE / "supcon/supcon_session_f5_e30_s10_metrics.json"


def dataset_rows(data_dir, protocol, classes):
    """Mirror training file ordering and preparation without importing the trainer."""
    if protocol.get("cv_mode") not in ("session", "signer"):
        raise ValueError("報告缺少可核對的 cv_mode")
    X, y, groups, paths = [], [], [], []
    class_ids = {name: i for i, name in enumerate(classes)}
    for word in get_all_labels():
        if word not in class_ids:
            continue
        folder = data_dir / word
        for path in sample_files(folder):
            raw = np.load(path, allow_pickle=False)
            if raw.ndim != 2 or raw.shape[0] != 30 or raw.shape[1] not in VALID_DIMS:
                continue
            if not np.isfinite(raw).all():
                raise ValueError(f"素材含非有限數值，請先檢查 {path}")
            raw = hands_only(raw)
            X.append(clean_hand_tracks(raw) if protocol.get("clean_tracks") else raw)
            y.append(class_ids[word])
            paths.append(path)
            relative = path.relative_to(folder)
            match = re.match(r"^(\d{8}_\d{6})_", path.stem)
            if protocol["cv_mode"] == "signer":
                if len(relative.parts) != 2 or relative.parts[0] not in ("A", "B", "C"):
                    raise ValueError(f"素材缺少組員資料夾 {path}")
                groups.append(relative.parts[0])
            else:
                groups.append(recording_group(word, path))
    if not X:
        raise ValueError("找不到可核對的素材")
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), np.asarray(groups), paths


def signal_stats(raw):
    raw = hands_only(raw)
    left = np.abs(raw[:, :HAND_DIM]).sum(1) > 1e-6
    right = np.abs(raw[:, HAND_DIM:]).sum(1) > 1e-6
    return {
        "left_present": float(left.mean()),
        "right_present": float(right.mean()),
        "both_present": float((left & right).mean()),
        "empty_frames": float((~(left | right)).mean()),
        "longest_internal_gap": int(longest_hand_gap(raw)),
        "motion": hand_motion(raw),
    }


def choose_words(classes, arrays, words, limit, recall_below):
    if words:
        unknown = sorted(set(words) - set(classes))
        if unknown:
            raise ValueError("報告中找不到指定詞 " + "、".join(unknown))
        return list(dict.fromkeys(words))
    recalls = {}
    for i, word in enumerate(classes):
        mask = arrays[0]["true"] == i
        recalls[word] = min(float((a["proba"][mask].argmax(1) == i).mean()) for a in arrays)
    selected = [word for word in ("附近", "重複", "翻譯", "你好", "好") if word in classes]
    for word in sorted(classes, key=lambda name: (recalls[name], name)):
        if len(selected) >= limit:
            break
        if word not in selected and recalls[word] < recall_below:
            selected.append(word)
    return selected


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnose(ce_path, supcon_path, data_dir, out, *, words=None, limit=10, recall_below=0.5,
             require_match=False, model_labels=("CE", "SupCon")):
    out, data_dir = Path(out), Path(data_dir)
    if out.exists():
        raise ValueError("輸出目錄已存在，請選擇新目錄")
    baseline, candidate = load_results(ce_path), load_results(supcon_path)
    validate_comparison(baseline, candidate)
    classes = baseline[1]["classes"].tolist()
    X, current_y, current_groups, paths = dataset_rows(data_dir, baseline[0]["protocol"], classes)
    # NumPy/Windows 舊報告的標籤可能是 int32，sklearn 新版則是 int64。
    # 僅核對這兩種整數儲存寬度；素材內容、順序、組別仍須完全一致。
    fingerprints = {dataset_fingerprint(X, current_y.astype(dtype), current_groups, classes)
                    for dtype in (np.int32, np.int64)}
    matched = (baseline[0]["protocol"].get("dataset_sha256") in fingerprints
               and np.array_equal(current_y, baseline[1]["true"])
               and np.array_equal(current_groups, baseline[1]["groups"]))
    del X
    if require_match and not matched:
        raise ValueError("目前素材與驗證報告的資料指紋不同，停止逐檔配對")

    arrays = [baseline[1], candidate[1]]
    classes = arrays[0]["classes"].tolist()
    selected = choose_words(classes, arrays, words, limit, recall_below)
    predictions = [a["proba"].argmax(1) for a in arrays]
    word_rows, confusion_rows, samples = [], [], []
    duplicate_index = defaultdict(list)
    for i, path in enumerate(paths):
        word = classes[int(current_y[i])]
        if word not in selected:
            continue
        relative = path.relative_to(data_dir)
        group = relative.parts[1] if len(relative.parts) == 3 else "未分類"
        raw = np.load(path, allow_pickle=False)
        stats = signal_stats(raw)
        cleaned = signal_stats(clean_hand_tracks(raw))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        duplicate_index[(word, digest)].append((group, relative.as_posix()))
        item = {"path": relative.as_posix(), "word": word, "group": group,
                "fold": int(arrays[0]["fold"][i]) if matched else "", "sha256": digest}
        for name, pred, a in zip(model_labels, predictions, arrays):
            item[name + "_prediction"] = classes[int(pred[i])] if matched else ""
            item[name + "_correct"] = bool(pred[i] == a["true"][i]) if matched else ""
            item[name + "_confidence"] = float(a["proba"][i].max()) if matched else ""
        item.update(stats)
        item["cleaned_longest_internal_gap"] = cleaned["longest_internal_gap"]
        item["cleaned_empty_frames"] = cleaned["empty_frames"]
        item["review_reason"] = "、".join(reason for condition, reason in (
            (stats["empty_frames"] > 0.3, "超過三成幀沒有偵測到任何手"),
            (stats["longest_internal_gap"] > 2, "存在超過兩幀的手部中斷"),
            (matched and not item[model_labels[0] + "_correct"] and not item[model_labels[1] + "_correct"], "兩模型均誤判"),
        ) if condition)
        samples.append(item)
    for item in samples:
        matches = duplicate_index[(item["word"], item["sha256"])]
        item["identical_content_other_groups"] = " | ".join(
            path for group, path in matches if group != item["group"])
    for word in selected:
        clip_rows = [sample for sample in samples if sample["word"] == word]
        for group in ("全部", "A", "B", "C"):
            clips = clip_rows if group == "全部" else [s for s in clip_rows if s["group"] == group]
            n = len(clips)
            mask = arrays[0]["true"] == classes.index(word)
            if group != "全部":
                if matched:
                    signer = np.asarray([p.relative_to(data_dir).parts[1]
                                         if len(p.relative_to(data_dir).parts) == 3 else "未分類"
                                         for p in paths])
                    mask = mask & (signer == group)
                else:
                    mask = mask & (arrays[0]["groups"] == group)
            oof_n = int(mask.sum())
            word_rows.append({
                "word": word, "group": group, "samples": n, "OOF_samples": oof_n,
                model_labels[0] + "_recall": float((predictions[0][mask] == arrays[0]["true"][mask]).mean()) if oof_n else "",
                model_labels[1] + "_recall": float((predictions[1][mask] == arrays[1]["true"][mask]).mean()) if oof_n else "",
                "mean_empty_frames": np.mean([s["empty_frames"] for s in clips]) if n else "",
                "mean_both_present": np.mean([s["both_present"] for s in clips]) if n else "",
                "clips_gap_over_2": sum(s["longest_internal_gap"] > 2 for s in clips),
            })
            for model, pred in zip(model_labels, predictions):
                counts = Counter(classes[int(i)] for i in pred[mask & (pred != arrays[0]["true"])])
                for target, count in counts.most_common():
                    confusion_rows.append({"word": word, "group": group, "model": model,
                                           "predicted_word": target, "count": count,
                                           "fraction_of_word": count / oof_n})
    lines = [
        "# 低分詞診斷", "",
        f"目前素材共 {len(paths)} 筆、{len(classes)} 個詞。歷史驗證共 {len(arrays[0]['true'])} 筆。",
        f"資料指紋配對 {'一致，可追查逐檔預測' if matched else '不同，逐檔預測欄位留白'}。",
        "召回率與誤判數來自歷史 OOF，A/B/C 筆數來自目前資料夾。",
        f"{model_labels[0]} 驗證來源 {Path(ce_path).as_posix()}",
        f"{model_labels[1]} 驗證來源 {Path(supcon_path).as_posix()}",
        f"已選詞彙 {'、'.join(selected)}", "",
        f"| 詞彙 | A 筆數 | B 筆數 | C 筆數 | {model_labels[0]} 召回率 | {model_labels[1]} 召回率 | 最常誤判成 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for word in selected:
        totals = next(row for row in word_rows if row["word"] == word and row["group"] == "全部")
        counts = [next(row["samples"] for row in word_rows if row["word"] == word and row["group"] == g)
                  for g in ("A", "B", "C")]
        tops = []
        for model in model_labels:
            errors = [r for r in confusion_rows if r["word"] == word and r["group"] == "全部" and r["model"] == model]
            tops.append("、".join(f"{r['predicted_word']}({r['count']})" for r in errors[:3]) or "無")
        lines.append(f"| {word} | {counts[0]} | {counts[1]} | {counts[2]} | "
                     f"{totals[model_labels[0] + '_recall']:.1%} | {totals[model_labels[1] + '_recall']:.1%} | {'／'.join(tops)} |")
    lines += [
        "", "## 人工複查", "",
        "samples.csv 列出目前素材路徑與品質。逐檔預測只在資料指紋一致時提供。",
        "prediction_errors.csv 列出歷史 OOF 的錯誤列號、組別與預測，matched_path 只在指紋一致時提供。",
        "word_groups.csv 的 samples 與 OOF_samples 分別記錄目前與歷史筆數。",
        "先依 word、group 篩選，再依 review_reason 與預測詞複查素材。跨組相同內容列在 identical_content_other_groups。",
        "單手比例、低動作量與缺口提供線索。靜態手語與單手比法需要人工確認。",
        "原始素材已移除手腕絕對位置，這份資料不足以還原拍攝畫面或確定左右手交換、標籤錯誤與動作完整性。",
        "review_template.csv 可記錄模型、詞彙、組員、試次、實際輸出、無輸出、追蹤中斷、確認秒數與備註。",
        "此報告使用離線 OOF 預測。現場測試請固定信心門檻與確認幀數，並另行記錄。",
    ]
    out.mkdir(parents=True, exist_ok=False)
    oof_errors = []
    for i, truth in enumerate(arrays[0]["true"]):
        word = classes[int(truth)]
        if word not in selected or all(pred[i] == truth for pred in predictions):
            continue
        oof_errors.append({
            "OOF_row": i, "word": word, "recorded_group": str(arrays[0]["groups"][i]),
            "fold": int(arrays[0]["fold"][i]),
            model_labels[0] + "_prediction": classes[int(predictions[0][i])],
            model_labels[1] + "_prediction": classes[int(predictions[1][i])],
            "matched_path": paths[i].relative_to(data_dir).as_posix() if matched else "",
        })
    if oof_errors:
        write_table(out / "prediction_errors.csv", oof_errors)
    write_table(out / "word_groups.csv", word_rows)
    if confusion_rows:
        write_table(out / "confusions.csv", confusion_rows)
    write_table(out / "samples.csv", samples)
    template = [{"model": model, "word": word, "person": person, "trial": trial,
                 "recognized_word": "", "no_output": "", "tracking_interrupted": "",
                 "confirmation_seconds": "", "notes": ""}
                for word in selected for person in ("A", "B", "C")
                for model in model_labels for trial in range(1, 4)]
    write_table(out / "review_template.csv", template)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines, samples
