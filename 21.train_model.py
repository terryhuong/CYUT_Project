"""訓練 LSTM 手語模型：A/B/C 留一人驗證 + 全資料重訓並存檔。

可重用的資料載入 / 訓練 / 評估邏輯集中在 src/trainer.py。

用法：
  python 21.train_model.py                 完整訓練（交叉驗證 + 最終模型）
  python 21.train_model.py --quick         跳過交叉驗證，只練出模型
  python 21.train_model.py --epochs 30     調整訓練輪數
  python 21.train_model.py --ensemble 1    只練 1 個模型（較快，準確率較低）
  python 21.train_model.py --arch lstm --no-velocity   舊版模型（對照用）
  python 21.train_model.py --train-views 2 --contrastive-weight 0.1 --cv-checkpoint last --out data/experiments/supcon.pkl

預設是 ConvLSTM＋速度特徵、ENSEMBLE 個模型取機率平均（2026-11-26 對照實驗，見 src/model.py）。
"""
import argparse
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import os, sys, pickle
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import trainer
from src.trainer import (load_dataset, confusion_pairs, full_report,
                         EPOCHS, N_FOLDS, SEQ_LEN)
from src.features import FEAT_DIM, MOTION_THRESH
from src.model import build_model, ARCHS
from src.experiment import dataset_fingerprint, code_fingerprints, save_cv_results

ENSEMBLE = 3    # 集成的模型數：各自換種子訓練，推理時機率平均


def main():
    ap = argparse.ArgumentParser(description="訓練手語辨識模型")
    ap.add_argument("--quick", action="store_true", help="跳過交叉驗證（不會有準確率數字）")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help=f"訓練輪數（預設 {EPOCHS}）")
    ap.add_argument("--folds", type=int, default=N_FOLDS, help=f"session 模式折數（預設 {N_FOLDS}）；signer 固定 3 折")
    ap.add_argument("--cv-mode", choices=("signer", "session"), default="signer",
                    help="signer：A/B/C 留一人驗證（固定3折）；session：原錄製批次交叉驗證")
    ap.add_argument("--check-only", action="store_true", help="只載入資料與檢查切分，不訓練或輸出模型")
    ap.add_argument("--min-samples", type=int, default=0, help="樣本數不足的詞直接跳過")
    ap.add_argument("--out", default="data/model.pkl", help="模型輸出路徑")
    ap.add_argument("--arch", default="convlstm", choices=list(ARCHS), help="模型架構（預設 convlstm）")
    ap.add_argument("--no-velocity", action="store_true", help="不加速度特徵（舊版輸入 126 維）")
    ap.add_argument("--ensemble", type=int, default=ENSEMBLE, help=f"集成模型數（預設 {ENSEMBLE}）")
    ap.add_argument("--seed", type=int, default=0, help="第一個模型的種子，集成依序加 1")
    ap.add_argument("--batch-size", type=int, default=trainer.BATCH, help="每批原始樣本數")
    ap.add_argument("--train-views", type=int, choices=(1, 2), default=1,
                    help="每筆訓練樣本的獨立增強視圖數；公平對照時兩組都用 2")
    ap.add_argument("--contrastive-weight", type=float, default=0.0,
                    help="SupCon 損失權重，0 為原分類訓練；第一輪實驗可試 0.1")
    ap.add_argument("--contrastive-temperature", type=float, default=0.1, help="SupCon 溫度，必須大於 0")
    ap.add_argument("--cv-checkpoint", choices=("best", "last"), default=None,
                    help="best 用驗證折挑輪數；比較實驗建議兩組都用 last（固定末輪）")
    args = ap.parse_args()
    args.cv_checkpoint = args.cv_checkpoint or ("last" if args.cv_mode == "signer" else "best")
    if args.cv_mode == "signer":
        if args.cv_checkpoint != "last":
            ap.error("留一人驗證需要 --cv-checkpoint last，不能用保留者挑選輪數")
        args.folds = 3
    if args.epochs < 1 or args.folds < 2 or args.batch_size < 1 or args.seed < 0 or args.ensemble < 1:
        ap.error("epochs、batch-size、ensemble 必須 >=1，folds 必須 >=2，seed 必須 >=0")
    if not math.isfinite(args.contrastive_weight) or args.contrastive_weight < 0:
        ap.error("contrastive-weight 必須為有限非負數")
    if not math.isfinite(args.contrastive_temperature) or args.contrastive_temperature <= 0:
        ap.error("contrastive-temperature 必須為有限正數")
    if args.contrastive_weight > 0 and args.train_views != 2:
        ap.error("SupCon 需要 --train-views 2")
    if args.contrastive_weight > 0 and Path(args.out).resolve() == Path("data/model.pkl").resolve():
        ap.error("SupCon 實驗請用 --out 另存，例如 data/experiments/supcon.pkl，保留現役模型")

    CLEAN_TRACKS = trainer.CLEAN_TRACKS
    X, y, groups, classes = load_dataset(min_samples=args.min_samples, clean_tracks=CLEAN_TRACKS,
                                       group_by="folder" if args.cv_mode == "signer" else "session")
    N_CLASS = len(classes)
    if N_CLASS < 2:
        ap.error("至少需要兩個詞的有效資料才能訓練分類模型")
    split_mode = "folder" if args.cv_mode == "signer" else "session"
    splits = trainer.validation_splits(X, y, groups, args.folds, split_mode) if not args.quick or args.check_only else []
    for k, (tr, va) in enumerate(splits, 1):
        absent = set(y[va]) - set(y[tr])
        if args.cv_mode == "signer" and absent:
            ap.error("留一人驗證的訓練資料缺少驗證詞：" + "、".join(classes[c] for c in sorted(absent)))
        print(f"[切分檢查 {k}/{len(splits)}] 訓練 {len(tr)} 筆；驗證 {len(va)} 筆"
              + (f"；保留組員 {','.join(sorted(set(groups[va])))}" if args.cv_mode == "signer" else ""), flush=True)
    print(f"[裝置] {trainer.DEVICE}", flush=True)
    if args.check_only:
        print("[檢查完成] 未啟動訓練，未輸出模型。")
        return
    USE_VEL = not args.no_velocity
    IN_DIM  = FEAT_DIM * 2 if USE_VEL else FEAT_DIM     # 速度特徵與座標同寬
    N_ENS   = max(1, args.ensemble)
    protocol = {
        "dataset_sha256": dataset_fingerprint(X, y, groups, classes),
        "code_sha256": code_fingerprints(),
        "arch": args.arch, "use_velocity": USE_VEL, "clean_tracks": CLEAN_TRACKS,
        "epochs": args.epochs, "folds": args.folds,
        "split_random_state": 42 if args.cv_mode == "session" else None,
        "cv_mode": args.cv_mode,
        "fold_groups": {str(k): sorted(set(groups[va])) for k, (_, va) in enumerate(splits, 1)}
                       if args.cv_mode == "signer" else {},
        "ensemble": N_ENS, "seeds": list(range(args.seed, args.seed + N_ENS)),
        "batch_size": args.batch_size, "train_views": args.train_views,
        "cv_checkpoint": args.cv_checkpoint, "lr": trainer.LR,
        "weight_decay": 1e-4, "label_smoothing": trainer.LABEL_SMOOTH,
    }
    method = {"contrastive_weight": args.contrastive_weight,
              "contrastive_temperature": args.contrastive_temperature}

    # 每個詞有幾個「錄製組」（同一次錄製為一組，見 trainer.load_dataset）。
    # 只有 1 組的詞在 session-aware 交叉驗證時整組被拿去驗證、訓練沒看過，預測必錯：
    # 這是評估方式的限制，不代表模型壞掉，補收第二次錄製才能評估。
    # 它們不參與準確率、信心門檻校準與誤判詞對的統計，否則必錯的樣本會把信心門檻推到不合理的高。
    n_groups  = np.array([len(set(groups[y == c])) for c in range(N_CLASS)])
    evaluable = n_groups >= 2
    single    = [classes[c] for c in range(N_CLASS) if not evaluable[c]]
    FEAT_DESC = "雙手座標＋速度" if USE_VEL else "雙手座標"

    n_param = sum(p.numel() for p in build_model(args.arch, IN_DIM, N_CLASS).parameters())
    print(f"\n[模型] {args.arch} × {N_ENS}  每個參數量：{n_param:,}"
          f"  輸入 {IN_DIM} 維（{FEAT_DESC}）")
    print(f"[訓練設定] 每筆 {args.train_views} 個增強視圖；CE + {args.contrastive_weight:g} × SupCon"
          f"；溫度 {args.contrastive_temperature:g}；CV checkpoint={args.cv_checkpoint}")

    # ── 訓練：集成的每個模型各做「交叉驗證＋全資料最終模型」，多個模型平行跑 ──
    jobs = [dict(X=X, y=y, groups=groups, n_class=N_CLASS, arch=args.arch, in_dim=IN_DIM,
                 use_velocity=USE_VEL, epochs=args.epochs, folds=args.folds, seed=args.seed + m,
                 do_cv=not args.quick, train_views=args.train_views,
                 contrastive_weight=args.contrastive_weight,
                 contrastive_temperature=args.contrastive_temperature,
                 cv_checkpoint=args.cv_checkpoint, batch_size=args.batch_size) for m in range(N_ENS)]
    for job in jobs:
        job["cv_mode"] = split_mode
    print(f"\n[訓練] {N_ENS} 個模型{'平行' if N_ENS > 1 else ''}訓練"
          + ("" if args.quick else f"，各做 {args.folds}-fold 交叉驗證（{args.cv_mode}）"
                                   "後再用全部資料訓練"))
    if N_ENS > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=N_ENS, mp_context=ctx) as ex:
            results = list(ex.map(trainer.ensemble_member, jobs))
    else:
        results = [trainer.ensemble_member(jobs[0])]
    final_states = [r["state"] for r in results]
    if not args.quick:
        for result in results[1:]:
            for key in ("true", "fold", "indices"):
                if not np.array_equal(result[key], results[0][key]):
                    raise RuntimeError("集成模型的交叉驗證樣本無法逐筆對齊：" + key)

    # ── 開發用交叉驗證（不能取代未參與調參的測試）──────
    cv_mean = cv_std = 0.0
    conf_thr = None
    acc_eval = None
    report = []     # 交叉驗證結果另存成文字檔：規劃要補收 / 重收哪些詞時要看
    if args.quick:
        print("\n[快速模式] 跳過交叉驗證")
    else:
        # 集成：各模型換種子、切分相同，驗證機率逐筆平均後再算準確率
        agg_proba = np.mean([r["proba"] for r in results], axis=0)
        agg_pred  = agg_proba.argmax(1)
        agg_true  = results[0]["true"]
        agg_fold  = results[0]["fold"]
        fold_accs = [float((agg_pred[agg_fold == k] == agg_true[agg_fold == k]).mean())
                     for k in range(1, args.folds + 1)]
        cv_mean, cv_std = float(np.mean(fold_accs)), float(np.std(fold_accs))
        print(f"\n[交叉驗證結果] {args.folds}-fold{f'（{N_ENS} 個模型集成）' if N_ENS > 1 else ''} 準確率：{cv_mean:.1%} ± {cv_std:.1%}")

        agg_true_a, agg_pred_a = np.asarray(agg_true), np.asarray(agg_pred)
        keep = evaluable[agg_true_a]                     # 只留「可評估的詞」的驗證樣本
        acc_eval = float((agg_pred_a[keep] == agg_true_a[keep]).mean())
        print(f"  排除 {len(single)} 個只有 1 個錄製組、無法評估的詞後（{int(keep.sum())} 筆）：{acc_eval:.1%}")

        print("\n[彙整分類報告]（每筆資料各被驗證一次）")
        report += [f"訓練時間：{datetime.now():%Y-%m-%d %H:%M}",
                   f"資料：{len(X)} 筆、{N_CLASS} 個詞；輸入 {IN_DIM} 維（{FEAT_DESC}）；"
                   f"模型 {args.arch} × {N_ENS}（機率平均）",
                   f"損失：CE + {args.contrastive_weight:g} × SupCon；每筆 {args.train_views} 個視圖；"
                   f"CV checkpoint={args.cv_checkpoint}；種子 {protocol['seeds']}",
                   f"{args.folds}-fold 交叉驗證準確率：{cv_mean:.1%} ± {cv_std:.1%}"
                   f"（各折 {' '.join(f'{a:.0%}' for a in fold_accs)}）",
                   f"排除 {len(single)} 個只有 1 個錄製組、無法評估的詞後：{acc_eval:.1%}（{int(keep.sum())} 筆）",
                   f"交叉驗證方式：{args.cv_mode}；保留組別：{protocol['fold_groups']}",
                   "只有一組資料、無法評估的詞："
                   + ("、".join(single) or "無"), "",
                   "[各詞分類報告]（recall 低 = 這個詞常認不出來）",
                   full_report(agg_true, agg_pred, classes)]
        report.append("（以下只統計可評估的詞；無法評估的詞預測必錯，列進來會誤導補收方向）")
        report.append(confusion_pairs(agg_true_a[keep], agg_pred_a[keep], classes, top=30))

        # 推理信心門檻：用交叉驗證（模型沒看過的資料）校準，不再寫死
        conf_thr, cover, prec = trainer.calibrate_conf_thresh(agg_proba[keep], agg_true_a[keep])
        line = (f"[信心門檻] 校準為 {conf_thr:.3f}：{cover:.0%} 的預測會出結果，其中 {prec:.0%} 正確"
                f"（目標 {trainer.CONF_TARGET_PRECISION:.0%}）")
        print("\n" + line)
        report += ["", line]
        report += ["注意：以上為開發用交叉驗證與 OOF 門檻校準估計，不是獨立測試成績。"]
        summary_path, predictions_path = save_cv_results(
            args.out, protocol, method, classes, groups, y, agg_proba, agg_true_a,
            agg_fold, results[0]["indices"], evaluable,
            {"numpy": np.__version__, "torch": version("torch"),
             "scikit-learn": version("scikit-learn"), "device": str(trainer.DEVICE)})
        print(f"[實驗產物] {summary_path}、{predictions_path}")

    # ── 用全部資料訓練最終模型並儲存 ──────────────

    # ── 每個詞的推理動作門檻：靜態手勢（誰、是…）放寬，其餘維持全域門檻 ──
    motion_thr = trainer.motion_thresholds(classes)
    relaxed = {c: t for c, t in sorted(motion_thr.items(), key=lambda kv: kv[1]) if t < MOTION_THRESH}
    print(f"\n[動作門檻] 全域 {MOTION_THRESH}；{len(relaxed)} 個靜態手勢放寬："
          + ("、".join(f"{c}({t:.4f})" for c, t in relaxed.items()) or "無"))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "arch":        args.arch,
        "use_velocity": USE_VEL,
        "model_states": final_states,     # 集成：推理時各模型機率平均
        "model_state": final_states[0],   # 只認得單一模型的舊程式仍能載入
        "classes":     classes,
        "seq_len":     SEQ_LEN,
        "feat_dim":    IN_DIM,
        "clean_tracks": CLEAN_TRACKS,
        "hidden":      128,
        "num_layers":  2,
        "cv_acc_mean": cv_mean,
        "cv_acc_std":  cv_std,
        "cv_acc_evaluable": acc_eval,     # 排除單一錄製組的詞之後的準確率
        "unevaluable_classes": single,
        "motion_thresh": motion_thr,
        "conf_thresh": conf_thr,          # None（--quick 沒有交叉驗證）→ 推理端用預設值
        "label_smooth": trainer.LABEL_SMOOTH,
        "training_protocol": protocol,
        "training_method": method,
    }
    with open(args.out, "wb") as f:
        pickle.dump(payload, f)

    if report:
        report_path = os.path.splitext(args.out)[0] + "_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
        print(f"[報告] 交叉驗證結果與誤判詞對已存到 {report_path}")

    print(f"\n[完成] 模型儲存 {args.out}"
          + (f"  交叉驗證準確率：{cv_mean:.1%} ± {cv_std:.1%}" if not args.quick else ""))


if __name__ == "__main__":   # 集成模型用子行程平行訓練（spawn 會重新匯入本檔）
    main()
