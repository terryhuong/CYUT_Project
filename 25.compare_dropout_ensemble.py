"""比較 23.search_dropout.py 保存的雙模型與三模型集成預測。"""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from src.dropout_search import ROOT, check_result, result_path
from src.experiment import load_results, metrics, validate_comparison, save_cv_results


DEFAULT_RUN = ROOT / "data/experiments/imported/dropout/ensemble_session_f5_e30_3seeds"
SEEDS = (0, 10, 20)
COMBINATIONS = {
    "all_0.3": (0.3, 0.3, 0.3),
    "all_0.2": (0.2, 0.2, 0.2),
    "mixed": (0.2, 0.2, 0.3),
    "mixed_0.3_0.3_0.2": (0.3, 0.3, 0.2),
    "pair_0.2_0.3": (0.2, 0.3),
}


def compare(root):
    config_path = root / "search_config.json"
    if not config_path.is_file():
        raise ValueError(f"找不到 {config_path}。請先執行 23.search_dropout.py。")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # 每份結果先核對原始種子，再排除種子欄位比對其餘協定與逐筆排列。
    reference = None
    predictions = {}
    for dropout in (0.2, 0.3):
        for seed in SEEDS:
            path = result_path(root, dropout, seed)
            try:
                result = load_results(path)
                check_result(result, config, dropout, seed)
                metadata, arrays = result
                protocol = dict(metadata["protocol"])
                del protocol["seeds"]
                aligned = ({**metadata, "protocol": protocol}, arrays)
                if reference is None:
                    reference = aligned
                validate_comparison(reference, aligned, allow_difference="dropout")
            except (OSError, BadZipFile, ValueError, KeyError) as exc:
                raise ValueError(f"Dropout={dropout:g}、seed={seed} 的結果無法使用（{path}）\n{exc}") from exc
            predictions[dropout, seed] = arrays["proba"]

    arrays = reference[1]
    results = {}
    for name, dropouts in COMBINATIONS.items():
        seeds = SEEDS[:len(dropouts)]
        proba = np.mean([predictions[dropout, seed] for dropout, seed in zip(dropouts, seeds)], axis=0)
        scores = metrics(proba, arrays["true"], arrays["fold"], arrays["evaluable"], arrays["classes"])
        fold_mean = float(np.mean(list(scores["fold_accuracy"].values())))
        results[name] = {"seeds": seeds, "dropouts": dropouts,
                         "fold_mean_accuracy": fold_mean, **scores}
    return results


def main():
    parser = argparse.ArgumentParser(description="比較五種 Dropout 集成，包含三模型與雙模型方案")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUN, help="23.search_dropout.py 的輸出目錄")
    args = parser.parse_args()
    root = args.out_dir.resolve()
    out = root / "ensemble_summary.json"
    try:
        results = compare(root)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # 保存逐筆排列的混合集成 OOF，供 confidence 與 low-recall 使用。
        source = load_results(result_path(root, .2, 0))
        meta, arrays = source
        dropouts = COMBINATIONS["mixed"]
        proba = np.mean([load_results(result_path(root, p, seed))[1]["proba"]
                         for p, seed in zip(dropouts, SEEDS)], axis=0)
        protocol = {**meta["protocol"], "dropout": None, "member_dropouts": list(dropouts),
                    "ensemble": 3, "seeds": list(SEEDS)}
        per_class_evaluable = np.asarray([bool(arrays["evaluable"][arrays["true"] == c].all())
                                         for c in range(len(arrays["classes"]))])
        save_cv_results(root / 'mixed.pkl', protocol, meta['method'], arrays['classes'].tolist(),
                        arrays['groups'], arrays['true'], proba, arrays['true'], arrays['fold'],
                        np.arange(len(arrays['true'])), per_class_evaluable, meta['environment'])
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"[無法比較] {exc}\n")

    for name, scores in results.items():
        print(f"{name}: 整體正確率={scores['all_accuracy']:.2%}，"
              f"Macro F1={scores['macro_f1']:.2%}，各折等權平均={scores['fold_mean_accuracy']:.2%}")
    print(f"[已儲存] {out}")


if __name__ == "__main__":
    main()
