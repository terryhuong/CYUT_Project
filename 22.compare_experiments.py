"""比對 21.train_model.py 產生的 *_metrics.json，不載入 pickle 模型。"""
import argparse
import csv
from pathlib import Path

from src.experiment import comparison_report, load_results


def main():
    ap = argparse.ArgumentParser(description="配對比較兩次手語辨識交叉驗證")
    ap.add_argument("baseline", help="基準的 *_metrics.json")
    ap.add_argument("candidate", help="實驗的 *_metrics.json")
    ap.add_argument("--threshold", type=float, default=0.6, help="兩組共用的信心門檻（預設 0.6）")
    ap.add_argument("--out", help="輸出 Markdown 報告，同時輸出各詞比較 CSV")
    ap.add_argument("--allow-difference", choices=("dropout", "noise_std", "hand_dropout", "rotation_max_rad"), help="明確允許僅 Dropout 不同，其餘條件仍嚴格核對")
    args = ap.parse_args()
    try:
        report, rows = comparison_report(load_results(args.baseline), load_results(args.candidate),
                                         args.threshold, allow_difference=args.allow_difference)
    except (ValueError, OSError, KeyError) as e:
        ap.exit(2, f"[無法比較] {e}\n")
    print(report)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        csv_path = path.with_name(path.stem + "_per_class.csv")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[已儲存] {path}、{csv_path}")


if __name__ == "__main__":
    main()
