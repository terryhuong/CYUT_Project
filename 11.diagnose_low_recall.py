"""Inspect low-recall words using matching OOF results and raw clips."""
import argparse
from datetime import datetime
from pathlib import Path

from src.low_recall import DEFAULT_CE, DEFAULT_SUPCON, diagnose


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, help="僅診斷一個模型的 OOF；取代 baseline/candidate")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_CE)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_SUPCON)
    ap.add_argument("--data-dir", type=Path, default=Path("dynamic_dataset"))
    ap.add_argument("--words", nargs="+", help="指定要複查的詞")
    ap.add_argument("--limit", type=int, default=10, help="自動選詞數，至少 5")
    ap.add_argument("--recall-below", type=float, default=0.5)
    ap.add_argument("--require-match", action="store_true", help="指紋不同時停止診斷")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.limit < 5 or not 0 <= args.recall_below <= 1:
        ap.error("limit 至少為 5，recall-below 須介於 0 和 1")
    if args.metrics:
        args.baseline = args.candidate = args.metrics
    out = args.out or Path("data/low_recall_reports") / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        lines, samples = diagnose(args.baseline, args.candidate, args.data_dir, out,
                                  words=args.words, limit=args.limit, recall_below=args.recall_below, require_match=args.require_match,
                                  model_labels=("模型", "模型複查") if args.metrics else ("CE", "SupCon"))
    except (ValueError, OSError, KeyError) as error:
        ap.exit(1, f"診斷失敗 {error}\n")
    print("\n".join(lines[:18]))
    print(f"[完成] {len(samples)} 筆可追查素材，報告位於 {out / 'report.md'}")


if __name__ == "__main__":
    main()
