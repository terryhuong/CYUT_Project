"""Compare confidence thresholds using saved OOF predictions."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from src.confidence import evaluate, format_report


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "data/final_runs/recommended/final_metrics.json"


def main():
    ap = argparse.ArgumentParser(description="比較固定模型在不同信心門檻下的輸出情況")
    ap.add_argument("metrics", nargs="?", type=Path, default=DEFAULT_SOURCE,
                    help="模型的 *_metrics.json，預設使用 final 組合模型的五折 OOF")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.6, 0.7])
    ap.add_argument("--out", type=Path, help="新 Markdown 報告路徑，同時輸出 JSON")
    args = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out or ROOT / f"data/experiments/confidence/thresholds_{stamp}.md"
    json_path = out.with_suffix(".json")
    if out.suffix.lower() != ".md" or out.exists() or json_path.exists():
        ap.error("輸出須為尚未存在的 .md 與同名 .json 檔")
    try:
        report = evaluate(args.metrics, args.thresholds)
        markdown = format_report(report)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        out.parent.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for path, content in ((out, markdown), (json_path, payload)):
                with path.open("x", encoding="utf-8") as file:
                    created.append(path)
                    file.write(content)
        except OSError:
            for path in created:
                path.unlink()
            raise
    except (ValueError, OSError, KeyError, TypeError) as error:
        ap.exit(2, f"[無法分析] {error}\n")
    print(markdown)
    print(f"[已儲存] {out}\n[已儲存] {json_path}")


if __name__ == "__main__":
    main()
