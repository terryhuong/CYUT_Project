"""The reviewed model shipped with the translation web app and camera test."""
from pathlib import Path
import hashlib
import json

MODEL_FILENAME = "supcon_loso_e30_sorted_s10.pkl"
MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / MODEL_FILENAME
MODEL_LABEL = "SupCon · 留一人驗證 3 折 · 30 輪 · seed 10"

DATA_DIR = MODEL_PATH.parent
BASELINE_PATH = MODEL_PATH
ACTIVE_MANIFEST = DATA_DIR / "active_model.json"
if ACTIVE_MANIFEST.exists():
    selected = json.loads(ACTIVE_MANIFEST.read_text(encoding="utf-8"))
    candidate = (DATA_DIR / selected["model"]).resolve()
    candidate.relative_to(DATA_DIR.resolve())
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != selected["sha256"]:
        raise ValueError("啟用模型的 SHA-256 不符，請重新驗證並啟用")
    MODEL_PATH = candidate
    MODEL_FILENAME = candidate.relative_to(DATA_DIR.resolve()).as_posix()
    MODEL_LABEL = selected["label"]
else:
    MODEL_LABEL += "（舊模型；尚未啟用整合版）"

MODEL_ID = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() if MODEL_PATH.exists() else "missing"
