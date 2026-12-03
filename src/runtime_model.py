"""The reviewed model shipped with the translation web app and camera test."""
from pathlib import Path

MODEL_FILENAME = "supcon_loso_e30_sorted_s10.pkl"
MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / MODEL_FILENAME
MODEL_LABEL = "SupCon · 留一人驗證 3 折 · 30 輪 · seed 10"
