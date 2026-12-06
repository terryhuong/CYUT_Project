#!/usr/bin/env python3
"""一鍵環境設定：建立專用的 Python 環境、裝好套件，然後開啟操作選單。

主專案安裝 requirements.txt（含網頁、語義修正與朗讀）。
純收集包安裝 requirements-core.txt（不含訓練、網頁與語言模型套件）。
預設建立專用 venv；已啟用 Conda 時可加 --current-env 安裝到目前環境。
--check-only 只檢查目前環境；--no-menu 設定完成後不開啟選單。

為什麼要專用環境，而不是直接裝進電腦上的 Python：
  - mediapipe 在 Windows 上，安裝路徑有中文（例如使用者名稱是中文）就讀不到模型檔
  - torch 的檔案路徑很深，裝在太深的資料夾會超過 Windows 260 字元的路徑上限
  - 專案若放在 OneDrive 同步的桌面，環境跟著放進去會被同步、被鎖檔而安裝失敗
  → Windows 上環境放在 C:\\Users\\Public\\cyut_venv（短、純英文、不會被同步）

流程：檢查 Python 版本 → 選擇環境 → 安裝／補齊套件 → 每次執行完整自我檢查
     → 開啟選單 02.start.py；未通過檢查不會留下成功安裝紀錄。
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

IS_WIN = os.name == "nt"
KIT    = not (ROOT / "21.train_model.py").exists()     # 純收集版（03.make_collect_kit.py 產生）沒有訓練程式
REQ = ROOT / ("requirements-core.txt" if KIT else "requirements.txt")
SETUP_SCHEMA = "complete-environment-v2"
PACKAGE_MODULES = {
    "numpy": "numpy", "opencv-python": "cv2", "mediapipe": "mediapipe",
    "pillow": "PIL", "torch": "torch", "scikit-learn": "sklearn",
    "fastapi": "fastapi", "uvicorn": "uvicorn", "gtts": "gtts",
    "python-dotenv": "dotenv", "transformers": "transformers",
    "opencc-python-reimplemented": "opencc", "google-genai": "google.genai",
}
PY_MIN, PY_MAX = (3, 9), (3, 12)
PY_URL       = "https://www.python.org/downloads/release/python-3119/"
VCREDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
STAMP_NAME   = "cyut_setup_ok.txt"
BAR = "═" * 58


class SetupError(Exception):
    """設定失敗：訊息 + 給使用者的解法。"""
    def __init__(self, msg, hint=""):
        super().__init__(msg)
        self.hint = hint


def say(msg=""):
    print(msg, flush=True)


# ── Python 版本 ──────────────────────────────────────────
def check_python(v=None):
    v = tuple(v or sys.version_info[:2])
    if PY_MIN <= v <= PY_MAX:
        return
    why = ("3.13 以上太新：mediapipe 與 numpy 1.x 都還沒有對應版本。\n    "
           if v > PY_MAX else "")
    raise SetupError(f"目前用的 Python 是 {v[0]}.{v[1]}，這個專案需要 3.9～3.12。",
                     f"{why}請安裝 Python 3.11：{PY_URL}")


# ── 環境放哪裡 ───────────────────────────────────────────
def venv_python(vdir, windows=IS_WIN):
    return vdir / ("Scripts/python.exe" if windows else "bin/python")


def _writable(d):
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".cyut_write_test"
        probe.write_text("ok", encoding="ascii")
        probe.unlink()
        return True
    except OSError:
        return False


def venv_candidates(env=None, windows=IS_WIN):
    """依優先順序列出可放環境的位置。"""
    env = os.environ if env is None else env
    if env.get("CYUT_VENV"):                      # 進階／測試用：自訂位置
        return [Path(env["CYUT_VENV"])]
    if not windows:
        return [ROOT / ".venv"]
    cands = []
    if env.get("PUBLIC"):                          # C:\Users\Public：人人可寫、純英文
        cands.append(Path(env["PUBLIC"]) / "cyut_venv")
    cands.append(Path((env.get("SystemDrive") or "C:") + os.sep) / "cyut_venv")
    if env.get("LOCALAPPDATA"):
        cands.append(Path(env["LOCALAPPDATA"]) / "cyut_venv")
    cands.append(ROOT / ".venv")
    return cands


def pick_venv_dir(cands, windows=IS_WIN):
    """已經建過的優先（不重建）；否則挑第一個「純英文且可寫入」的位置。"""
    for d in cands:
        if venv_python(d, windows).exists():
            return d
    for d in cands:
        if str(d).isascii() and _writable(d):
            return d
    for d in cands:                                # 只剩中文路徑：先用，自我檢查失敗時會說明
        if _writable(d):
            return d
    raise SetupError("找不到可以寫入的位置來建立 Python 環境。",
                     r"確認 C:\Users\Public 可以寫入，或改用系統管理員身分執行。")


def in_venv(vdir):
    try:
        return Path(sys.prefix).resolve() == Path(vdir).resolve()
    except OSError:
        return False


def venv_works(vpy):
    if not vpy.exists():
        return False
    return subprocess.run([str(vpy), "-c", "import sys"], capture_output=True).returncode == 0


def create_venv(vdir):
    # 安全起見：資料夾已有東西、又不是 Python 環境，就不碰（避免 --clear 誤刪）
    if vdir.exists() and any(vdir.iterdir()) and not (vdir / "pyvenv.cfg").exists():
        raise SetupError(f"{vdir} 已存在而且不是 Python 環境，為了安全不會覆蓋。",
                         "請手動清空或刪除這個資料夾後再試。")
    say(f"\n建立專用 Python 環境：{vdir}")
    args = [sys.executable, "-m", "venv", str(vdir)]
    if (vdir / "pyvenv.cfg").exists():             # 壞掉的舊環境 → 重建
        args.insert(3, "--clear")
    if subprocess.call(args) != 0 or not venv_python(vdir).exists():
        raise SetupError("建立 Python 環境失敗。", "把上面的錯誤訊息截圖傳給組長。")


# ── 安裝套件 ─────────────────────────────────────────────
def requirement_files(path=None, seen=None, active=None):
    """Resolve local -r includes, so changes to core requirements also invalidate setup."""
    path = Path(REQ if path is None else path).resolve()
    seen = set() if seen is None else seen
    active = set() if active is None else active
    if path in active:
        raise SetupError(f"套件清單有循環引用：{path.name}")
    if path in seen:
        return []
    if not path.is_file():
        raise SetupError(f"找不到套件清單 {path.name}，專案檔案不完整。", "請重新下載完整專案。")
    active.add(path)
    files = [path]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        include = re.match(r"^(?:-r\s*|--requirement(?:\s+|=))(.+)$", line)
        if include:
            child = include[1].strip().strip("\"'")
            files.extend(requirement_files(path.parent / child, seen, active))
    active.remove(path)
    seen.add(path)
    return files


def req_fingerprint(torch_index_url=None):
    digest = hashlib.sha256()
    digest.update(json.dumps([SETUP_SCHEMA, KIT, torch_index_url]).encode())
    for path in requirement_files():
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def req_names():
    """The selected requirements and all included requirements, normalized by pip name."""
    names = set()
    for path in requirement_files():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-"):
                name = re.split(r"[<>=!~;\[\s]", line, 1)[0].lower()
                names.add(re.sub(r"[-_.]+", "-", name))
    return names


def stamp_path():
    return Path(sys.prefix) / STAMP_NAME


def already_installed(torch_index_url=None):
    s = stamp_path()
    return s.exists() and s.read_text(encoding="ascii").strip() == req_fingerprint(torch_index_url)


def install_packages(torch_index_url=None):
    names = req_names()  # Validate the complete include chain before invoking pip.
    say(f"\n{BAR}\n  第一次設定：下載並安裝套件\n{BAR}")
    say(f"安裝清單：{REQ.name}（{'純收集版' if KIT else '完整主專案'}）")
    say("、".join(sorted(names)))
    if "transformers" in names:
        say("本機語言模型權重會在首次使用語義修正時另外下載；此步先安裝程式套件。")
    say("畫面會一直跑文字是正常的，請不要關掉視窗。\n")
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    subprocess.call(pip + ["install", "--upgrade", "pip", "-q"])   # 舊 pip 較慢且易解析失敗；失敗不影響
    if torch_index_url and "torch" in names:
        if subprocess.call(pip + ["install", "--upgrade", "--force-reinstall", "--no-deps",
                                  "torch", "--index-url", torch_index_url]) != 0:
            raise SetupError("指定版本的 PyTorch 安裝失敗。", "請核對 PyTorch 官方安裝頁提供的 CUDA 索引網址與顯示卡驅動。")
    if subprocess.call(pip + ["install", "-r", str(REQ)]) != 0:
        raise SetupError(
            "套件安裝失敗。",
            "常見原因與解法：\n"
            "    - 網路中斷：重新雙擊「開始.bat」會接著裝\n"
            "    - 學校／公司網路擋下載：改用手機熱點試試\n"
            "    - 硬碟空間不足：至少要留 3 GB\n"
            "    仍失敗的話，把上面的錯誤訊息截圖傳給組長。")


SMOKE = r"""
import importlib, json, sys
from importlib.metadata import version
sys.path.insert(0, ".")
packages = json.loads(sys.argv[1])
for package, module in packages.items():
    importlib.import_module(module)
    print(package + " " + version(package), flush=True)
if "transformers" in packages:
    from transformers import AutoModelForCausalLM, AutoTokenizer
if "fastapi" in packages:
    from fastapi import FastAPI
    from pydantic import BaseModel
if "google-genai" in packages:
    from google import genai
import numpy
import mediapipe as mp
if not hasattr(mp, "solutions"):
    raise SystemExit("MEDIAPIPE_NO_SOLUTIONS " + getattr(mp, "__version__", "?"))
from src.features import MP_HANDS_KWARGS
img = numpy.zeros((240, 320, 3), numpy.uint8)
with mp.solutions.hands.Hands(**MP_HANDS_KWARGS) as h:
    h.process(img)
if "torch" in packages:
    import torch
    gpu = torch.cuda.is_available()
    print("CUDA_AVAILABLE=" + str(gpu), flush=True)
    if gpu:
        # Validate real CUDA execution, not only the presence of an NVIDIA driver.
        probe = torch.ones(1, device="cuda") + 1
        torch.cuda.synchronize()
        print("GPU=" + torch.cuda.get_device_name(0), flush=True)
print("ALL_DEPENDENCIES_OK", flush=True)
"""


def diagnose(err, prefix):
    """把自我檢查的錯誤翻成使用者看得懂的原因與解法。"""
    if any(k in err for k in ("DLL load failed", "WinError 126", "c10.dll")):
        return SetupError(
            "Windows 缺少執行元件（Microsoft Visual C++ 可轉散發套件）。",
            f"下載安裝後，重新雙擊「開始.bat」：{VCREDIST_URL}\n"
            "    或在命令提示字元執行：winget install Microsoft.VCRedist.2015+.x64")
    if "MEDIAPIPE_NO_SOLUTIONS" in err:
        return SetupError("裝到的 mediapipe 版本太新，缺少本專案需要的功能。",
                          "requirements-core.txt 的 mediapipe 版本限制可能被改掉了，請通知組長。")
    if not str(prefix).isascii():
        return SetupError("Python 環境的路徑含有中文，mediapipe 讀不到模型檔。",
                          f"刪除 {prefix} 後，把專案搬到純英文路徑（例如 C:\\CYUT_Project）再重新雙擊「開始.bat」。")
    return SetupError("自我檢查失敗。", "把上面的錯誤訊息截圖傳給組長。")


def smoke_test(torch_index_url=None):
    say("\n自我檢查：實際建立 MediaPipe 手部偵測器...")
    names = req_names()
    unknown = names - set(PACKAGE_MODULES)
    if unknown:
        raise SetupError("自我檢查尚未設定這些套件的匯入名稱：" + "、".join(sorted(unknown)))
    packages = {name: PACKAGE_MODULES[name] for name in sorted(names)}
    r = subprocess.run([sys.executable, "-c", SMOKE, json.dumps(packages)], capture_output=True,
                       text=True, errors="replace", cwd=str(ROOT))
    if r.returncode == 0:
        if (torch_index_url and re.search(r"/whl/cu\d+", torch_index_url)
                and "CUDA_AVAILABLE=True" not in r.stdout.splitlines()):
            raise SetupError("已指定 CUDA 版 PyTorch，但 GPU 計算檢查未通過。",
                             "請確認有 NVIDIA 顯卡、相容驅動與正確的官方 CUDA 索引；可先執行 nvidia-smi 檢查驅動。")
        check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True,
                               text=True, errors="replace")
        if check.returncode != 0:
            raise SetupError("套件相依性檢查失敗。", (check.stdout + check.stderr).strip())
        say("  ✅ 完整套件匯入、MediaPipe 與相依性檢查通過。")
        for line in r.stdout.splitlines():
            if line.startswith("CUDA_AVAILABLE="):
                if line.endswith("True"):
                    say("  ✅ CUDA GPU 計算測試通過。")
                else:
                    say("  裝置：CPU；若要使用 NVIDIA GPU，請用 --torch-index-url 指定官方 CUDA 版 PyTorch。")
            elif line.startswith("GPU="):
                say("  " + line)
        return
    err = (r.stderr or "") + (r.stdout or "")
    say("\n".join(err.strip().splitlines()[-8:]))
    raise diagnose(err, sys.prefix)


# ── 資料夾檢查 ───────────────────────────────────────────
def check_dataset(data_dir=None, labels=None):
    """用「Download ZIP」下載、再用 Windows 內建解壓縮，中文資料夾名可能變亂碼，
    訓練就會找不到資料。回傳要顯示的警告（沒問題回傳空字串）。"""
    data_dir = Path(data_dir or ROOT / "dynamic_dataset")
    if not data_dir.is_dir():
        if KIT:
            return ""        # 純收集版本來就沒有，第一次收集時會自動建立
        return ("⚠️  找不到訓練資料夾 dynamic_dataset。\n"
                "    要訓練的話，請確認是用 git clone 下載完整專案（收集資料時會自動建立）。")
    if labels is None:
        try:
            sys.path.insert(0, str(ROOT))
            from src.vocab import get_all_labels
            labels = get_all_labels()
        except Exception:
            return ""
    labels = set(labels)
    folders = [d.name for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    unknown = [f for f in folders if f not in labels]
    if folders and len(unknown) > len(folders) / 2:
        return ("⚠️  資料夾名稱和詞彙表對不上（例如：" + "、".join(unknown[:3]) + "）\n"
                "    多半是用「Download ZIP」下載、再用 Windows 內建解壓縮，中文檔名變成亂碼。\n"
                "    請改用 git clone 或 GitHub Desktop 下載專案，否則訓練會找不到資料。")
    return ""


# ── 主流程 ───────────────────────────────────────────────
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-env", action="store_true", help="安裝到目前啟用的 Conda／Python 環境")
    parser.add_argument("--check-only", action="store_true", help="只檢查目前環境，不安裝套件或建立環境")
    parser.add_argument("--no-menu", action="store_true", help="設定完成後離開，不開啟操作選單")
    parser.add_argument("--torch-index-url", help="PyTorch 官方 CUDA wheel 索引，例如由官方安裝選擇器取得")
    args = parser.parse_args(argv)
    if args.torch_index_url and not re.fullmatch(r"https://download\.pytorch\.org/whl/[A-Za-z0-9_./-]+", args.torch_index_url):
        parser.error("torch-index-url 請使用 PyTorch 官方 https://download.pytorch.org/whl/ 索引")
    try:
        check_python()
        requirement_files()
        if args.check_only:
            smoke_test(args.torch_index_url)
            return 0
        vdir = Path(sys.prefix) if args.current_env else pick_venv_dir(venv_candidates())

        if not in_venv(vdir):
            if not venv_works(venv_python(vdir)):
                create_venv(vdir)
            # 交給專用環境裡的 Python 接手，之後裝的套件都會在那裡
            return subprocess.call([str(venv_python(vdir)), str(Path(__file__).resolve()),
                                    *(sys.argv[1:] if argv is None else argv)])

        # ── 以下在專用環境內執行 ──
        ready = already_installed(args.torch_index_url)
        if ready:
            try:
                smoke_test(args.torch_index_url)
            except SetupError:
                say("\n安裝紀錄存在，但環境檢查未通過，重新補裝套件。")
                ready = False
        if not ready:
            stamp_path().unlink(missing_ok=True)
            install_packages(args.torch_index_url)
            smoke_test(args.torch_index_url)
            stamp_path().write_text(req_fingerprint(args.torch_index_url), encoding="ascii")
        say(f"\n✅ 環境設定完成（位置：{vdir}）。")

        warn = check_dataset()
        if warn:
            say("\n" + "!" * 58 + "\n" + warn + "\n" + "!" * 58)
    except SetupError as e:
        say(f"\n❌ {e}")
        if e.hint:
            say(f"\n👉 {e.hint}")
        return 1
    except KeyboardInterrupt:
        say("\n已中斷。下次重新雙擊「開始.bat」會從中斷的地方繼續。")
        return 1

    if args.no_menu:
        return 0
    return subprocess.call([sys.executable, str(ROOT / "02.start.py")])


if __name__ == "__main__":
    sys.exit(main())
