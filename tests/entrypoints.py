"""按檔案路徑載入有數字前綴的入口，供測試匯入使用。"""
import importlib.util
import sys
from pathlib import Path


def load_entrypoint(name, filename):
    path = Path(__file__).resolve().parent.parent / filename
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != path.resolve():
            raise ImportError(f"{name} 已從其他路徑載入")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"無法載入入口 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
