"""入口改名後，選單、訓練啟動器與產生的收集包仍使用正確路徑。"""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.entrypoints import load_entrypoint


class EntryPointPathTests(unittest.TestCase):
    def test_menu_dispatches_to_numbered_scripts(self):
        menu = load_entrypoint("start", "02.start.py")
        self.assertFalse(menu.KIT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/model.pkl").touch()
            with patch.object(menu, "ROOT", root), patch.object(menu, "ensure_packages", return_value=True), \
                    patch.object(menu, "ask_yes", return_value=True), \
                    patch.object(menu, "data_counts", return_value={"你好": 20, "好": 20}), \
                    patch.object(menu, "show_progress", return_value=(["你好"], {}, [])), \
                    patch("builtins.input", side_effect=["", "2"]), \
                    patch.object(menu.subprocess, "call", return_value=0) as call, \
                    contextlib.redirect_stdout(io.StringIO()):
                menu.do_collect()
                menu.do_train()
                menu.do_check()
                menu.do_test()
                menu.do_web(confirm=False)
            self.assertEqual([c.args[0][1] for c in call.call_args_list],
                             ["04.collect_data.py", "26.train_final.py", "10.check_dataset.py",
                              "30.test_model.py", "31.web.py"])

    def test_training_launcher_preserves_arguments(self):
        entry = load_entrypoint("start_training", "20.start_training.py")
        with patch.object(entry.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            entry.run_training(True, 2, 3, "other.pkl")
        command = run.call_args.args[0]
        self.assertEqual(Path(command[1]).name, "21.train_model.py")
        self.assertEqual(command[2:], ["--epochs", "2", "--folds", "3", "--cv-mode", "session", "--quick", "--out", "other.pkl"])

    def test_generated_kit_has_numbered_files_and_collect_only_mode(self):
        kit = load_entrypoint("make_collect_kit", "03.make_collect_kit.py")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "kit"
            archive = Path(tmp) / "kit.zip"
            with patch.object(kit, "OUT", out), patch.object(kit, "ZIP", archive), \
                    patch.object(kit, "git_version", return_value="test"), \
                    contextlib.redirect_stdout(io.StringIO()):
                kit.main()
            for name in ("01.setup_env.py", "02.start.py", "04.collect_data.py", "開始.bat"):
                self.assertTrue((out / name).is_file(), name)
            self.assertFalse((out / "21.train_model.py").exists())
            self.assertEqual(kit.check_self_contained(out), [])
            launcher = (out / "開始.bat").read_bytes()
            self.assertIn(b"%PY% 01.setup_env.py", launcher)
            self.assertIn(b"\r\n", launcher)
            self.assertNotIn(b"\r\r\n", launcher)
            # run_path 不呼叫 main，因此不安裝環境、不開攝影機。
            command = ("import runpy; "
                       "a=runpy.run_path('01.setup_env.py'); "
                       "b=runpy.run_path('02.start.py'); "
                       "print(a['KIT'], b['KIT'])")
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", command],
                                    cwd=out, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "True True")

    def test_source_fingerprints_use_numbered_training_entry(self):
        from src.experiment import code_fingerprints
        self.assertIn("21.train_model.py", code_fingerprints())


if __name__ == "__main__":
    unittest.main()
