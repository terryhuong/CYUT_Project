"""Installer control-flow tests: no pip installs, environment creation or model downloads."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent


def load_setup(path=ROOT / '01.setup_env.py'):
    previous = Path.cwd()
    try:
        spec = importlib.util.spec_from_file_location('setup_under_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        os.chdir(previous)


class SetupEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.setup = load_setup()

    def test_main_installs_every_declared_runtime_dependency_and_tracks_core_changes(self):
        s = self.setup
        self.assertFalse(s.KIT)
        self.assertEqual(s.REQ.name, 'requirements.txt')
        expected = {'numpy', 'opencv-python', 'mediapipe', 'pillow', 'torch', 'scikit-learn',
                    'fastapi', 'uvicorn', 'gtts', 'python-dotenv', 'transformers',
                    'opencc-python-reimplemented', 'google-genai'}
        self.assertEqual(s.req_names(), expected)
        self.assertFalse(s.req_names() - set(s.PACKAGE_MODULES))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full, core = root / 'requirements.txt', root / 'requirements-core.txt'
            full.write_text('-r requirements-core.txt\nfastapi>=0.110\n', encoding='utf-8')
            core.write_text('numpy>=1.26,<2\n', encoding='utf-8')
            with patch.object(s, 'REQ', full):
                before = s.req_fingerprint()
                core.write_text('numpy>=1.26.4,<2\n', encoding='utf-8')
                self.assertNotEqual(before, s.req_fingerprint())
                self.assertNotEqual(s.req_fingerprint(), s.req_fingerprint('https://download.pytorch.org/whl/cu128'))
                core.write_text('-r requirements.txt\n', encoding='utf-8')
                with self.assertRaises(s.SetupError):
                    s.req_names()
                core.unlink()
                with self.assertRaises(s.SetupError), patch.object(s.subprocess, 'call') as pip:
                    s.install_packages()
                pip.assert_not_called()

    def test_collection_bundle_does_not_pull_training_or_web_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(ROOT / '01.setup_env.py', root / '01.setup_env.py')
            (root / 'requirements-core.txt').write_text(
                'numpy>=1.26,<2\nopencv-python<4.12\nmediapipe<0.10.30\nPillow>=10\n', encoding='utf-8')
            s = load_setup(root / '01.setup_env.py')
            self.assertTrue(s.KIT)
            self.assertEqual(s.REQ.name, 'requirements-core.txt')
            self.assertEqual(s.req_names(), {'numpy', 'opencv-python', 'mediapipe', 'pillow'})
            with patch.object(s.subprocess, 'call', return_value=0) as pip, contextlib.redirect_stdout(io.StringIO()):
                s.install_packages()
            self.assertEqual(pip.call_args_list[-1].args[0][-2:], ['-r', str(s.REQ)])

    def test_smoke_checks_all_modules_cuda_and_dependency_consistency_without_weights(self):
        s = self.setup
        import_ok = subprocess.CompletedProcess([], 0, 'CUDA_AVAILABLE=False\nALL_DEPENDENCIES_OK\n', '')
        pip_ok = subprocess.CompletedProcess([], 0, 'No broken requirements found.', '')
        with patch.object(s.subprocess, 'run', side_effect=[import_ok, pip_ok]) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            s.smoke_test()
        first = run.call_args_list[0].args[0]
        self.assertEqual(set(json.loads(first[-1])), s.req_names())
        self.assertIn('AutoTokenizer', first[2])
        self.assertIn('torch.ones', first[2])
        self.assertNotIn('from_pretrained', first[2])
        self.assertEqual(run.call_args_list[1].args[0], [sys.executable, '-m', 'pip', 'check'])
        pip_bad = subprocess.CompletedProcess([], 1, 'dependency conflict', '')
        with patch.object(s.subprocess, 'run', side_effect=[import_ok, pip_bad]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(s.SetupError):
            s.smoke_test()
        missing = subprocess.CompletedProcess([], 1, '', "ModuleNotFoundError: No module named 'dotenv'")
        with patch.object(s.subprocess, 'run', return_value=missing) as run, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(s.SetupError):
            s.smoke_test()
        self.assertEqual(run.call_count, 1)
        with patch.object(s.subprocess, 'run', return_value=import_ok), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(s.SetupError):
            s.smoke_test('https://download.pytorch.org/whl/cu128')

    def test_gpu_index_installs_torch_before_full_requirements_and_stops_on_failure(self):
        s = self.setup
        url = 'https://download.pytorch.org/whl/cu128'
        with patch.object(s.subprocess, 'call', return_value=0) as pip, contextlib.redirect_stdout(io.StringIO()):
            s.install_packages(url)
        calls = [c.args[0] for c in pip.call_args_list]
        self.assertEqual(calls[1][-3:], ['torch', '--index-url', url])
        self.assertIn('--force-reinstall', calls[1])
        self.assertIn('--no-deps', calls[1])
        self.assertIn('--index-url', calls[1])
        self.assertEqual(calls[1][-1], url)
        self.assertEqual(calls[2][-2:], ['-r', str(s.REQ)])
        with patch.object(s.subprocess, 'call', side_effect=[0, 1]) as pip, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(s.SetupError):
            s.install_packages(url)
        self.assertEqual(pip.call_count, 2)

    def test_cached_missing_dependency_is_repaired_and_failed_repair_never_marks_success(self):
        s = self.setup
        with tempfile.TemporaryDirectory() as tmp:
            stamp = Path(tmp) / 'stamp.txt'
            stamp.write_text('old', encoding='ascii')
            with patch.object(s, 'stamp_path', return_value=stamp), \
                    patch.object(s, 'already_installed', return_value=True), \
                    patch.object(s, 'install_packages') as install, \
                    patch.object(s, 'smoke_test', side_effect=[s.SetupError('missing'), None]) as smoke, \
                    patch.object(s, 'check_dataset', return_value=''), \
                    patch.object(s, 'pick_venv_dir') as choose, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(s.main(['--current-env', '--no-menu']), 0)
            choose.assert_not_called()
            install.assert_called_once_with(None)
            self.assertEqual(smoke.call_count, 2)
            self.assertEqual(stamp.read_text(encoding='ascii'), s.req_fingerprint())
            with patch.object(s, 'stamp_path', return_value=stamp), \
                    patch.object(s, 'already_installed', return_value=True), \
                    patch.object(s, 'install_packages'), \
                    patch.object(s, 'smoke_test', side_effect=s.SetupError('still broken')), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(s.main(['--current-env', '--no-menu']), 1)
            self.assertFalse(stamp.exists())

    def test_check_only_never_installs_creates_or_writes_a_stamp(self):
        s = self.setup
        with patch.object(s, 'smoke_test'), patch.object(s, 'install_packages') as install, \
                patch.object(s, 'create_venv') as create, patch.object(s, 'pick_venv_dir') as choose, \
                patch.object(s, 'stamp_path') as stamp:
            self.assertEqual(s.main(['--check-only']), 0)
        for mock in (install, create, choose, stamp):
            mock.assert_not_called()
        with patch.object(s, 'smoke_test') as smoke, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                s.main(['--torch-index-url', 'https://untrusted.example/wheels'])
        smoke.assert_not_called()

    def test_new_venv_child_preserves_all_setup_options(self):
        s = self.setup
        args = ['--no-menu', '--torch-index-url', 'https://download.pytorch.org/whl/cu128']
        with patch.object(s, 'pick_venv_dir', return_value=Path('dedicated')), \
                patch.object(s, 'in_venv', return_value=False), patch.object(s, 'venv_works', return_value=False), \
                patch.object(s, 'create_venv') as create, patch.object(s.subprocess, 'call', return_value=0) as call:
            self.assertEqual(s.main(args), 0)
        create.assert_called_once_with(Path('dedicated'))
        self.assertEqual(call.call_args.args[0][-len(args):], args)


if __name__ == '__main__':
    unittest.main()
