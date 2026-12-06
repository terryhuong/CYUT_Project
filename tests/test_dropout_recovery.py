import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.entrypoints import load_entrypoint

recovery = load_entrypoint('dropout_recovery', '24.resume_dropout.py')


class DropoutRecoveryTests(unittest.TestCase):
    def config(self, root):
        config = {'values': [0, .1, .2, .3, .5], 'seeds': [10],
                  'context': {'code_sha256': recovery.code_fingerprints()},
                  'training': {'epochs': 30, 'folds': 5, 'cv_mode': 'session', 'batch_size': 32,
                               'train_views': 2, 'contrastive_weight': .1, 'contrastive_temperature': .1,
                               'arch': 'convlstm', 'min_samples': 0, 'no_velocity': False}}
        (root / 'search_config.json').write_text(json.dumps(config), encoding='utf-8')

    def test_recovers_only_after_verified_progress_then_produces_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.config(root)
            initial = [(0, 10), (.1, 10), (.2, 10)]
            ready = list(initial)

            def run(cmd, **kwargs):
                self.assertIn('--resume', cmd)
                if len(ready) == 3:
                    ready.append((.3, 10))
                    return SimpleNamespace(returncode=2)
                ready.append((.5, 10))
                (root / 'summary.md').write_text('summary', encoding='utf-8')
                return SimpleNamespace(returncode=0)

            with patch.object(recovery, 'completed', side_effect=lambda *_: list(ready)), \
                    patch.object(recovery.subprocess, 'run', side_effect=run) as runner, \
                    contextlib.redirect_stdout(io.StringIO()):
                recovery.main(['--out-dir', str(root)])
                self.assertEqual(runner.call_count, 2)

    def test_no_progress_error_is_not_retried_and_status_never_trains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.config(root)
            with patch.object(recovery, 'completed', return_value=[]), \
                    patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=2)) as runner, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                recovery.main(['--out-dir', str(root), '--status'])
                runner.assert_not_called()
                with self.assertRaises(SystemExit):
                    recovery.main(['--out-dir', str(root)])
                self.assertEqual(runner.call_count, 1)

    def test_completed_requires_all_artifacts_and_valid_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {'values': [.3], 'seeds': [10]}
            path = recovery.result_path(root, .3, 10)
            path.parent.mkdir(parents=True)
            path.write_text('{}', encoding='utf-8')
            path.with_name('cv_oof.npz').write_bytes(b'dummy')
            with patch.object(recovery, 'load_results', return_value=('summary', 'arrays')), \
                    patch.object(recovery, 'check_result') as check:
                self.assertEqual(recovery.completed(root, config), [])
                path.with_name('cv_report.txt').write_text('report', encoding='utf-8')
                self.assertEqual(recovery.completed(root, config), [(.3, 10)])
                check.assert_called_once()
                check.side_effect = ValueError('Invalid result')
                with self.assertRaises(ValueError):
                    recovery.completed(root, config)
