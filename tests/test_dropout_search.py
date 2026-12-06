import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src import trainer, dropout_search
from src.experiment import load_results, validate_comparison, comparison_report
from src.model import build_model
from src.runtime_model import MODEL_PATH
from tests.entrypoints import load_entrypoint

train = load_entrypoint('train_model', '21.train_model.py')


class DropoutSearchTests(unittest.TestCase):
    def test_shared_dropout_locations_and_old_state_keys(self):
        for arch in ('lstm', 'convlstm'):
            base = build_model(arch, 126, 2, hidden=8)
            for p in (0, .1, .5):
                model = build_model(arch, 126, 2, hidden=8, dropout=p)
                self.assertEqual(set(model.state_dict()), set(base.state_dict()))
                locations = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
                self.assertEqual(locations, [p, p])
                lstm = next(m for m in model.modules() if isinstance(m, nn.LSTM))
                self.assertEqual(lstm.dropout, p)
        for p in (-.1, 1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                build_model('convlstm', 126, 2, dropout=p)

    def test_invalid_grid_and_dry_run_never_train_or_write(self):
        for argv in (['--values', '.1'], ['--values', '.3', '.3'], ['--values', '.3', 'nan'],
                     ['--values', '.3', '1'], ['--seeds', '-1']):
            with patch.object(dropout_search, 'prepare_context') as prepare, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    dropout_search.main(argv)
                prepare.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp, patch.object(dropout_search, 'prepare_context') as prepare, \
                patch.object(dropout_search.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()) as output:
            dest = Path(tmp) / 'search'
            dropout_search.main(['--dry-run', '--out-dir', str(dest)])
            self.assertFalse(dest.exists())
            prepare.assert_not_called()
            run.assert_not_called()
            self.assertIn('--cv-only', output.getvalue())

    def test_small_grid_cv_only_resume_and_controlled_comparison(self):
        X = np.random.default_rng(1).normal(size=(12, 30, 126)).astype(np.float32)
        y = np.tile([0, 1], 6)
        groups = np.repeat(['a', 'b', 'c', 'd', 'e', 'f'], 2)
        data = (X, y, groups, ['one', 'two'])
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

        def run_job(cmd, **kwargs):
            with patch('sys.argv', cmd[4:]):
                train.main()

        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer, 'DEVICE', torch.device('cpu')), \
                patch.object(trainer, 'load_dataset', return_value=data), \
                patch.object(train, 'load_dataset', return_value=data), \
                patch.object(trainer, 'train_full', side_effect=AssertionError('CV-only must not train full model')), \
                patch.object(trainer, 'motion_thresholds', side_effect=AssertionError('CV-only must not scan thresholds')), \
                contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / 'search'
            argv = ['--values', '0', '.3', '--seeds', '0', '10', '--epochs', '1',
                    '--folds', '2', '--batch-size', '8', '--arch', 'lstm', '--out-dir', str(out)]
            with patch.object(dropout_search.subprocess, 'run', side_effect=run_job) as runner:
                dropout_search.main(argv)
                self.assertEqual(runner.call_count, 4)
            self.assertFalse(list(out.rglob('*.pkl')))
            self.assertEqual(len(list(out.rglob('cv_metrics.json'))), 4)
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(len(summary['runs']), 4)
            self.assertEqual(len(summary['ranking']), 2)
            for name in ('runs.csv', 'folds.csv', 'per_class.csv', 'ranking.csv', 'summary.md'):
                self.assertTrue((out / name).is_file())
            baseline = load_results(dropout_search.result_path(out, .3, 0))
            candidate = load_results(dropout_search.result_path(out, 0, 0))
            with self.assertRaises(ValueError):
                validate_comparison(baseline, candidate)
            report, _ = comparison_report(baseline, candidate, allow_difference='dropout')
            self.assertIn('Dropout', report)
            for key, value in [('epochs', 2), ('dataset_sha256', 'wrong'), ('code_sha256', {})]:
                wrong = copy.deepcopy(candidate)
                wrong[0]['protocol'][key] = value
                with self.assertRaises(ValueError):
                    validate_comparison(baseline, wrong, 'dropout')
            wrong = copy.deepcopy(candidate)
            wrong[0]['method']['contrastive_weight'] = 0
            with self.assertRaises(ValueError):
                validate_comparison(baseline, wrong, 'dropout')
            with patch.object(dropout_search.subprocess, 'run') as runner:
                dropout_search.main(argv + ['--resume'])
                runner.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    dropout_search.main(argv)  # refuse accidental overwrite
                with self.assertRaises(SystemExit):
                    dropout_search.main(argv + ['--resume', '--epochs', '2'])

    def test_cli_rejects_invalid_dropout_and_conflicting_modes(self):
        for argv in (['--dropout', 'nan'], ['--dropout', '1'], ['--quick', '--cv-only'],
                     ['--cv-only'], ['--out', str(MODEL_PATH)]):
            with patch('sys.argv', ['21.train_model.py'] + argv), \
                    patch.object(train, 'load_dataset') as loader, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train.main()
                loader.assert_not_called()
