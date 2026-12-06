import contextlib
import copy
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import trainer
from src.deployment import activate, networks
from src.experiment import load_results, validate_comparison
from src.features import augment_sequence
from tests.entrypoints import load_entrypoint

train = load_entrypoint('final_training', '21.train_model.py')
final = load_entrypoint('final_recipe', '26.train_final.py')


class FinalPipelineTests(unittest.TestCase):
    def test_augment_parameters_preserve_rng_absent_hand_and_original(self):
        raw = np.random.default_rng(42).normal(size=(30, 126)).astype(np.float32)
        raw[:, :63] = 0
        original = raw.copy()
        enabled, disabled = np.random.default_rng(8), np.random.default_rng(8)
        for _ in range(30):
            a = augment_sequence(raw, enabled, hand_dropout=True, noise_std=.004, rotation_max_rad=.1)
            b = augment_sequence(raw, disabled, hand_dropout=False, noise_std=.004, rotation_max_rad=.1)
            self.assertEqual(enabled.bit_generator.state, disabled.bit_generator.state)
            self.assertTrue(np.all(a[:, :63] == 0))
            self.assertTrue(np.all(b[:, :63] == 0))
            self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(raw, original)
        for kwargs in ({'noise_std': -1}, {'noise_std': float('nan')},
                       {'rotation_max_rad': 4}, {'hand_dropout': 'false'}):
            with self.assertRaises(ValueError):
                augment_sequence(raw, np.random.default_rng(0), **kwargs)

    def test_mixed_cv_full_model_and_activation(self):
        X = np.random.default_rng(3).normal(size=(12, 30, 126)).astype(np.float32)
        y = np.tile([0, 1], 6)
        groups = np.repeat(['a', 'b', 'c', 'd', 'e', 'f'], 2)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'mixed.pkl'
            argv = ['21.train_model.py', '--epochs', '1', '--folds', '5', '--ensemble', '3',
                    '--member-dropouts', '.2', '.2', '.3', '--member-seeds', '0', '10', '20',
                    '--sequential', '--batch-size', '4', '--train-views', '2',
                    '--contrastive-weight', '.1', '--noise-std', '.004',
                    '--rotation-max-rad', '.1', '--no-hand-dropout', '--out', str(out)]
            with patch('sys.argv', argv), patch.object(train, 'load_dataset',
                    return_value=(X, y, groups, ['one', 'two'])), \
                    patch.object(trainer, 'DEVICE', torch.device('cpu')), \
                    patch.object(trainer, 'motion_thresholds', return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                train.main()
            result = load_results(out.with_name('mixed_metrics.json'))
            validate_comparison(result, result)
            payload = pickle.loads(out.read_bytes())
            self.assertEqual(payload['training_protocol']['cv_mode'], 'session')
            self.assertEqual(payload['training_protocol']['seeds'], [0, 10, 20])
            self.assertEqual(payload['augmentation'], dict(hand_dropout=False, noise_std=.004, rotation_max_rad=.1))
            nets = networks(payload)
            self.assertEqual(len(nets), 3)
            for net, p in zip(nets, [.2, .2, .3]):
                self.assertFalse(net.training)
                self.assertTrue(all(m.p == p for m in net.modules() if isinstance(m, torch.nn.Dropout)))
            arrays = result[1]
            keep = arrays['evaluable']
            expected = trainer.calibrate_conf_thresh(arrays['proba'][keep], arrays['true'][keep])[0]
            self.assertAlmostEqual(payload['conf_thresh'], expected)
            config = dict(epochs=1, folds=5, cv_mode='session', batch_size=4,
                          train_views=2, hand_dropout=False, noise_std=.004, rotation_max_rad=.1,
                          seeds=[0, 10, 20], dropouts=[.2, .2, .3],
                          contrastive_weight=.1, contrastive_temperature=.1)
            # Match the filename contract used by the real final entry point.
            for suffix in ('.pkl', '_metrics.json', '_oof.npz', '_report.txt'):
                source = Path(tmp) / ('mixed' + suffix)
                (Path(tmp) / ('final' + suffix)).write_bytes(source.read_bytes())
            # The metrics JSON refers to the matching prediction file by basename.
            meta_path = Path(tmp) / 'final_metrics.json'
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['predictions_file'] = 'final_oof.npz'
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            (Path(tmp) / 'recipe.json').write_text(json.dumps(config), encoding='utf-8')
            with patch.object(trainer, 'load_dataset', return_value=(X, y, groups, ['one', 'two'])):
                self.assertEqual(final.verify_run(Path(tmp), config)['members'], payload['members'])
            with patch.object(trainer, 'load_dataset', return_value=(X + 1, y, groups, ['one', 'two'])):
                with self.assertRaisesRegex(ValueError, '素材'):
                    final.verify_run(Path(tmp), config)
            manifest = activate(out, Path(tmp), 'synthetic test')
            self.assertEqual(manifest['model'], 'mixed.pkl')
            self.assertEqual(manifest['members'], payload['members'])
            active = (Path(tmp) / 'active_model.json').read_bytes()
            for mutation in ('cv_only', 'members', 'nan'):
                bad = copy.deepcopy(payload)
                if mutation == 'cv_only':
                    bad['training_protocol']['cv_only'] = True
                elif mutation == 'members':
                    bad['members'].pop()
                else:
                    next(iter(bad['model_states'][0].values())).fill_(float('nan'))
                invalid = Path(tmp) / 'invalid.pkl'
                invalid.write_bytes(pickle.dumps(bad))
                with self.assertRaises(ValueError):
                    activate(invalid, Path(tmp), 'invalid')
                self.assertEqual(active, (Path(tmp) / 'active_model.json').read_bytes())

    def test_recipe_dry_run_and_malformed_members_never_train(self):
        with patch.object(final.subprocess, 'run') as runner, contextlib.redirect_stdout(io.StringIO()) as output:
            final.main(['--dry-run'])
            runner.assert_not_called()
            self.assertIn('--member-dropouts 0.2 0.2 0.3', output.getvalue())
            self.assertIn('--member-seeds 0 10 20', output.getvalue())
            self.assertIn('--folds 5', output.getvalue())
        for flags in (['--member-dropouts', '.2'], ['--member-seeds', '0', '-1', '20'],
                      ['--member-dropouts', '.2', '.2', 'nan'], ['--noise-std', '-1']):
            with patch('sys.argv', ['21.train_model.py'] + flags), \
                    patch.object(train, 'load_dataset') as loader, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train.main()
                loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
