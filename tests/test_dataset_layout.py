import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import trainer


class DatasetLayoutTests(unittest.TestCase):
    def test_classifying_samples_preserves_arrays_order_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            word = root / 'word'
            word.mkdir()
            names = ['20261024_211311_0.npy', '20261024_211311_1.npy', '10.npy',
                     'corrected_1781417688.npy']
            for i, name in enumerate(names):
                np.save(word / name, np.full((30, 126), i + 1, dtype=np.float32))
            with patch.object(trainer, 'DATA_DIR', tmp), patch.object(
                    trainer, 'get_all_labels', return_value=['word']):
                before = trainer.load_dataset(clean_tracks=False)
                (word / 'C').mkdir()
                for name in names:
                    (word / name).rename(word / 'C' / name)
                after = trainer.load_dataset(clean_tracks=False)
            for a, b in zip(before[:3], after[:3]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(before[3], after[3])
            self.assertEqual(len(trainer.sample_files(word)), 4)

    def test_signer_groups_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for word in ('one', 'two'):
                for group in ('A', 'B', 'C'):
                    folder = Path(tmp) / word / group
                    folder.mkdir(parents=True)
                    np.save(folder / '0.npy', np.ones((30, 126), dtype=np.float32))
            with patch.object(trainer, 'DATA_DIR', tmp), patch.object(
                    trainer, 'get_all_labels', return_value=['one', 'two']):
                X, y, groups, classes = trainer.load_dataset(group_by='folder')
            splits = trainer.validation_splits(X, y, groups, cv_mode='folder')
            self.assertEqual(len(splits), 3)
            self.assertEqual(set(groups), {'A', 'B', 'C'})
            np.testing.assert_array_equal(np.sort(np.concatenate([va for _, va in splits])), np.arange(6))
            for tr, va in splits:
                self.assertFalse(set(groups[tr]) & set(groups[va]))
                self.assertEqual(len(set(groups[va])), 1)
                self.assertEqual(set(y[tr]), set(y[va]))

    def test_missing_signer_and_missing_training_class_are_rejected(self):
        X = np.zeros((3, 30, 126), dtype=np.float32)
        with self.assertRaises(ValueError):
            trainer.validation_splits(X, np.array([0, 0, 1]), np.array(['A', 'B', 'B']), cv_mode='folder')
        with self.assertRaises(ValueError):
            trainer.validation_splits(X, np.array([0, 0, 1]), np.array(['A', 'B', 'C']), cv_mode='folder')


if __name__ == '__main__':
    unittest.main()
