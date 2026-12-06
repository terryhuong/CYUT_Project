import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import trainer, low_recall
from src.dataset import recording_group


class SampleNumberingTests(unittest.TestCase):
    def test_renumbering_preserves_original_legacy_blocks_and_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'word' / 'A'
            folder.mkdir(parents=True)
            names = ['0.npy', '1.npy', '9.npy', '10.npy', '19.npy', '20.npy',
                     '20261205_120000_30.npy', '20261205_120000_40.npy']
            for i, name in enumerate(names):
                np.save(folder / name, np.full((30, 126), i + 1, np.float32))
            with patch.object(trainer, 'DATA_DIR', str(root)), \
                    patch.object(trainer, 'get_all_labels', return_value=['word']):
                before = trainer.load_dataset(clean_tracks=False)
                for i, name in enumerate(names):
                    stem = Path(name).stem
                    prefix = f'legacy_block{int(stem) // 10:04d}_' if stem.isdigit() else '20261205_120000_'
                    (folder / name).rename(folder / f'{prefix}{i}.npy')
                after = trainer.load_dataset(clean_tracks=False)
            def identity(data):
                return {float(raw[0, 0]): group for raw, group in zip(data[0], data[2])}
            self.assertEqual(identity(before), identity(after))
            with patch.object(low_recall, 'get_all_labels', return_value=['word']):
                rows = low_recall.dataset_rows(root, {'cv_mode': 'session', 'clean_tracks': False}, ['word'])
            np.testing.assert_array_equal(rows[0], after[0])
            np.testing.assert_array_equal(rows[2], after[2])

    def test_only_explicit_legacy_block_pattern_uses_stored_block(self):
        self.assertEqual(recording_group('word', 'legacy_block0004_0.npy'), 'word#legacy4')
        self.assertEqual(recording_group('word', 'legacy_block0004_100.npy'), 'word#legacy4')
        self.assertEqual(recording_group('word', '20261205_123456_100.npy'), 'word#20261205_123456')
        self.assertTrue(recording_group('word', 'legacy_blockbad_0.npy').startswith('legacy#'))


if __name__ == '__main__':
    unittest.main()
