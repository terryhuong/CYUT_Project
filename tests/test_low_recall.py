import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import low_recall
from src.experiment import dataset_fingerprint, save_cv_results


class LowRecallTests(unittest.TestCase):
    def test_gap_and_absent_hand_are_measured_separately(self):
        raw = np.zeros((30, 126), dtype=np.float32)
        raw[:, :63] = 1
        raw[10:14, :63] = 0
        stats = low_recall.signal_stats(raw)
        self.assertEqual(stats["longest_internal_gap"], 4)
        self.assertEqual(stats["right_present"], 0)
        self.assertAlmostEqual(stats["empty_frames"], 4 / 30)

    def test_reports_map_predictions_and_reject_changed_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "dataset"
            X, y, groups = [], [], []
            for i, word in enumerate(("one", "two")):
                for group in ("A", "B", "C"):
                    folder = data / word / group
                    folder.mkdir(parents=True)
                    raw = np.zeros((30, 126), dtype=np.float32)
                    raw[:, :63] = i + 1
                    np.save(folder / "0.npy", raw)
                    X.append(raw)
                    y.append(i)
                    groups.append(group)
            X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
            classes = ["one", "two"]
            protocol = {"cv_mode": "signer", "clean_tracks": False,
                        "dataset_sha256": dataset_fingerprint(X, y, groups, classes)}
            proba = np.array([[.8, .2], [.7, .3], [.2, .8], [.1, .9], [.4, .6], [.9, .1]])
            baseline, _ = save_cv_results(root / "ce.pkl", protocol, {}, classes, groups, y,
                                          proba, y, np.tile([1, 2, 3], 2), np.arange(6),
                                          np.array([True, True]), {})
            candidate, _ = save_cv_results(root / "supcon.pkl", protocol, {}, classes, groups, y,
                                           proba, y, np.tile([1, 2, 3], 2), np.arange(6),
                                           np.array([True, True]), {})
            with patch.object(low_recall, "get_all_labels", return_value=classes):
                lines, samples = low_recall.diagnose(baseline, candidate, data, root / "out",
                                                    words=classes)
                self.assertEqual(len(samples), 6)
                self.assertEqual(sum(s["CE_correct"] for s in samples), 4)
                self.assertTrue(all(s["identical_content_other_groups"] for s in samples))
                with (root / "out/word_groups.csv").open(encoding="utf-8-sig") as h:
                    rows = list(csv.DictReader(h))
                self.assertEqual(float(rows[0]["CE_recall"]), 2 / 3)
                self.assertEqual(rows[1]["group"], "A")
                self.assertEqual(rows[1]["samples"], "1")
                self.assertIn("dataset/one/C/0.npy", str(data / samples[2]["path"]).replace("\\", "/"))
                raw = np.load(data / "one/A/0.npy")
                raw[0, 0] += 1
                np.save(data / "one/A/0.npy", raw)
                with self.assertRaisesRegex(ValueError, "指紋"):
                    low_recall.diagnose(baseline, candidate, data, root / "changed", words=classes, require_match=True)
                self.assertFalse((root / "changed").exists())
                _, unmatched = low_recall.diagnose(baseline, candidate, data, root / "unmatched", words=classes)
                self.assertTrue(all(sample["CE_prediction"] == "" for sample in unmatched))
                self.assertIn("不同", (root / "unmatched/report.md").read_text(encoding="utf-8"))
                with (root / "unmatched/prediction_errors.csv").open(encoding="utf-8-sig") as h:
                    errors = list(csv.DictReader(h))
                self.assertTrue(all(row["matched_path"] == "" for row in errors))


if __name__ == "__main__":
    unittest.main()
