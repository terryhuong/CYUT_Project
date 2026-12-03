"""確認比較是逐筆配對，且拒絕資料或協定不一致的報告。"""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.experiment import (comparison_report, dataset_fingerprint, load_results,
                            save_cv_results)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.classes = ["你好", "好"]
        self.y = np.array([0, 0, 1, 1])
        self.groups = np.array(["a", "b", "c", "d"])
        self.X = np.zeros((4, 30, 126), np.float32)
        self.protocol = {"dataset_sha256": dataset_fingerprint(self.X, self.y, self.groups, self.classes),
                         "epochs": 1, "cv_checkpoint": "last", "train_views": 2}
        self.order = np.array([2, 0, 3, 1])
        self.fold = np.array([1, 2, 1, 2])

    def save(self, name, proba, weight):
        path, _ = save_cv_results(Path(self.tmp.name) / (name + ".pkl"), self.protocol,
                                 {"contrastive_weight": weight}, self.classes, self.groups, self.y,
                                 np.asarray(proba)[self.order], self.y[self.order],
                                 self.fold[self.order], self.order, np.array([True, True]), {})
        return load_results(path)

    def test_saved_predictions_are_aligned_and_report_counts_gains_and_losses(self):
        baseline = self.save("base", [[.8, .2], [.3, .7], [.2, .8], [.6, .4]], 0)
        candidate = self.save("supcon", [[.9, .1], [.8, .2], [.7, .3], [.1, .9]], .1)
        np.testing.assert_array_equal(baseline[1]["true"], self.y)
        report, rows = comparison_report(baseline, candidate)
        self.assertIn("原本錯、現在對：2 筆；原本對、現在錯：1 筆", report)
        self.assertIn("+25.00", report)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["樣本數"], 2)

    def test_changed_data_and_changed_folds_are_rejected(self):
        baseline = self.save("base", [[.8, .2]] * 4, 0)
        candidate = self.save("candidate", [[.8, .2]] * 4, .1)
        changed = copy.deepcopy(candidate)
        changed[0]["protocol"]["dataset_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "dataset_sha256"):
            comparison_report(baseline, changed)
        changed = copy.deepcopy(candidate)
        changed[1]["fold"][0] += 1
        with self.assertRaisesRegex(ValueError, "fold"):
            comparison_report(baseline, changed)

    def test_fingerprint_changes_for_data_content_and_grouping(self):
        original = dataset_fingerprint(self.X, self.y, self.groups, self.classes)
        modified = self.X.copy()
        modified[0, 0, 0] = .1
        self.assertNotEqual(original, dataset_fingerprint(modified, self.y, self.groups, self.classes))
        self.assertNotEqual(original, dataset_fingerprint(self.X, self.y, self.groups[::-1], self.classes))

    def test_zero_accepted_samples_are_reported_without_nan(self):
        baseline = self.save("base", [[.5, .5]] * 4, 0)
        candidate = self.save("candidate", [[.5, .5]] * 4, .1)
        report, _ = comparison_report(baseline, candidate, threshold=1)
        self.assertIn("無接受樣本", report)
        with self.assertRaises(ValueError):
            comparison_report(baseline, candidate, threshold=float("nan"))


if __name__ == "__main__":
    unittest.main()
