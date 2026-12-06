import unittest
import tempfile
from pathlib import Path
import numpy as np

from src.confidence import summarize_thresholds, format_report, evaluate
from src.experiment import save_cv_results


class ConfidenceTests(unittest.TestCase):
    def test_saved_predictions_are_checked_and_reported_by_fold_and_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, npz = save_cv_results(
                Path(tmp) / "model.pkl", {"fold_groups": {"1": ["A"], "2": ["B"]}},
                {}, ["one", "two"], ["a", "b"], np.array([0, 1]),
                np.array([[0.6, 0.4], [0.2, 0.8]]), np.array([0, 1]),
                np.array([1, 2]), np.array([0, 1]), np.array([True, True]), {},
            )
            result = evaluate(path, [0.7, 0.5, 0.5])
            self.assertEqual(result["thresholds"], [0.5, 0.7])
            self.assertEqual(result["sample_count"], 2)
            self.assertEqual(result["folds"]["1"]["held_out_groups"], ["A"])
            self.assertEqual(result["per_class"]["one"][1]["rejected_correct"], 1)
            for thresholds in ([float("nan")], [-0.1], [1.1], []):
                with self.assertRaises(ValueError):
                    evaluate(path, thresholds)
            np.savez(npz, proba=np.array([[float("nan"), 0.4], [0.2, 0.8]]),
                     true=np.array([0, 1]), fold=np.array([1, 2]),
                     groups=np.array(["a", "b"]), classes=np.array(["one", "two"]),
                     evaluable=np.array([True, True]))
            with self.assertRaises(ValueError):
                evaluate(path)

    def test_threshold_counts_denominators_and_boundary(self):
        data = {"true": np.array([0, 1, 0, 1]),
                "proba": np.array([[0.5, 0.5], [0.6, 0.4], [0.8, 0.2], [0.3, 0.7]])}
        rows = summarize_thresholds(data, [0.5, 0.6, 0.7, 1.0], np.ones(4, bool))
        self.assertEqual([r["accepted"] for r in rows], [4, 3, 2, 0])
        self.assertEqual(rows[1]["accepted_correct"], 2)
        self.assertEqual(rows[1]["accepted_wrong"], 1)
        self.assertEqual(rows[1]["rejected_correct"], 1)
        self.assertAlmostEqual(rows[1]["accepted_accuracy"], 2 / 3)
        self.assertEqual(rows[1]["correct_output_rate"], 0.5)
        self.assertEqual(rows[1]["wrong_output_rate"], 0.25)
        self.assertIsNone(rows[-1]["accepted_accuracy"])
        self.assertEqual(rows[-1]["coverage"], 0)

    def test_empty_scope_has_undefined_rates(self):
        data = {"true": np.array([0]), "proba": np.array([[0.8, 0.2]])}
        row = summarize_thresholds(data, [0.5], np.array([False]))[0]
        self.assertEqual(row["total"], 0)
        self.assertIsNone(row["coverage"])
        self.assertIsNone(row["accepted_accuracy"])

    def test_empty_scope_renders_without_nan(self):
        data = {"true": np.array([0]), "proba": np.array([[0.8, 0.2]])}
        rows = summarize_thresholds(data, [1.0], np.array([False]))
        report = {"source_metrics": "example.json", "sample_count": 1,
                  "class_count": 2, "raw_accuracy": 1.0, "all": rows,
                  "evaluable": rows, "folds": {"1": {"held_out_groups": ["A"], "rows": rows}}}
        text = format_report(report)
        self.assertIn("—", text)
        self.assertIn("保留 A", text)
        self.assertNotIn("nan", text)


if __name__ == "__main__":
    unittest.main()
