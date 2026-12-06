"""用小型合成資料跑通 CLI→分組 CV→模型存檔→配對比較，不使用真實訓練素材。"""
import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tests.entrypoints import load_entrypoint
from src import trainer
from src.experiment import comparison_report, load_results
from src.model import build_model

train_model = load_entrypoint("train_model", "21.train_model.py")
compare_experiments = load_entrypoint("compare_experiments", "22.compare_experiments.py")


class TrainingExperimentTests(unittest.TestCase):
    def test_baseline_and_supcon_complete_matching_experiments(self):
        raw = np.random.default_rng(12).normal(size=(12, 30, 126)).astype(np.float32)
        y = np.tile([0, 0, 1, 1], 3)
        groups = np.repeat(["A", "B", "C"], 4)
        classes = ["你好", "好"]
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as tmp:
            for name, weight in (("baseline", "0"), ("supcon", "0.1")):
                out = Path(tmp) / (name + ".pkl")
                argv = ["21.train_model.py", "--epochs", "1", "--folds", "2", "--ensemble", "1",
                        "--cv-mode", "signer", "--batch-size", "4", "--train-views", "2", "--cv-checkpoint", "last",
                        "--contrastive-weight", weight, "--dropout", "0.2", "--out", str(out)]
                with patch("sys.argv", argv), patch.object(train_model, "load_dataset",
                        return_value=(raw, y, groups, classes)), patch.object(trainer, "DEVICE",
                        torch.device("cpu")), patch.object(trainer, "motion_thresholds",
                        return_value={c: 0.003 for c in classes}), contextlib.redirect_stdout(io.StringIO()):
                    train_model.main()
                self.assertTrue(out.with_name(name + "_report.txt").exists())
                with out.open("rb") as f:
                    model_payload = pickle.load(f)
                self.assertEqual(model_payload['dropout'], .2)
                self.assertEqual(model_payload['training_protocol']['dropout'], .2)
                model = build_model(model_payload["arch"], model_payload["feat_dim"], len(classes),
                                    dropout=model_payload['dropout'])
                model.load_state_dict(model_payload["model_state"], strict=True)
                self.assertEqual(model_payload["training_method"]["contrastive_weight"], float(weight))
            baseline = load_results(Path(tmp) / "baseline_metrics.json")
            candidate = load_results(Path(tmp) / "supcon_metrics.json")
            self.assertEqual(baseline[0]['protocol']['cv_mode'], 'signer')
            self.assertEqual(baseline[0]['protocol']['folds'], 3)
            self.assertEqual(baseline[0]['protocol']['fold_groups'], {'1': ['A'], '2': ['B'], '3': ['C']})
            report, rows = comparison_report(baseline, candidate)
            self.assertIn("各折結果", report)
            self.assertEqual(len(rows), 2)
            report_path = Path(tmp) / "comparison.md"
            argv = ["22.compare_experiments.py", str(Path(tmp) / "baseline_metrics.json"),
                    str(Path(tmp) / "supcon_metrics.json"), "--out", str(report_path)]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                compare_experiments.main()
            self.assertIn("各折結果", report_path.read_text(encoding="utf-8"))
            self.assertIn("你好", report_path.with_name("comparison_per_class.csv").read_text(encoding="utf-8-sig"))
            # 一組錄製不能同時落在兩個驗證折；每筆只驗證一次。
            for group in np.unique(groups):
                self.assertEqual(len(np.unique(baseline[1]["fold"][groups == group])), 1)

    def test_cli_rejects_unsafe_output_and_missing_views_before_loading_data(self):
        for argv in (
            ["21.train_model.py", "--contrastive-weight", "0.1"],
            ["21.train_model.py", "--contrastive-weight", "0.1", "--train-views", "2"],
            ["21.train_model.py", "--contrastive-weight", "nan"],
        ):
            with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(train_model, "load_dataset") as loader:
                with self.assertRaises(SystemExit) as e:
                    train_model.main()
                self.assertEqual(e.exception.code, 2)
                loader.assert_not_called()

    def test_check_only_checks_signer_folds_without_training(self):
        raw = np.ones((6, 30, 126), dtype=np.float32)
        y = np.tile([0, 1], 3)
        groups = np.repeat(['A', 'B', 'C'], 2)
        with patch('sys.argv', ['21.train_model.py', '--check-only', '--cv-mode', 'signer']), \
                patch.object(train_model, 'load_dataset', return_value=(raw, y, groups, ['one', 'two'])) as loader, \
                patch.object(trainer, 'ensemble_member') as train, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            train_model.main()
        train.assert_not_called()
        self.assertEqual(loader.call_args.kwargs['group_by'], 'folder')
        self.assertIn('3/3', output.getvalue())

    def test_signer_rejects_best_checkpoint(self):
        with patch('sys.argv', ['21.train_model.py', '--cv-mode', 'signer', '--cv-checkpoint', 'best']), \
                patch.object(train_model, 'load_dataset') as loader, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                train_model.main()
        loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
