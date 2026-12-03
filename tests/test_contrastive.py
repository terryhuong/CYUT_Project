"""對比損失的數值、梯度、雙視圖訓練與現役模型相容性。"""
import math
import pickle
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.contrastive import supervised_contrastive_loss
from src.model import GestureLSTM, build_model
from src import trainer


class ContrastiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_excludes_self_and_averages_all_same_class_positives(self):
        # 四個完全相同的向量，每個 anchor 的候選為另外三個，loss 應為 log(3)。
        features = torch.ones(2, 2, 3, requires_grad=True)
        loss = supervised_contrastive_loss(features, torch.zeros(2, dtype=torch.long))
        self.assertAlmostEqual(loss.item(), math.log(3), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_matching_class_features_have_lower_loss(self):
        features = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]],
                                 [[0., 1.], [0., 1.]], [[0., 1.], [0., 1.]]])
        good = supervised_contrastive_loss(features, torch.tensor([0, 0, 1, 1]))
        bad = supervised_contrastive_loss(features, torch.tensor([0, 1, 0, 1]))
        self.assertLess(good.item(), bad.item())

    def test_single_sample_classes_and_small_temperature_have_finite_gradients(self):
        torch.manual_seed(4)
        features = torch.randn(3, 2, 8, requires_grad=True)
        loss = supervised_contrastive_loss(features, torch.arange(3), temperature=0.01)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(features.grad.abs().sum().item(), 0)
        permutation = torch.tensor([2, 0, 1])
        changed_order = supervised_contrastive_loss(features.detach()[permutation],
                                                    torch.arange(3)[permutation], temperature=0.01)
        self.assertAlmostEqual(loss.item(), changed_order.item(), places=4)

    def test_rejects_invalid_views_and_temperature(self):
        for temperature in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                supervised_contrastive_loss(torch.ones(2, 2, 3), torch.arange(2), temperature)
        with self.assertRaises(ValueError):
            supervised_contrastive_loss(torch.ones(2, 1, 3), torch.arange(2))

    def test_two_views_keep_raw_data_and_validation_single_view(self):
        raw = np.random.default_rng(7).normal(size=(4, 30, 126)).astype(np.float32)
        before = raw.copy()
        train = trainer.GestureDataset(raw, np.array([0, 0, 1, 1]), augment=True,
                                       use_velocity=True, views=2, seed=2)
        value, label = train[0]
        self.assertEqual(tuple(value.shape), (2, 30, 252))
        self.assertEqual(label.item(), 0)
        self.assertFalse(torch.equal(value[0], value[1]))
        np.testing.assert_array_equal(raw, before)
        val = trainer.GestureDataset(raw, np.array([0, 0, 1, 1]), use_velocity=True)
        self.assertEqual(tuple(val[0][0].shape), (30, 252))

    def test_joint_training_updates_encoder_and_produces_inference_only_weights(self):
        torch.manual_seed(3)
        model = GestureLSTM(252, hidden=4, num_layers=1, num_classes=2, dropout=0)
        initial = model.lstm.weight_ih_l0.detach().clone()
        raw = np.random.default_rng(8).normal(size=(4, 30, 126)).astype(np.float32)
        y = np.array([0, 0, 1, 1])
        loader = DataLoader(trainer.GestureDataset(raw, y, augment=True,
                            use_velocity=True, views=2), batch_size=4)
        with patch.object(trainer, "DEVICE", torch.device("cpu")):
            state, _ = trainer.run_epochs(model, loader, None, y, 2, epochs=1,
                                          contrastive_weight=0.1)
        self.assertFalse(torch.equal(initial, state["lstm.weight_ih_l0"]))
        restored = GestureLSTM(252, hidden=4, num_layers=1, num_classes=2, dropout=0)
        restored.load_state_dict(state, strict=True)
        self.assertEqual(tuple(restored(torch.zeros(1, 30, 252)).shape), (1, 2))

    def test_current_checkpoint_still_loads_strictly(self):
        checkpoint = Path(__file__).resolve().parent.parent / "data/model.pkl"
        if not checkpoint.exists():
            self.skipTest("沒有現役模型")
        with checkpoint.open("rb") as f:
            payload = pickle.load(f)
        model = build_model(payload.get("arch", "lstm"), payload["feat_dim"],
                            len(payload["classes"]), payload.get("hidden", 128),
                            payload.get("num_layers", 2)).eval()
        for state in payload.get("model_states") or [payload["model_state"]]:
            model.load_state_dict(state, strict=True)
        with torch.no_grad():
            logits = model(torch.zeros(1, payload["seq_len"], payload["feat_dim"]))
        self.assertEqual(tuple(logits.shape), (1, len(payload["classes"])))


if __name__ == "__main__":
    unittest.main()
