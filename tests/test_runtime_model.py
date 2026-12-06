"""Verify the shipped artifact, its training provenance, and inference loading."""
import hashlib
import pickle
import unittest

import torch

from src.runtime_model import MODEL_PATH, BASELINE_PATH
from src.model import build_model


class RuntimeModelTests(unittest.TestCase):
    def test_shipped_model_matches_reviewed_loso_experiment_and_loads(self):
        raw = BASELINE_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         '181618c370f10b0972ef7a91fe8860993cf7a19e8527512480ee51384e01c595')
        payload = pickle.loads(raw)
        protocol = payload['training_protocol']
        self.assertEqual((protocol['cv_mode'], protocol['folds'], protocol['epochs'], protocol['seeds']),
                         ('signer', 3, 30, [10]))
        self.assertEqual(payload['training_method']['contrastive_weight'], 0.1)
        model = build_model(payload['arch'], payload['feat_dim'], len(payload['classes']))
        model.load_state_dict(payload['model_state'], strict=True)
        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(1, payload['seq_len'], payload['feat_dim']))
        self.assertEqual(output.shape, (1, 112))
        self.assertTrue(torch.isfinite(output).all())

    def test_camera_uses_shipped_model(self):
        from src import camera
        self.assertEqual(camera.MODEL_PATH, MODEL_PATH)
        self.assertTrue(camera.is_ready())
