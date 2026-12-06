"""Validate trained ensemble members before activation or inference."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from src.model import build_model


def networks(payload, device="cpu"):
    states = payload.get("model_states") or [payload["model_state"]]
    members = payload.get("members")
    if members is None:
        members = [{"dropout": payload.get("dropout", .3)} for _ in states]
    if not states or len(members) != len(states):
        raise ValueError("集成成員設定與權重數量不一致")
    classes = payload["classes"]
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("模型詞彙清單不合法")
    nets = []
    for member, state in zip(members, states):
        net = build_model(payload.get("arch", "lstm"), payload["feat_dim"], len(classes),
                          hidden=payload.get("hidden", 128), num_layers=payload.get("num_layers", 2),
                          dropout=member["dropout"])
        net.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in net.state_dict().values()):
            raise ValueError("模型權重包含非有限數值")
        nets.append(net.to(device).eval())
    return nets


def activate(model_path, data_dir, label):
    """Only activate a complete full-data model that also carries CV calibration."""
    model_path, data_dir = Path(model_path).resolve(), Path(data_dir).resolve()
    relative = model_path.relative_to(data_dir)  # refuse a model outside this project
    raw = model_path.read_bytes()
    payload = pickle.loads(raw)
    protocol = payload.get("training_protocol", {})
    threshold = payload.get("conf_thresh")
    if (protocol.get("cv_only") is not False or protocol.get("cv_mode") != "session"
            or protocol.get("folds") != 5 or threshold is None
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("啟用需要完整模型、五折驗證及 OOF 校準門檻")
    nets = networks(payload)
    with torch.no_grad():
        x = torch.zeros(1, payload["seq_len"], payload["feat_dim"])
        proba = torch.stack([torch.softmax(net(x), dim=1) for net in nets]).mean(0)
        if not torch.isfinite(proba).all():
            raise ValueError("集成推論結果無效")
    manifest = {"model": relative.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                "label": label, "members": payload["members"],
                "confidence_threshold": threshold}
    target = data_dir / "active_model.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return manifest
