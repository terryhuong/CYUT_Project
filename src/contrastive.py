"""監督式對比損失：同詞為正例，排除樣本與自己相比。

features: (batch, views, projection_dim)。兩個獨立增強視圖讓單例類別也有正例。
採 SupCon 的 all-anchor 形式；溫度同時作為 base_temperature，沒有額外倍率。
參考：https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html
"""
import math

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(features, labels, temperature=0.1):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("對比溫度必須是有限正數")
    if features.ndim != 3 or features.shape[1] < 2 or features.shape[0] == 0:
        raise ValueError("features 必須是非空的 (batch, views>=2, dim)")
    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("labels 必須是一維，且與 batch 等長")

    batch, views, dim = features.shape
    z = F.normalize(features.reshape(batch * views, dim), dim=1)
    y = labels.to(z.device).repeat_interleave(views)
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = y[:, None].eq(y[None, :]) & ~self_mask
    logits = (z @ z.T) / temperature
    # logsumexp 排除自身；正例平均不乘 mask * -inf，避免 NaN。
    logits = logits.masked_fill(self_mask, -torch.inf)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_log_prob = log_prob.masked_fill(~positives, 0.0)
    return -(positive_log_prob.sum(1) / positives.sum(1)).mean()
