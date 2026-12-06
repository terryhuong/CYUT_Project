"""手語辨識模型定義

- GestureLSTM：雙向 LSTM + 時間維度 mean/max 池化（2026-11 以前的模型）。
- ConvLSTM：前面先用兩層 1D 卷積抓「幾幀內的局部動作」，再接 GestureLSTM。
  2026-11-26 對照實驗（全資料 112 詞、與 21.train_model.py 同切分、30 輪）：
  GestureLSTM 73.8% / 73.5%（兩個種子）→ ConvLSTM＋速度特徵 77.2%，五折全部較好。
"""
import torch
import math
import torch.nn as nn


class GestureLSTM(nn.Module):
    def __init__(self, feat_dim, hidden=128, num_layers=2, num_classes=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.embedding_dim = hidden * 4
        self.fc = nn.Sequential(
            nn.Linear(hidden * 4, 64),  # 雙向(*2) × (mean+max 池化)(*2)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def encode(self, x):
        """分類前的動作特徵；不新增權重，保持舊 model.pkl 相容。"""
        out, _ = self.lstm(x)
        return torch.cat([out.mean(1), out.max(1).values], dim=1)

    def forward_with_features(self, x):
        feat = self.encode(x)
        return self.fc(self.dropout(feat)), feat

    def forward(self, x):
        return self.forward_with_features(x)[0]


class ConvLSTM(nn.Module):
    """(B, T, feat_dim) → 1D 卷積（核 5、3，各 conv_ch 通道）→ GestureLSTM。"""
    def __init__(self, feat_dim, hidden=128, num_layers=2, num_classes=10,
                 dropout=0.3, conv_ch=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, conv_ch, 5, padding=2), nn.BatchNorm1d(conv_ch), nn.ReLU(),
            nn.Conv1d(conv_ch, conv_ch, 3, padding=1), nn.BatchNorm1d(conv_ch), nn.ReLU(),
        )
        self.inner = GestureLSTM(conv_ch, hidden, num_layers, num_classes, dropout)
        self.embedding_dim = self.inner.embedding_dim

    def forward_with_features(self, x):
        return self.inner.forward_with_features(self.conv(x.transpose(1, 2)).transpose(1, 2))

    def forward(self, x):
        return self.forward_with_features(x)[0]


ARCHS = {"lstm": GestureLSTM, "convlstm": ConvLSTM}


def build_model(arch, feat_dim, num_classes, hidden=128, num_layers=2, dropout=0.3):
    """依 model.pkl 的 arch 名稱建立模型；沒有 arch 的舊模型是 "lstm"。"""
    if arch not in ARCHS:
        raise ValueError(f"不認得的模型架構 {arch!r}（可用：{', '.join(ARCHS)}）")
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("Dropout 必須是有限數值且 0 <= p < 1")
    return ARCHS[arch](feat_dim, hidden=hidden, num_layers=num_layers,
                       num_classes=num_classes, dropout=dropout)
