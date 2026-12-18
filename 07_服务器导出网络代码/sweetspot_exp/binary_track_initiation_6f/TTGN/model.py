from __future__ import annotations

import torch
from torch import nn

from binary_track_initiation_6f.common.blocks import DualPoolingChannelAttention, TCNBackbone


class TTGN(nn.Module):
    def __init__(self, feature_dim: int = 11, sequence_length: int = 6, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = TCNBackbone(feature_dim=feature_dim, hidden_dim=hidden_dim, depth=3, dropout=dropout)
        self.channel_attention = DualPoolingChannelAttention(hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, int(sequence_length), hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=2,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        channel_seq, _weights = self.channel_attention(h)
        temporal_seq = self.temporal_transformer(h + self.position[:, : h.size(1), :])
        gate = torch.sigmoid(self.gate(torch.cat([channel_seq, temporal_seq], dim=-1)))
        fused = gate * channel_seq + (1.0 - gate) * temporal_seq
        pooled = torch.cat([fused.mean(dim=1), fused.max(dim=1).values], dim=-1)
        return self.classifier(pooled).squeeze(-1)
