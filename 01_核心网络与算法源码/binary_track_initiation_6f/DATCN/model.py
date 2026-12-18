from __future__ import annotations

import torch
from torch import nn

from binary_track_initiation_6f.common.blocks import DualPoolingChannelAttention, TCNBackbone


class DATCN(nn.Module):
    def __init__(self, feature_dim: int = 11, sequence_length: int = 6, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.sequence_length = int(sequence_length)
        self.backbone = TCNBackbone(feature_dim=feature_dim, hidden_dim=hidden_dim, depth=3, dropout=dropout)
        self.channel_attention = DualPoolingChannelAttention(hidden_dim)
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(hidden_dim)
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
        temporal_h, _ = self.bigru(h)
        temporal_attended, _ = self.temporal_attention(temporal_h, temporal_h, temporal_h, need_weights=False)
        temporal_seq = self.temporal_norm(temporal_h + temporal_attended)
        gate = torch.sigmoid(self.gate(torch.cat([channel_seq, temporal_seq], dim=-1)))
        fused = gate * channel_seq + (1.0 - gate) * temporal_seq
        pooled = torch.cat([fused.mean(dim=1), fused.max(dim=1).values], dim=-1)
        return self.classifier(pooled).squeeze(-1)
