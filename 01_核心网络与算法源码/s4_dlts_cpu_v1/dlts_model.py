from __future__ import annotations

import torch
from torch import nn


class DLTS(nn.Module):
    """DLTS-style candidate classifier for six-frame track initiation."""

    def __init__(self, feature_dim: int = 11, sequence_length: int = 6, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.sequence_length = int(sequence_length)
        branch_dim = max(4, int(hidden_dim) // 2)
        self.spatial_indices = (0, 1, 5, 9) if int(feature_dim) >= 10 else tuple(range(int(feature_dim)))
        self.temporal_indices = (3, 4, 7, 8, 10) if int(feature_dim) >= 11 else tuple(range(int(feature_dim)))
        spatial_dim = len(self.spatial_indices)
        temporal_dim = len(self.temporal_indices)
        self.spatial_encoder = nn.Sequential(
            nn.Conv1d(spatial_dim, branch_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(branch_dim, branch_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_dim),
            nn.ReLU(),
        )
        self.temporal_gru = nn.GRU(
            input_size=temporal_dim,
            hidden_size=branch_dim,
            num_layers=1,
            batch_first=True,
        )
        fusion_dim = branch_dim * 2
        self.feature_attention = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, max(4, int(hidden_dim) // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(4, int(hidden_dim) // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_x = x[:, :, self.spatial_indices].transpose(1, 2)
        spatial_h = self.spatial_encoder(spatial_x).mean(dim=-1)
        temporal_x = x[:, :, self.temporal_indices]
        _temporal_seq, temporal_state = self.temporal_gru(temporal_x)
        temporal_h = temporal_state[-1]
        fused = torch.cat([spatial_h, temporal_h], dim=-1)
        attended = fused * self.feature_attention(fused)
        return self.classifier(attended).squeeze(-1)
