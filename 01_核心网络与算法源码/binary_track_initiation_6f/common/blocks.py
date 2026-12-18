from __future__ import annotations

import torch
from torch import nn


class TCNBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size - 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size - 1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        y = y[:, : x.size(1), :]
        return self.norm(residual + y)


class TCNBackbone(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, depth: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.blocks = nn.ModuleList([TCNBlock(hidden_dim, kernel_size=2, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h)


class DualPoolingChannelAttention(nn.Module):
    def __init__(self, hidden_dim: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(hidden_dim // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.Linear(mid, hidden_dim),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        avg = h.mean(dim=1)
        max_values = h.max(dim=1).values
        weights = torch.sigmoid(self.mlp(avg) + self.mlp(max_values))
        attended = h * weights.unsqueeze(1)
        return attended, weights


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return torch.sum(h * weights.unsqueeze(-1), dim=1)
