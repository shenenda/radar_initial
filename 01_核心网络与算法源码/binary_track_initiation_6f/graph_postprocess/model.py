from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class CandidateGATv2PostProcessor(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_dim: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(int(node_feature_dim), int(hidden_dim))
        self.layers = nn.ModuleList(
            [
                _FallbackGATv2Layer(
                    hidden_dim=int(hidden_dim),
                    edge_feature_dim=int(edge_feature_dim),
                    dropout=float(dropout),
                )
                for _ in range(int(layers))
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(int(hidden_dim)) for _ in range(int(layers))])
        self.head = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        if node_features.numel() == 0:
            return node_features.new_empty((0,))
        x = F.relu(self.node_encoder(node_features.float()))
        edge_index = edge_index.long().to(x.device)
        edge_features = edge_features.float().to(x.device)
        for layer, norm in zip(self.layers, self.norms):
            x = norm(x + layer(x, edge_index, edge_features))
            x = F.relu(x)
        return self.head(x).squeeze(-1)


class _FallbackGATv2Layer(nn.Module):
    """Vectorized edge-aware GATv2-style layer (exact segmented softmax, no PyG needed)."""

    def __init__(self, hidden_dim: int, edge_feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge = nn.Linear(edge_feature_dim, hidden_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(hidden_dim))
        self.message = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.src.weight)
        nn.init.xavier_uniform_(self.dst.weight)
        nn.init.xavier_uniform_(self.edge.weight)
        nn.init.xavier_uniform_(self.message.weight)
        nn.init.zeros_(self.message.bias)
        bound = 1.0 / math.sqrt(max(self.attn.numel(), 1))
        nn.init.uniform_(self.attn, -bound, bound)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.message(x)
        src_index = edge_index[0]
        dst_index = edge_index[1]
        num_nodes = x.size(0)
        src_h = self.src(x[src_index])
        dst_h = self.dst(x[dst_index])
        edge_h = self.edge(edge_features)
        joint = F.leaky_relu(src_h + dst_h + edge_h, negative_slope=0.2)
        logits = (joint * self.attn).sum(dim=1)

        # Numerically stable segmented softmax grouped by dst_index
        max_per_dst = torch.full((num_nodes,), float("-inf"), device=x.device, dtype=logits.dtype)
        max_per_dst.scatter_reduce_(0, dst_index, logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_per_dst[dst_index])
        sum_per_dst = torch.zeros((num_nodes,), device=x.device, dtype=logits.dtype)
        sum_per_dst.index_add_(0, dst_index, exp_logits)
        weights = (exp_logits / sum_per_dst[dst_index].clamp_min(1e-12)).unsqueeze(1)

        messages = self.message(src_h + edge_h)
        weighted = self.dropout(weights) * messages
        out = torch.zeros_like(x)
        out.index_add_(0, dst_index, weighted)
        return out
