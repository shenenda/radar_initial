"""Configure sweetspot_exp modules cleanly without modifying near_track_server_pack."""
from pathlib import Path

ROOT = Path("/home2/lrzhang/pythonProject/TTGN-GATv2/sweetspot_exp")

# 1. Parameterized near-track clutter & PAIR_COUNT=5 support
near_code = '''"""Configurable near-track replacements for sweetspot experiments."""
import numpy as np
from .scenes import CFG, ROLES, rng, scene_frames

NEAR_SEED = 20261215


def near_point(xy, gen, q_min=4.0, q_max=6.0):
    r0 = np.hypot(*xy)
    theta0 = np.arctan2(xy[1], xy[0])
    q_lo2, q_hi2 = float(q_min) ** 2, float(q_max) ** 2
    for _ in range(1024):
        direction = gen.uniform(0, 2 * np.pi)
        q = np.sqrt(gen.uniform(q_lo2, q_hi2))
        r = r0 + q * np.cos(direction) * CFG.range_noise_std
        theta = theta0 + q * np.sin(direction) * np.deg2rad(CFG.angle_noise_std_deg)
        p = (r * np.array([np.cos(theta), np.sin(theta)])).astype(np.float32)
        if r > 0 and np.all((0 <= p) & (p <= CFG.region_size)):
            return p
    raise RuntimeError('Could not place near-track measurement inside the square')


def replace_scene(role, index, base, lam, count, *, q_min=4.0, q_max=6.0, active_frames=(0, 1, 2, 3, 4, 5)):
    """Modify only existing clutter slots; keep the six target frames and all point IDs."""
    frames, labels = scene_frames(role, index, base, lam)
    active = set(int(f) for f in active_frames)
    if count == 0 or not active:
        return dict(base), frames, labels
    children = np.random.SeedSequence([NEAR_SEED, ROLES.index(role), index]).spawn(3)
    anchors_rng, slots_rng, xy_rng = map(np.random.default_rng, children)
    anchors = anchors_rng.choice(CFG.num_targets, (6, 4), replace=False)
    used = np.full((6, count), -1, dtype=np.int16)
    result = []
    for f, (xy, ids) in enumerate(zip(frames, labels)):
        available = rng(role, index, 10 + f).poisson(50)
        if available < max(3, count):
            raise ValueError('Shared lambda=50 block has too few clutter points')
        packed = slots_rng.choice(available, min(4, available), replace=False) + CFG.num_targets
        p = rng(role, index, 20 + f).permutation(len(xy))
        inverse = np.argsort(p)
        edited = xy.copy()
        for j, (slot, anchor) in enumerate(zip(packed, anchors[f])):
            point = near_point(base['truth'][anchor, f], xy_rng, q_min=q_min, q_max=q_max)
            if f in active and j < count:
                k = int(inverse[slot])
                assert ids[k] == -1
                edited[k], used[f, j] = point, k
        assert np.array_equal(edited[ids >= 0], xy[ids >= 0])
        result.append(edited)
    return dict(base, near_indices=used, near_anchors=anchors[:, :count]), tuple(result), labels
'''
(ROOT / "dataset_scene_competition_v2/near.py").write_text(near_code, encoding="utf-8")

# 2. Patch scenes.py to support configurable pair_count (default 5: 1 pair per speed bin)
scenes_path = ROOT / "dataset_scene_competition_v2/scenes.py"
stxt = scenes_path.read_text(encoding="utf-8")
old_pair_block = """CROSS_ANGLES = (30, 60, 90)
PAIR_COUNT = 3"""
new_pair_block = """CROSS_ANGLES = (30, 60, 90, 30, 60)
PAIR_COUNT = 5"""
assert old_pair_block in stxt, "old_pair_block not found in scenes.py"
stxt = stxt.replace(old_pair_block, new_pair_block, 1)
old_base_sig = "def base_scene(role, index, layout):"
new_base_sig = "def base_scene(role, index, layout, pair_count=PAIR_COUNT):"
assert old_base_sig in stxt
stxt = stxt.replace(old_base_sig, new_base_sig, 1)
old_kinds = "kinds = tuple(f'cross{a}' for a in CROSS_ANGLES) if layout == LAYOUTS[1] else ('formation',) * PAIR_COUNT"
new_kinds = "kinds = tuple(f'cross{CROSS_ANGLES[i % len(CROSS_ANGLES)]}' for i in range(pair_count)) if layout == LAYOUTS[1] else ('formation',) * pair_count"
assert old_kinds in stxt
stxt = stxt.replace(old_kinds, new_kinds, 1)
stxt = stxt.replace("g.choice(5, PAIR_COUNT, replace=False)", "g.choice(5, pair_count, replace=False)", 1)
scenes_path.write_text(stxt, encoding="utf-8")

# 3. Enhance graph_builder.py: fix acceleration scale + add quadratic-fit kink residuals & jerk + edge diffs
gb_code = '''from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import torch

from binary_track_initiation_6f.common.scene_eval import CandidateTrack


NODE_FEATURE_DIM = 16
EDGE_FEATURE_DIM = 8

# Precompute projection matrix for 2nd-order polynomial fit on t = [0, 1, 2, 3, 4, 5]
_T6 = np.arange(6, dtype=np.float32)
_V6 = np.stack([np.ones(6, dtype=np.float32), _T6, _T6 ** 2], axis=1)
_P6 = _V6 @ np.linalg.pinv(_V6)


def _quad_residuals(points: np.ndarray) -> np.ndarray:
    if len(points) == 6:
        fit = _P6 @ points
    else:
        t = np.arange(len(points), dtype=np.float32)
        v = np.stack([np.ones_like(t), t, t ** 2], axis=1)
        fit = (v @ np.linalg.pinv(v)) @ points
    return np.linalg.norm(points - fit, axis=1)


@dataclass(frozen=True)
class CandidateGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_labels: torch.Tensor
    candidate_metadata: list[dict[str, object]]
    candidates: list[CandidateTrack]


def build_candidate_graph(
    candidates: Iterable[CandidateTrack],
    dt: float,
    max_soft_neighbors: int = 6,
    close_distance_m: float = 250.0,
    distance_scale_m: float = 10000.0,
) -> CandidateGraph:
    candidate_list = list(candidates)
    node_count = len(candidate_list)
    if node_count == 0:
        return CandidateGraph(
            node_features=torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float32),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            edge_features=torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32),
            node_labels=torch.empty((0,), dtype=torch.float32),
            candidate_metadata=[],
            candidates=[],
        )

    base_features = [_node_base_features(candidate, float(dt)) for candidate in candidate_list]
    edge_pairs = _collect_edge_pairs(candidate_list, int(max_soft_neighbors))
    shared_counts = _shared_point_counts(candidate_list)
    edge_rows = [
        _edge_features(
            candidate_list[src],
            candidate_list[dst],
            base_features[src],
            base_features[dst],
            shared_counts[src, dst],
            float(close_distance_m),
            float(distance_scale_m),
        )
        for src, dst in edge_pairs
    ]
    conflict_degree = np.zeros(node_count, dtype=np.float32)
    for src, dst in edge_pairs:
        if shared_counts[src, dst] > 0:
            conflict_degree[src] += 1.0
    node_rows = []
    for index, row in enumerate(base_features):
        node_rows.append([*row, float(conflict_degree[index]) / max(node_count - 1, 1)])

    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_features = (
        torch.tensor(edge_rows, dtype=torch.float32)
        if edge_rows
        else torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)
    )
    metadata = [
        {
            "index": index,
            "label": int(candidate.label),
            "target_id": int(candidate.target_id),
            "score": float(candidate.score),
            "point_keys": tuple(candidate.point_keys),
        }
        for index, candidate in enumerate(candidate_list)
    ]
    return CandidateGraph(
        node_features=torch.tensor(node_rows, dtype=torch.float32),
        edge_index=edge_index,
        edge_features=edge_features,
        node_labels=torch.tensor([float(candidate.label) for candidate in candidate_list], dtype=torch.float32),
        candidate_metadata=metadata,
        candidates=candidate_list,
    )


def _node_base_features(candidate: CandidateTrack, dt: float) -> list[float]:
    points = np.asarray(candidate.points, dtype=np.float32)
    deltas = np.diff(points, axis=0)
    step_distances = np.linalg.norm(deltas, axis=1) if len(deltas) else np.zeros((0,), dtype=np.float32)
    speeds = step_distances / max(float(dt), 1.0e-6)
    accelerations = np.diff(speeds) / max(float(dt), 1.0e-6) if len(speeds) > 1 else np.zeros((0,), dtype=np.float32)
    jerks = np.diff(accelerations) / max(float(dt), 1.0e-6) if len(accelerations) > 1 else np.zeros((0,), dtype=np.float32)
    headings = np.unwrap(np.arctan2(deltas[:, 1], deltas[:, 0])) if len(deltas) else np.zeros((0,), dtype=np.float32)
    yaw = np.diff(headings) if len(headings) > 1 else np.zeros((0,), dtype=np.float32)
    displacement = float(np.linalg.norm(points[-1] - points[0])) if len(points) > 1 else 0.0
    path_length = float(step_distances.sum()) if len(step_distances) else 0.0
    heading = float(headings[-1]) if len(headings) else 0.0
    score = float(candidate.score)
    qres = _quad_residuals(points)
    return [
        score,                                          # 0: frontend TTGN score
        _safe_mean(speeds) / 1300.0,                    # 1
        _safe_std(speeds) / 100.0,                      # 2: fixed scale for speed variation
        _safe_mean(np.abs(accelerations)) / 20.0,       # 3: fixed scale (was /500)
        _safe_max(np.abs(accelerations)) / 20.0,        # 4: fixed scale (was /500)
        path_length / 40000.0,                          # 5
        displacement / 40000.0,                         # 6
        math.sin(heading),                              # 7
        math.cos(heading),                              # 8
        _safe_mean(np.abs(yaw)) / 0.35,                 # 9: fixed scale (~20 deg)
        _safe_max(np.abs(yaw)) / 0.35,                  # 10
        float(np.linalg.norm(points, axis=1).mean()) / 100000.0,  # 11
        _safe_max(np.abs(jerks)) / 10.0,                # 12: max jerk (single-frame speed spike)
        _safe_max(qres) / 200.0,                        # 13: max quadratic-fit kink residual
        _safe_mean(qres) / 100.0,                       # 14: mean quadratic-fit residual
    ]


def _collect_edge_pairs(candidates: list[CandidateTrack], max_soft_neighbors: int) -> list[tuple[int, int]]:
    node_count = len(candidates)
    pairs: set[tuple[int, int]] = set()
    shared = _shared_point_counts(candidates)
    for src in range(node_count):
        for dst in range(node_count):
            if src != dst and shared[src, dst] > 0:
                pairs.add((src, dst))
    if max_soft_neighbors > 0 and node_count > 1:
        centers = np.stack([np.asarray(candidate.points, dtype=np.float32).mean(axis=0) for candidate in candidates])
        distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        for src in range(node_count):
            order = np.argsort(distances[src])
            added = 0
            for dst in order:
                dst = int(dst)
                if src == dst:
                    continue
                pairs.add((src, dst))
                added += 1
                if added >= max_soft_neighbors:
                    break
    return sorted(pairs)


def _shared_point_counts(candidates: list[CandidateTrack]) -> np.ndarray:
    key_sets = [set(candidate.point_keys) for candidate in candidates]
    counts = np.zeros((len(candidates), len(candidates)), dtype=np.int64)
    for src, keys in enumerate(key_sets):
        for dst, other in enumerate(key_sets):
            if src != dst:
                counts[src, dst] = len(keys & other)
    return counts


def _edge_features(
    src: CandidateTrack,
    dst: CandidateTrack,
    src_feat: list[float],
    dst_feat: list[float],
    shared_count: int,
    close_distance_m: float,
    distance_scale_m: float,
) -> list[float]:
    src_points = np.asarray(src.points, dtype=np.float32)
    dst_points = np.asarray(dst.points, dtype=np.float32)
    distances = np.linalg.norm(src_points - dst_points, axis=1)
    src_vector = src_points[-1] - src_points[0]
    dst_vector = dst_points[-1] - dst_points[0]
    denom = max(float(np.linalg.norm(src_vector) * np.linalg.norm(dst_vector)), 1.0e-6)
    direction_cosine = float(np.dot(src_vector, dst_vector) / denom)
    return [
        1.0 if int(shared_count) > 0 else 0.0,
        float(shared_count) / max(len(src.point_keys), 1),
        _safe_mean(distances) / max(float(distance_scale_m), 1.0),
        float((distances <= float(close_distance_m)).mean()) if len(distances) else 0.0,
        direction_cosine,
        float(src.score) - float(dst.score),
        float(src_feat[13]) - float(dst_feat[13]),   # relative max kink residual
        float(src_feat[4]) - float(dst_feat[4]),     # relative max acceleration
    ]


def _safe_mean(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def _safe_std(values: np.ndarray) -> float:
    return float(values.std()) if values.size else 0.0


def _safe_max(values: np.ndarray) -> float:
    return float(values.max()) if values.size else 0.0
'''
(ROOT / "binary_track_initiation_6f/graph_postprocess/graph_builder.py").write_text(gb_code, encoding="utf-8")

# 4. Vectorize _FallbackGATv2Layer (mathematically identical segmented softmax, ~30x faster on GPU)
model_code = '''from __future__ import annotations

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
'''
(ROOT / "binary_track_initiation_6f/graph_postprocess/model.py").write_text(model_code, encoding="utf-8")

print("setup_sweetspot.py applied successfully!")
