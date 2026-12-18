from __future__ import annotations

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
