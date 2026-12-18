from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from pathlib import Path

import numpy as np
import torch

from binary_track_initiation_6f.common.config import BinaryExperimentConfig, LOCAL_HARD_PROTOCOLS
from binary_track_initiation_6f.common.features import track_features
from binary_track_initiation_6f.common.simulation import PaperScene, generate_paper_scene


@dataclass(frozen=True)
class CandidateTrack:
    points: np.ndarray
    target_ids: np.ndarray
    point_keys: tuple[tuple[int, int], ...]
    label: int
    target_id: int
    score: float = 0.0

    def with_score(self, score: float) -> "CandidateTrack":
        return replace(self, score=float(score))


@dataclass(frozen=True)
class SceneRunResult:
    true_initiated: int
    false_initiated: int
    total_initiated: int
    target_count: int
    runtime_sec: float
    candidate_count: int
    common_runtime_sec: float = 0.0
    postprocess_runtime_sec: float = 0.0


def generate_scene_candidates(
    scene: PaperScene, cfg: BinaryExperimentConfig, *,
    watchdog_max_candidates: int | None = None,
    watchdog_seconds: float | None = None,
) -> list[CandidateTrack]:
    from scipy.spatial import cKDTree

    if cfg.candidate_max_neighbors is not None:
        raise ValueError("paper6f scene candidate generation does not allow candidate_max_neighbors; use physical gates only.")
    if cfg.scene_candidate_limit is not None:
        raise ValueError("paper6f scene candidate generation does not allow scene_candidate_limit; fail explicitly on candidate explosion.")

    trees = [cKDTree(points) for points in scene.points_by_frame]
    candidates: list[CandidateTrack] = []
    max_radius = gate_max_radius(cfg)
    started = time.perf_counter()
    extensions = 0

    def extend(
        frame_idx: int,
        points: list[np.ndarray],
        target_ids: list[int],
        point_keys: list[tuple[int, int]],
    ) -> None:
        nonlocal extensions
        extensions += 1
        if watchdog_seconds is not None and extensions % 1024 == 0:
            if time.perf_counter() - started > watchdog_seconds:
                raise RuntimeError("candidate watchdog: scene aborted, no truncated result returned")
        if frame_idx >= int(cfg.sequence_length):
            if watchdog_max_candidates is not None and len(candidates) >= watchdog_max_candidates:
                raise RuntimeError("candidate watchdog: scene aborted, no truncated result returned")
            candidate_points = np.asarray(points, dtype=np.float32)
            ids = np.asarray(target_ids, dtype=np.int64)
            target_id = int(ids[0]) if int(ids[0]) >= 0 and bool(np.all(ids == int(ids[0]))) else -1
            label = int(target_id >= 0)
            candidates.append(
                CandidateTrack(
                    points=candidate_points,
                    target_ids=ids,
                    point_keys=tuple(point_keys),
                    label=label,
                    target_id=target_id,
                )
            )
            return

        prev = points[-1]
        next_points = scene.points_by_frame[frame_idx]
        neighbor_indices = trees[frame_idx].query_ball_point(prev, max_radius)
        if not neighbor_indices:
            return
        neighbor_indices = sorted(
            (int(index) for index in neighbor_indices),
            key=lambda index: float(np.linalg.norm(next_points[index] - prev)),
        )
        for index in neighbor_indices:
            point = next_points[index]
            if not _passes_incremental_gate(points, point, cfg):
                continue
            extend(
                frame_idx + 1,
                [*points, point],
                [*target_ids, int(scene.target_ids_by_frame[frame_idx][index])],
                [*point_keys, (frame_idx, index)],
            )

    frame0_points = scene.points_by_frame[0]
    for start_index, start_point in enumerate(frame0_points):
        extend(
            1,
            [start_point],
            [int(scene.target_ids_by_frame[0][start_index])],
            [(0, int(start_index))],
        )
    return candidates


def greedy_select_scene_tracks(candidates: list[CandidateTrack], threshold: float) -> list[CandidateTrack]:
    selected: list[CandidateTrack] = []
    used: set[tuple[int, int]] = set()
    for candidate in sorted(candidates, key=lambda row: float(row.score), reverse=True):
        if float(candidate.score) < float(threshold):
            continue
        keys = set(candidate.point_keys)
        if keys & used:
            continue
        selected.append(candidate)
        used.update(keys)
    return selected


def logic_select_scene_tracks(candidates: list[CandidateTrack], cfg: BinaryExperimentConfig) -> list[CandidateTrack]:
    scored = [
        candidate.with_score(_logic_motion_score(candidate.points, cfg))
        for candidate in candidates
        if _passes_full_track_gate(candidate.points, cfg)
    ]
    selected: list[CandidateTrack] = []
    used: set[tuple[int, int]] = set()
    for candidate in sorted(scored, key=lambda row: (-float(row.score), tuple(row.point_keys))):
        keys = set(candidate.point_keys)
        if keys & used:
            continue
        selected.append(candidate)
        used.update(keys)
    return selected


def threshold_select_scene_tracks(candidates: list[CandidateTrack], threshold: float) -> list[CandidateTrack]:
    return [candidate for candidate in candidates if float(candidate.score) >= float(threshold)]


def scene_initiation_metrics(rows: list[SceneRunResult]) -> dict[str, float]:
    true_total = sum(int(row.true_initiated) for row in rows)
    false_total = sum(int(row.false_initiated) for row in rows)
    initiated_total = sum(int(row.total_initiated) for row in rows)
    target_total = sum(int(row.target_count) for row in rows)
    runtime_total = sum(float(row.runtime_sec) for row in rows)
    common_runtime_total = sum(float(row.common_runtime_sec) for row in rows)
    postprocess_runtime_total = sum(float(row.postprocess_runtime_sec) for row in rows)
    candidate_total = sum(int(row.candidate_count) for row in rows)
    run_count = len(rows)
    return {
        "Pt": true_total / max(target_total, 1),
        "TDR": true_total / max(target_total, 1),
        "Pf_paper": false_total / max(initiated_total, 1),
        "FDR": false_total / max(initiated_total, 1),
        "Ta_sec": round(runtime_total / max(run_count, 1), 12),
        "common_Ta_sec": round(common_runtime_total / max(run_count, 1), 12),
        "postprocess_Ta_sec": round(postprocess_runtime_total / max(run_count, 1), 12),
        "true_initiated": float(true_total),
        "false_initiated": float(false_total),
        "total_initiated": float(initiated_total),
        "target_total": float(target_total),
        "candidate_count_mean": candidate_total / max(run_count, 1),
        "monte_carlo_runs": float(run_count),
    }


@torch.no_grad()
def evaluate_scene_model(
    model: torch.nn.Module,
    cfg: BinaryExperimentConfig,
    data_dir: str | Path,
    device: torch.device,
    clutter_lambda: int | float,
    selection_mode: str = "scene_greedy",
) -> tuple[dict[str, float], list[dict[str, float]]]:
    stats = torch.load(Path(data_dir) / "normalization.pt", map_location="cpu")
    min_values = stats["min"].float()
    scale = (stats["max"].float() - min_values).clamp_min(1.0e-8)
    rng = np.random.default_rng(int(cfg.seed) + 700001 + int(clutter_lambda) * 101)
    rows: list[SceneRunResult] = []
    model.eval()
    for _ in range(int(cfg.scene_monte_carlo_runs)):
        start = time.perf_counter()
        scene = generate_paper_scene(rng, cfg, float(clutter_lambda))
        candidates = generate_scene_candidates(scene, cfg)
        scored = _score_candidates(model, candidates, cfg, min_values, scale, device)
        if str(selection_mode) == "scene_binary":
            selected = threshold_select_scene_tracks(scored, float(cfg.scene_score_threshold))
        elif str(selection_mode) == "scene_greedy":
            selected = greedy_select_scene_tracks(scored, float(cfg.scene_score_threshold))
        else:
            raise ValueError(f"Unsupported scene selection mode: {selection_mode}")
        true_targets = {int(candidate.target_id) for candidate in selected if int(candidate.label) == 1}
        false_count = sum(1 for candidate in selected if int(candidate.label) == 0)
        elapsed = time.perf_counter() - start
        rows.append(
            SceneRunResult(
                true_initiated=len(true_targets),
                false_initiated=false_count,
                total_initiated=len(selected),
                target_count=int(cfg.scene_eval_targets or cfg.num_targets),
                runtime_sec=elapsed,
                candidate_count=len(candidates),
            )
        )
    metrics = scene_initiation_metrics(rows)
    return metrics, [row.__dict__ for row in rows]


@torch.no_grad()
def _score_candidates(
    model: torch.nn.Module,
    candidates: list[CandidateTrack],
    cfg: BinaryExperimentConfig,
    min_values: torch.Tensor,
    scale: torch.Tensor,
    device: torch.device,
) -> list[CandidateTrack]:
    protocol = getattr(cfg, "local_clutter_protocol", None)
    if protocol in LOCAL_HARD_PROTOCOLS:
        from dataset_v2.local_clutter_protocol import protocol_mus
        if cfg.local_clutter_mu not in protocol_mus(protocol):
            raise ValueError(f"Protocol {protocol} does not allow mu={cfg.local_clutter_mu}")
    if not candidates:
        return []
    scored: list[CandidateTrack] = []
    batch_size = int(cfg.batch_size)
    if batch_size < 1:
        raise ValueError("candidate scoring batch_size must be positive")
    for start in range(0, len(candidates), batch_size):
        rows = candidates[start : start + batch_size]
        features = np.stack([track_features(candidate.points, cfg.dt) for candidate in rows])
        tensor = (torch.from_numpy(features).float() - min_values.cpu()) / scale.cpu()
        # The versioned protocol freezes train statistics without clipping new scenes.
        if getattr(cfg, "local_clutter_protocol", None) not in LOCAL_HARD_PROTOCOLS:
            tensor = tensor.clamp(0.0, 1.0)
        logits = model(tensor.to(device))
        scores = torch.sigmoid(logits).detach().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite frontend candidate scores")
        scored.extend(candidate.with_score(float(score)) for candidate, score in zip(rows, scores.tolist()))
    return scored


def gate_limits(cfg: BinaryExperimentConfig, next_point: np.ndarray, prev_velocity: np.ndarray | None = None) -> tuple[float, float, float]:
    """随距离缩放的门限：v_max(r)、a_max(r, v)、yaw_max(r, v)。

    噪声按极坐标扩散：σ_pos(r) = √(σr² + (r·σθ)²)。
        v_max   = v_data + 3·√2·σ_pos/dt
        a_max   = a_t + min(v·ω_gate, a_lat_cap) + 3·√6·σ_pos/dt²
        yaw_max = ω_gate + 3·√2·σ_pos/(v·dt)
    gate_mode="fixed" 时退化为固定门限（旧行为）。
    """
    if str(getattr(cfg, "gate_mode", "range_scaled")) != "range_scaled":
        return (
            float(cfg.candidate_max_speed),
            float(cfg.candidate_max_acc),
            math.radians(float(cfg.candidate_max_yaw_rate_deg)),
        )
    dt = float(cfg.dt)
    radius = float(np.linalg.norm(next_point))
    sigma_pos = math.hypot(float(cfg.gate_sigma_range_m), radius * math.radians(float(cfg.gate_sigma_angle_deg)))
    omega_gate = math.radians(float(cfg.candidate_max_yaw_rate_deg))
    v_max = float(cfg.gate_speed_data_max) + 3.0 * math.sqrt(2.0) * sigma_pos / dt
    a_lat = 0.0
    if prev_velocity is not None:
        v_prev = float(np.linalg.norm(prev_velocity))
        a_lat = min(v_prev * omega_gate, float(cfg.gate_lateral_acc_cap))
    a_max = float(cfg.positive_acc_max) + a_lat + 3.0 * math.sqrt(6.0) * sigma_pos / dt ** 2
    v_ref = float(np.linalg.norm(prev_velocity)) if prev_velocity is not None else 0.0
    yaw_max = omega_gate + 3.0 * math.sqrt(2.0) * sigma_pos / (max(v_ref, 1.0) * dt)
    return float(v_max), float(a_max), float(yaw_max)


def gate_max_radius(cfg: BinaryExperimentConfig, max_range_m: float = 160_000.0) -> float:
    """枚举预筛半径：取最大距离处的 v_max(160 km) 对应的步长 + 松弛。"""
    v_max, _, _ = gate_limits(cfg, np.array([max_range_m, 0.0], dtype=np.float64), None)
    return float(v_max) * float(cfg.dt) + float(cfg.candidate_position_slack_m)


def _passes_incremental_gate(points: list[np.ndarray], next_point: np.ndarray, cfg: BinaryExperimentConfig) -> bool:
    dt = float(cfg.dt)
    if not points:
        return True
    prev = points[-1]
    velocity = (next_point - prev) / dt
    speed = float(np.linalg.norm(velocity))
    prev_velocity = (prev - points[-2]) / dt if len(points) >= 2 else None
    v_max, a_max, yaw_max = gate_limits(cfg, np.asarray(next_point, dtype=np.float64), prev_velocity)
    if speed > v_max:
        return False
    if prev_velocity is not None:
        acc = float(np.linalg.norm(velocity - prev_velocity) / dt)
        if acc > a_max:
            return False
        prev_speed = float(np.linalg.norm(prev_velocity))
        if prev_speed > 1.0e-6 and speed > 1.0e-6:
            cross = float(prev_velocity[0] * velocity[1] - prev_velocity[1] * velocity[0])
            dot = float(prev_velocity[0] * velocity[0] + prev_velocity[1] * velocity[1])
            yaw_rate = abs(math.atan2(cross, dot)) / dt
            if yaw_rate > yaw_max:
                return False
    return True


def _passes_full_track_gate(points: np.ndarray, cfg: BinaryExperimentConfig) -> bool:
    history: list[np.ndarray] = []
    for point in np.asarray(points, dtype=np.float32):
        if history and not _passes_incremental_gate(history, point, cfg):
            return False
        history.append(point)
    return len(history) == int(cfg.sequence_length)


def _logic_motion_score(points: np.ndarray, cfg: BinaryExperimentConfig) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return 0.0
    dt = max(float(cfg.dt), 1.0e-6)
    velocities = np.diff(pts, axis=0) / dt
    speeds = np.linalg.norm(velocities, axis=1)
    speed_scale = max(float(cfg.candidate_max_speed), 1.0)
    speed_smoothness = float(np.std(speeds) / speed_scale)
    acc_penalty = 0.0
    yaw_penalty = 0.0
    if velocities.shape[0] >= 2:
        accelerations = np.diff(velocities, axis=0) / dt
        acc_penalty = float(np.mean(np.linalg.norm(accelerations, axis=1)) / max(float(cfg.candidate_max_acc), 1.0))
        yaws = []
        for prev_velocity, velocity in zip(velocities[:-1], velocities[1:]):
            prev_speed = float(np.linalg.norm(prev_velocity))
            speed = float(np.linalg.norm(velocity))
            if prev_speed <= 1.0e-6 or speed <= 1.0e-6:
                continue
            cross = float(prev_velocity[0] * velocity[1] - prev_velocity[1] * velocity[0])
            dot = float(prev_velocity[0] * velocity[0] + prev_velocity[1] * velocity[1])
            yaws.append(abs(math.atan2(cross, dot)) / dt)
        if yaws:
            yaw_limit = max(math.radians(float(cfg.candidate_max_yaw_rate_deg)), 1.0e-6)
            yaw_penalty = float(np.mean(yaws) / yaw_limit)
    return 1.0 / (1.0 + speed_smoothness + acc_penalty + yaw_penalty)


def save_candidate_cache(path: str | Path, candidates: list[CandidateTrack], **audit: np.ndarray) -> None:
    """Lossless, pickle-free public-gate enumeration; never a top-k cache."""
    indices = np.asarray([[index for _, index in c.point_keys] for c in candidates], dtype=np.int32)
    if not candidates:
        indices = np.empty((0, 6), dtype=np.int32)
    np.savez_compressed(
        path, point_indices=indices,
        labels=np.asarray([c.label for c in candidates], dtype=np.int8),
        target_ids=np.asarray([c.target_id for c in candidates], dtype=np.int32),
        **audit,
    )


def load_candidate_cache(path: str | Path, scene: PaperScene) -> list[CandidateTrack]:
    with np.load(path, allow_pickle=False) as data:
        rows = data["point_indices"]
        labels, target_ids = data["labels"], data["target_ids"]
        return [CandidateTrack(
            np.stack([scene.points_by_frame[f][int(i)] for f, i in enumerate(row)]),
            np.asarray([scene.target_ids_by_frame[f][int(i)] for f, i in enumerate(row)], dtype=np.int64),
            tuple((f, int(i)) for f, i in enumerate(row)), int(label), int(target),
        ) for row, label, target in zip(rows, labels, target_ids)]
