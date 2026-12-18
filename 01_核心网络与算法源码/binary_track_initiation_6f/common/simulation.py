from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from binary_track_initiation_6f.common.config import BinaryExperimentConfig, LOCAL_HARD_PROTOCOLS


@dataclass(frozen=True)
class SimulatedScene:
    target_tracks: np.ndarray
    ghost_tracks: np.ndarray
    points_by_frame: tuple[np.ndarray, ...]
    target_ids_by_frame: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class PaperTrackSample:
    points: np.ndarray
    label: int
    speed: float
    speed_bin: int
    acc_by_step: np.ndarray
    yaw_rate_by_step_deg: np.ndarray


@dataclass(frozen=True)
class PaperScene:
    target_tracks: np.ndarray
    points_by_frame: tuple[np.ndarray, ...]
    target_ids_by_frame: tuple[np.ndarray, ...]
    scene_id: str = ""
    parent_scene_id: str = ""
    truth_tracks: np.ndarray | None = None
    initial_speeds: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    yaw_rate_deg: np.ndarray | None = None
    initial_headings_rad: np.ndarray | None = None
    speed_by_frame: np.ndarray | None = None
    heading_by_frame_rad: np.ndarray | None = None
    point_uids_by_frame: tuple[np.ndarray, ...] | None = None
    source_kind_by_frame: tuple[np.ndarray, ...] | None = None
    local_parent_target_ids_by_frame: tuple[np.ndarray, ...] | None = None
    local_kappa_by_frame: tuple[np.ndarray, ...] | None = None
    local_polar_offsets_by_frame: tuple[np.ndarray, ...] | None = None
    local_sampled_ranges_by_frame: tuple[np.ndarray, ...] | None = None
    clutter_lambda: float = 0.0
    local_mu: float = 0.0
    uniform_control: bool = False


def _square_generator_config(cfg: BinaryExperimentConfig):
    from dataset_v2.radar_dataset_v2 import DatasetConfig

    return DatasetConfig(
        area_m=float(cfg.region_size), frames=int(cfg.sequence_length), dt=float(cfg.dt),
        speed_bins=tuple(cfg.speed_bins),
        true_acc_range=(cfg.positive_acc_min, cfg.positive_acc_max),
        true_yaw_deg_range=(cfg.positive_yaw_min_deg, cfg.positive_yaw_max_deg),
        false_acc_range=(cfg.negative_acc_min, cfg.negative_acc_max),
        false_yaw_deg_range=(cfg.negative_yaw_min_deg, cfg.negative_yaw_max_deg),
        range_noise_std_m=cfg.range_noise_std, angle_noise_std_deg=cfg.angle_noise_std_deg,
        false_tracks=0,
    )


def generate_positive_track(rng: np.random.Generator, cfg: BinaryExperimentConfig) -> np.ndarray:
    speed = float(rng.uniform(cfg.positive_speed_min, cfg.positive_speed_max))
    acc = float(rng.uniform(cfg.positive_acc_min, cfg.positive_acc_max))
    yaw_rate = math.radians(float(rng.uniform(cfg.positive_yaw_min_deg, cfg.positive_yaw_max_deg)))
    heading = float(rng.uniform(-math.pi, math.pi))
    position = rng.uniform(0.2 * cfg.region_size, 0.8 * cfg.region_size, size=2).astype(np.float64)
    points = []
    for _ in range(cfg.sequence_length):
        noisy = position + rng.normal(0.0, cfg.measurement_noise_std, size=2)
        points.append(noisy)
        heading += yaw_rate * cfg.dt
        speed = max(1.0, speed + acc * cfg.dt)
        position = position + cfg.dt * speed * np.array([math.cos(heading), math.sin(heading)])
    return np.asarray(points, dtype=np.float32)


def generate_negative_track(rng: np.random.Generator, cfg: BinaryExperimentConfig) -> np.ndarray:
    speed = float(rng.uniform(cfg.positive_speed_min, cfg.positive_speed_max))
    heading = float(rng.uniform(-math.pi, math.pi))
    position = rng.uniform(0.2 * cfg.region_size, 0.8 * cfg.region_size, size=2).astype(np.float64)
    points = []
    for _ in range(cfg.sequence_length):
        noisy = position + rng.normal(0.0, cfg.measurement_noise_std, size=2)
        points.append(noisy)
        acc = float(rng.uniform(cfg.negative_acc_min, cfg.negative_acc_max))
        yaw_rate = math.radians(float(rng.uniform(cfg.negative_yaw_min_deg, cfg.negative_yaw_max_deg)))
        heading += yaw_rate * cfg.dt
        speed = max(1.0, speed + acc * cfg.dt)
        position = position + cfg.dt * speed * np.array([math.cos(heading), math.sin(heading)])
    return np.asarray(points, dtype=np.float32)


def generate_labeled_track(rng: np.random.Generator, cfg: BinaryExperimentConfig, label: int) -> np.ndarray:
    if int(label) == 1:
        return generate_positive_track(rng, cfg)
    return generate_negative_track(rng, cfg)


def generate_paper_track_sample(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    label: int,
    speed_bin_index: int | None = None,
    speed_range: tuple[float, float] | None = None,
) -> PaperTrackSample:
    if speed_bin_index is not None:
        speed_bin = int(speed_bin_index) % len(cfg.speed_bins)
        speed_min, speed_max = cfg.speed_bins[speed_bin]
    else:
        speed_bin = -1
        speed_min, speed_max = speed_range or (float(cfg.positive_speed_min), float(cfg.positive_speed_max))
    if cfg.scene_geometry == "square":
        from dataset_v2.radar_dataset_v2 import apply_polar_noise, sample_track

        square_cfg = _square_generator_config(cfg)
        sample = sample_track(rng, square_cfg, (speed_min, speed_max), int(label))
        return PaperTrackSample(
            points=apply_polar_noise(rng, square_cfg, sample.points).astype(np.float32),
            label=int(label), speed=sample.initial_speed, speed_bin=speed_bin,
            acc_by_step=sample.acceleration.astype(np.float32),
            yaw_rate_by_step_deg=sample.yaw_rate_deg.astype(np.float32),
        )
    if cfg.scene_geometry != "disk":
        raise ValueError(f"Unknown scene geometry: {cfg.scene_geometry}")
    speed0 = float(rng.uniform(speed_min, speed_max))
    heading0 = float(rng.uniform(-math.pi, math.pi))
    label_int = int(label)
    if label_int == 1:
        acc_values = np.full(
            int(cfg.sequence_length),
            float(rng.uniform(cfg.positive_acc_min, cfg.positive_acc_max)),
            dtype=np.float64,
        )
        yaw_values_deg = np.full(
            int(cfg.sequence_length),
            float(rng.uniform(cfg.positive_yaw_min_deg, cfg.positive_yaw_max_deg)),
            dtype=np.float64,
        )
    else:
        acc_values = rng.uniform(
            cfg.negative_acc_min,
            cfg.negative_acc_max,
            size=int(cfg.sequence_length),
        ).astype(np.float64)
        yaw_values_deg = rng.uniform(
            cfg.negative_yaw_min_deg,
            cfg.negative_yaw_max_deg,
            size=int(cfg.sequence_length),
        ).astype(np.float64)
    points = _generate_paper_points(rng, cfg, speed0, heading0, acc_values, yaw_values_deg)
    return PaperTrackSample(
        points=points.astype(np.float32),
        label=label_int,
        speed=speed0,
        speed_bin=speed_bin,
        acc_by_step=acc_values.astype(np.float32),
        yaw_rate_by_step_deg=yaw_values_deg.astype(np.float32),
    )


def generate_paper_scene(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    clutter_lambda: float,
) -> PaperScene:
    if cfg.local_clutter_protocol is not None:
        from dataset_v2.local_clutter_protocol import generate_local_scene, protocol_mus

        if cfg.local_clutter_protocol not in LOCAL_HARD_PROTOCOLS:
            raise ValueError(f"Unknown local clutter protocol: {cfg.local_clutter_protocol}")
        if cfg.local_clutter_mu not in protocol_mus(cfg.local_clutter_protocol):
            raise ValueError(f"Protocol {cfg.local_clutter_protocol} does not allow mu={cfg.local_clutter_mu}")
        # Compatibility only: deterministic versioned workflows supply parent indices directly.
        parent_index = int(rng.integers(0, np.iinfo(np.int64).max))
        return generate_local_scene(
            "development", clutter_lambda, parent_index, cfg.local_clutter_mu,
            seed=cfg.seed, cfg=cfg,
        )
    target_count = int(cfg.scene_eval_targets or cfg.num_targets)
    tracks = []
    speed_bins = tuple(cfg.speed_bins)
    for target_index in range(target_count):
        sample = generate_paper_track_sample(
            rng,
            cfg,
            label=1,
            speed_bin_index=target_index % len(speed_bins),
        )
        tracks.append(sample.points)
    target_tracks = np.stack(tracks, axis=0).astype(np.float32)
    points_by_frame = []
    target_ids_by_frame = []
    for frame_idx in range(int(cfg.sequence_length)):
        target_points = target_tracks[:, frame_idx, :]
        target_ids = np.arange(target_count, dtype=np.int64)
        clutter_count = int(rng.poisson(float(clutter_lambda)))
        if clutter_count > 0:
            if cfg.scene_geometry == "square":
                clutter = rng.uniform(0.0, float(cfg.region_size), size=(clutter_count, 2))
            else:
                clutter = _sample_uniform_radar_points(rng, int(clutter_count), float(cfg.radar_range_m))
            clutter_ids = np.full((clutter_count,), -1, dtype=np.int64)
            frame_points = np.concatenate([target_points, clutter], axis=0)
            frame_ids = np.concatenate([target_ids, clutter_ids], axis=0)
        else:
            frame_points = target_points
            frame_ids = target_ids
        points_by_frame.append(frame_points.astype(np.float32))
        target_ids_by_frame.append(frame_ids.astype(np.int64))
    return PaperScene(
        target_tracks=target_tracks,
        points_by_frame=tuple(points_by_frame),
        target_ids_by_frame=tuple(target_ids_by_frame),
    )


def generate_scene(rng: np.random.Generator, cfg: BinaryExperimentConfig, clutter_lambda: float) -> SimulatedScene:
    target_tracks = np.stack(
        [generate_positive_track(rng, cfg) for _ in range(int(cfg.num_targets))],
        axis=0,
    ).astype(np.float32)
    ghost_tracks = _generate_ghost_tracks(rng, cfg, target_tracks)
    points_by_frame = []
    target_ids_by_frame = []
    for frame_idx in range(int(cfg.sequence_length)):
        target_points = target_tracks[:, frame_idx, :]
        target_ids = np.arange(int(cfg.num_targets), dtype=np.int64)
        ghost_points = ghost_tracks[:, frame_idx, :] if ghost_tracks.size else np.empty((0, 2), dtype=np.float32)
        ghost_ids = np.full((ghost_points.shape[0],), -1, dtype=np.int64)
        clutter_count = int(rng.poisson(float(clutter_lambda)))
        if clutter_count > 0:
            clutter = rng.uniform(0.0, cfg.region_size, size=(clutter_count, 2)).astype(np.float32)
            clutter_ids = np.full((clutter_count,), -1, dtype=np.int64)
            frame_points = np.concatenate([target_points, ghost_points, clutter], axis=0)
            frame_ids = np.concatenate([target_ids, ghost_ids, clutter_ids], axis=0)
        else:
            frame_points = np.concatenate([target_points, ghost_points], axis=0)
            frame_ids = np.concatenate([target_ids, ghost_ids], axis=0)
        points_by_frame.append(frame_points.astype(np.float32))
        target_ids_by_frame.append(frame_ids)
    return SimulatedScene(
        target_tracks=target_tracks,
        ghost_tracks=ghost_tracks,
        points_by_frame=tuple(points_by_frame),
        target_ids_by_frame=tuple(target_ids_by_frame),
    )


def sample_true_candidate(scene: SimulatedScene, target_index: int) -> tuple[np.ndarray, np.ndarray]:
    target_id = int(target_index)
    ids = np.full((scene.target_tracks.shape[1],), target_id, dtype=np.int64)
    return scene.target_tracks[target_id].astype(np.float32), ids


def sample_false_candidate(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    scene: SimulatedScene,
) -> tuple[np.ndarray, np.ndarray]:
    if scene.ghost_tracks.size and float(rng.random()) < 0.55:
        ghost_index = int(rng.integers(0, scene.ghost_tracks.shape[0]))
        ids = np.full((scene.ghost_tracks.shape[1],), -1, dtype=np.int64)
        return scene.ghost_tracks[ghost_index].astype(np.float32), ids
    base_target = int(rng.integers(0, scene.target_tracks.shape[0]))
    points = scene.target_tracks[base_target].copy()
    ids = np.full((points.shape[0],), base_target, dtype=np.int64)
    replace_count = int(rng.integers(1, max(2, min(4, points.shape[0] + 1))))
    replace_frames = rng.choice(points.shape[0], size=replace_count, replace=False)
    for frame_idx in replace_frames:
        frame_points = scene.points_by_frame[int(frame_idx)]
        frame_ids = scene.target_ids_by_frame[int(frame_idx)]
        mask = frame_ids != base_target
        alternatives = frame_points[mask]
        alternative_ids = frame_ids[mask]
        if alternatives.shape[0] == 0:
            points[int(frame_idx)] = rng.uniform(0.0, cfg.region_size, size=2)
            ids[int(frame_idx)] = -1
            continue
        deltas = alternatives - scene.target_tracks[base_target, int(frame_idx), :]
        distances = np.linalg.norm(deltas, axis=1)
        near = np.where(distances <= float(cfg.false_replacement_radius))[0]
        choice_pool = near if near.size else np.asarray([int(np.argmin(distances))])
        choice = int(rng.choice(choice_pool))
        points[int(frame_idx)] = alternatives[choice]
        ids[int(frame_idx)] = int(alternative_ids[choice])
    return points.astype(np.float32), ids


def candidate_label_from_target_ids(target_ids: np.ndarray) -> int:
    first = int(target_ids[0])
    if first < 0:
        return 0
    return int(np.all(target_ids == first))


def _generate_ghost_tracks(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    target_tracks: np.ndarray,
) -> np.ndarray:
    count = int(cfg.num_targets) * int(cfg.ghost_tracks_per_target)
    if count <= 0:
        return np.empty((0, int(cfg.sequence_length), 2), dtype=np.float32)
    tracks = []
    for target_index in range(int(cfg.num_targets)):
        for _ in range(int(cfg.ghost_tracks_per_target)):
            tracks.append(_generate_ghost_track_near_target(rng, cfg, target_tracks[target_index]))
    return np.stack(tracks, axis=0).astype(np.float32)


def _generate_ghost_track_near_target(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    target_track: np.ndarray,
) -> np.ndarray:
    delta = target_track[1] - target_track[0]
    speed = max(1.0, float(np.linalg.norm(delta)) / float(cfg.dt))
    heading = float(math.atan2(delta[1], delta[0]) + math.radians(rng.uniform(-3.0, 3.0)))
    position = target_track[0].astype(np.float64) + rng.normal(0.0, cfg.ghost_position_noise_std, size=2)
    points = []
    for step in range(int(cfg.sequence_length)):
        noisy = position + rng.normal(0.0, cfg.measurement_noise_std, size=2)
        points.append(noisy.astype(np.float32))
        if step < int(cfg.sequence_length) - 1:
            acc = float(rng.uniform(cfg.negative_acc_min, cfg.negative_acc_max))
            yaw_rate = math.radians(float(rng.uniform(cfg.negative_yaw_min_deg, cfg.negative_yaw_max_deg)))
            heading += yaw_rate * float(cfg.dt)
            speed = max(1.0, speed + acc * float(cfg.dt))
            position = position + float(cfg.dt) * speed * np.array([math.cos(heading), math.sin(heading)])
    return np.asarray(points, dtype=np.float32)


def _generate_paper_points(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    speed0: float,
    heading0: float,
    acc_values: np.ndarray,
    yaw_values_deg: np.ndarray,
) -> np.ndarray:
    for _ in range(200):
        radius = float(rng.uniform(0.05 * cfg.radar_range_m, 0.55 * cfg.radar_range_m))
        angle = float(rng.uniform(-math.pi, math.pi))
        position0 = np.array([radius * math.cos(angle), radius * math.sin(angle)], dtype=np.float64)
        true_points = _propagate_paper_motion(cfg, position0, speed0, heading0, acc_values, yaw_values_deg)
        if float(np.linalg.norm(true_points, axis=1).max()) <= 0.98 * float(cfg.radar_range_m):
            return _apply_polar_measurement_noise(rng, cfg, true_points)
    clipped = _clip_points_to_radar_range(true_points, float(cfg.radar_range_m) * 0.98)
    return _apply_polar_measurement_noise(rng, cfg, clipped)


def _propagate_paper_motion(
    cfg: BinaryExperimentConfig,
    position0: np.ndarray,
    speed0: float,
    heading0: float,
    acc_values: np.ndarray,
    yaw_values_deg: np.ndarray,
) -> np.ndarray:
    position = position0.astype(np.float64).copy()
    speed = float(speed0)
    heading = float(heading0)
    points = []
    for step in range(int(cfg.sequence_length)):
        points.append(position.copy())
        if step >= int(cfg.sequence_length) - 1:
            continue
        yaw_rate = math.radians(float(yaw_values_deg[step]))
        heading += yaw_rate * float(cfg.dt)
        speed = max(1.0, speed + float(acc_values[step]) * float(cfg.dt))
        direction = np.array([math.cos(heading), math.sin(heading)], dtype=np.float64)
        position = position + float(cfg.dt) * speed * direction
    return np.asarray(points, dtype=np.float64)


def _apply_polar_measurement_noise(
    rng: np.random.Generator,
    cfg: BinaryExperimentConfig,
    true_points: np.ndarray,
) -> np.ndarray:
    noisy = []
    angle_std = math.radians(float(cfg.angle_noise_std_deg))
    for point in true_points:
        radius = float(np.linalg.norm(point))
        angle = float(math.atan2(point[1], point[0]))
        measured_radius = float(np.clip(radius + rng.normal(0.0, float(cfg.range_noise_std)), 0.0, float(cfg.radar_range_m)))
        measured_angle = angle + float(rng.normal(0.0, angle_std))
        noisy.append([measured_radius * math.cos(measured_angle), measured_radius * math.sin(measured_angle)])
    return _clip_points_to_radar_range(np.asarray(noisy, dtype=np.float64), float(cfg.radar_range_m))


def _clip_points_to_radar_range(points: np.ndarray, radar_range: float) -> np.ndarray:
    clipped = points.astype(np.float64).copy()
    radii = np.linalg.norm(clipped, axis=1)
    mask = radii > float(radar_range)
    if np.any(mask):
        clipped[mask] *= (float(radar_range) / radii[mask])[:, None]
    return clipped.astype(np.float32)


def _sample_uniform_radar_points(rng: np.random.Generator, count: int, radar_range: float) -> np.ndarray:
    radius = np.sqrt(rng.uniform(0.0, 1.0, size=count)) * float(radar_range)
    angle = rng.uniform(-math.pi, math.pi, size=count)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1).astype(np.float32)
