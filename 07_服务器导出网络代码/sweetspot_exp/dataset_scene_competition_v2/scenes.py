"""Deterministic square scenes and complete, batched motion-gate enumeration."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_true_tracks_v1.generate import SIDE, TIME, SPEED_EDGES, relative_tracks
# The historical pilot imports its sibling generator as a script.
sys.path.insert(0, str(ROOT / 'dataset_true_tracks_v1'))
from dataset_true_tracks_v1.pilot_geometry import sample_pair
sys.path.pop(0)
from binary_track_initiation_6f.common.config import BinaryExperimentConfig
from binary_track_initiation_6f.common.scene_eval import CandidateTrack, gate_max_radius
from binary_track_initiation_6f.common.simulation import PaperScene

LAYOUTS = ('random', 'cross30_60_90', 'formation')
CROSS_ANGLES = (30, 60, 90, 30, 60)
PAIR_COUNT = 5
LAMBDAS = (50, 100, 150, 200, 250)
ROLES = ('development', 'frontend_train', 'frontend_val', 'graph_train', 'graph_val', 'test')
KINDS = ('true', 'switch', 'mixed', 'clutter')
SEED = 20261214
CFG = BinaryExperimentConfig(
    protocol_name='paper6f_v2', scene_geometry='square', region_size=SIDE,
    radar_range_m=SIDE * np.sqrt(2), range_noise_std=20., angle_noise_std_deg=.1,
    sequence_length=6, feature_dim=11, dt=5., num_targets=25, scene_eval_targets=25,
    ghost_tracks_per_target=0, speed_bins=tuple(zip(SPEED_EDGES[:-1].tolist(), SPEED_EDGES[1:].tolist())),
    positive_speed_min=100., positive_speed_max=1100., positive_acc_min=-.5, positive_acc_max=4.5,
    positive_yaw_min_deg=-2., positive_yaw_max_deg=2.,
    gate_mode='range_scaled', gate_sigma_range_m=20., gate_sigma_angle_deg=.1,
    gate_speed_data_max=1212.5, gate_lateral_acc_cap=70., candidate_max_yaw_rate_deg=20.,
    candidate_position_slack_m=500., candidate_max_neighbors=None, scene_candidate_limit=None,
    train_samples=80000, val_samples=20000, test_samples=0, positive_train_samples=40000,
    negative_train_samples=40000, candidate_eval_positive_samples=10000,
    candidate_eval_negative_samples=10000, clutter_lambdas=LAMBDAS, seed=SEED,
)


def rng(role, index, component):
    return np.random.default_rng(np.random.SeedSequence([SEED, ROLES.index(role), index, component]))


def base_scene(role, index, layout, pair_count=PAIR_COUNT):
    g = rng(role, index, 0)
    speed_bin = g.permutation(np.repeat(np.arange(5), 5))
    speed = g.uniform(SPEED_EDGES[speed_bin], SPEED_EDGES[speed_bin+1])
    acc, yaw, heading = g.uniform(-.5, 4.5, 25), g.uniform(-2, 2, 25), g.uniform(-np.pi, np.pi, 25)
    rel = relative_tracks(speed, acc, yaw, heading)
    truth = rel + g.uniform(-rel.min(1), SIDE - rel.max(1))[:, None, :]
    ids, anchors, angles = [], [], []
    if layout != 'random':
        g = rng(role, index, 1)
        kinds = tuple(f'cross{CROSS_ANGLES[i % len(CROSS_ANGLES)]}' for i in range(pair_count)) if layout == LAYOUTS[1] else ('formation',) * pair_count
        for b, kind in zip(g.choice(5, pair_count, replace=False), kinds):
            pair = g.choice(np.flatnonzero(speed_bin == b), 2, replace=False)
            if kind == 'formation':
                s = speed[pair]
                gap = abs(s[1] - s[0])
                if gap > 35:
                    speed[pair] = s.mean() + (s-s.mean()) * 35/gap
            truth[pair], heading[pair], note = sample_pair(g, speed[pair], acc[pair], yaw[pair], kind)
            ids.append(pair)
            anchors.append(note['anchor_scan'] - 1)
            angles.append(note['heading_difference_deg'])
    n = rng(role, index, 2)
    rr = np.linalg.norm(truth, axis=-1) + n.normal(0, 20, (25, 6))
    theta = np.arctan2(truth[..., 1], truth[..., 0]) + np.deg2rad(n.normal(0, .1, (25, 6)))
    if np.any(rr <= 0) or np.any((truth < 0) | (truth > SIDE)):
        raise ValueError(f'Invalid base scene: {role}/{index}')
    obs = rr[..., None] * np.stack((np.cos(theta), np.sin(theta)), -1)
    return dict(truth=truth, obs=obs.astype(np.float32), speed_bin=speed_bin, speed=speed,
                acc=acc, yaw=yaw, heading=heading, pairs=np.array(ids, dtype=np.int16).reshape(-1, 2),
                anchors=np.array(anchors, dtype=np.int8), angles=np.array(angles))


def scene_frames(role, index, base, lam):
    """Nested λ increments, then a deterministic independent point permutation per frame."""
    if lam not in (0, *LAMBDAS):
        raise ValueError('Unsupported lambda')
    frames, labels = [], []
    for f in range(6):
        g = rng(role, index, 10 + f)
        parts = [base['obs'][:, f]]
        for _ in range(lam//50):
            parts.append(g.uniform(0, SIDE, (g.poisson(50), 2)).astype(np.float32))
        xy = np.concatenate(parts)
        target = np.concatenate((np.arange(25, dtype=np.int16), np.full(len(xy)-25, -1, dtype=np.int16)))
        p = rng(role, index, 20 + f).permutation(len(xy))
        frames.append(xy[p]); labels.append(target[p])
    return tuple(frames), tuple(labels)


def enumerate_indices(frames):
    """Same float32 displacements and range-scaled limits as common.scene_eval; no top-k."""
    radius = gate_max_radius(CFG)
    dt = CFG.dt
    omega = np.deg2rad(CFG.candidate_max_yaw_rate_deg)
    rows = np.arange(len(frames[0]), dtype=np.int16)[:, None]
    for f in range(1, 6):
        points = frames[f]
        disp = points[None] - frames[f-1][:, None]
        speed = np.linalg.norm(disp / dt, axis=-1)
        sig = np.hypot(CFG.gate_sigma_range_m, np.linalg.norm(points.astype(np.float64), axis=1) * np.deg2rad(CFG.gate_sigma_angle_deg))
        allowed = (speed.astype(np.float64) <= CFG.gate_speed_data_max + 3*np.sqrt(2)*sig/dt)
        allowed &= np.linalg.norm(points.astype(np.float64)[None] - frames[f-1].astype(np.float64)[:, None], axis=-1) <= radius
        src, dst = np.nonzero(allowed)
        width = np.bincount(src, minlength=len(frames[f-1])).max(initial=0)
        if not width or not len(rows):
            return np.empty((0, 6), dtype=np.int16)
        neighbor = np.full((len(frames[f-1]), width), -1, dtype=np.int16)
        starts = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
        rank = np.arange(len(src)) - np.repeat(starts, np.diff(np.r_[starts, len(src)]))
        neighbor[src, rank] = dst
        i, j = np.nonzero(neighbor[rows[:, -1]] >= 0)
        j = neighbor[rows[i, -1], j]
        if f >= 2:
            u = (frames[f-1][rows[i, -1]] - frames[f-2][rows[i, -2]]) / dt
            v = disp[rows[i, -1], j] / dt
            us = np.linalg.norm(u, axis=1).astype(np.float64)
            vs = np.linalg.norm(v, axis=1)
            acc = np.linalg.norm((v-u)/dt, axis=1).astype(np.float64)
            cross = (u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]).astype(np.float64)
            dot = (u[:, 0]*v[:, 0] + u[:, 1]*v[:, 1]).astype(np.float64)
            amax = CFG.positive_acc_max + np.minimum(us*omega, CFG.gate_lateral_acc_cap) + 3*np.sqrt(6)*sig[j]/dt**2
            ymax = omega + 3*np.sqrt(2)*sig[j]/(np.maximum(us, 1)*dt)
            keep = (acc <= amax) & ((us <= 1e-6) | (vs <= 1e-6) | (np.abs(np.arctan2(cross, dot))/dt <= ymax))
            i, j = i[keep], j[keep]
        rows = np.column_stack((rows[i], j))
        if len(rows) > 1_000_000:
            raise RuntimeError('Gate watchdog: no truncated result released')
    return rows


def label_rows(labels, rows):
    ids = np.column_stack([labels[f][rows[:, f]] for f in range(6)])
    clutter = ids < 0
    kind = np.where(clutter.all(1), 3, np.where(clutter.any(1), 2, np.where((ids == ids[:, :1]).all(1), 0, 1)))
    return ids, kind.astype(np.uint8)


def points_for(frames, rows):
    return np.stack([frames[f][rows[:, f]] for f in range(6)], axis=1)


def as_candidates(frames, labels, rows):
    ids, kinds = label_rows(labels, rows)
    return [CandidateTrack(x, y, tuple(enumerate(map(int, z))), int(k == 0), int(y[0]) if k == 0 else -1)
            for x, y, z, k in zip(points_for(frames, rows), ids, rows, kinds)]


def as_paper_scene(base, frames, labels):
    return PaperScene(base['obs'], frames, labels, truth_tracks=base['truth'])


def load_scene(path):
    """Read a prepared graph scene safely, preserving indices used by every candidate."""
    with np.load(path, allow_pickle=False) as f:
        cuts = f['offsets'][1:-1]
        frames = tuple(np.split(f['xy'], cuts)); labels = tuple(np.split(f['target_ids'], cuts))
        return frames, labels, f['candidates']


def iter_test_scenes(plan):
    """Replay the sealed test plan without fitting anything or writing test caches."""
    if plan['seed'] != SEED or plan['lambdas'] != list(LAMBDAS):
        raise ValueError('Test plan and generator differ')
    for index, layout in enumerate(plan['layouts']):
        base = base_scene('test', index, layout)
        for lam in LAMBDAS:
            frames, labels = scene_frames('test', index, base, lam)
            yield index, layout, lam, base, frames, labels, enumerate_indices(frames)
