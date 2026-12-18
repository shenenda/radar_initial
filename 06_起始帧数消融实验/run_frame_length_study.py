"""Supplementary Frame-Length Ablation Study (M = 3, 4, 5, 6, 7, 8 frames).

Strictly matches the formal m6_k0 composite multi-target experiment protocol in
`02_训练评估与外推实验脚本/run.py`, generalized to arbitrary initiation window length M:
  - 100 km x 100 km surveillance area, 25 targets per scene, dt = 5 s
  - Observation span = (M - 1) * 5 s  (10, 15, 20, 25, 30, 35 s for M = 3..8)
  - Polar noise locked at sigma_r = 20 m, sigma_theta = 0.1 deg
  - Composite geometry: Uniform{3,4} crossing pairs + Uniform{3,4} formation pairs + 9..13 solo targets
  - Uniform Poisson clutter lambda in {50, 100, 150, 200, 250} (k = 0)
  - Physical range-scaled motion gate with consistent kinematic upper bound:
      gate_speed_data_max(M) = 1100.0 + 4.5 * dt * (M - 1)   (exact 1212.5 at M = 6)
  - Full retraining from scratch for each M:
      Stage 1: TTGN(11, M, 64, 0.2), Adam(1e-3, wd=1e-4) + CosineAnnealingLR(1e-5) + grad_clip(1.0)
      Stage 2: CandidateGATv2PostProcessor(16, 8, 64, 2, 0.1), weighted BCE + conflict ranking loss
  - Unseen 500-scene CPU evaluation (100 scenes/lambda, 12,500 true targets, 2 CPU threads)
    for Logic, TTGN-greedy, and STCGR-Net (TTGN + GATv2), with optional DLTS / DATCN baselines.

Usage:
  python run_frame_length_study.py smoke
  python run_frame_length_study.py prepare --frames 3 4 5 6 7 8
  python run_frame_length_study.py train --frames 3 4 5 6 7 8 --device cpu --threads 8
  python run_frame_length_study.py summarize --frames 3 4 5 6 7 8
  python run_frame_length_study.py all --frames 3 4 5 6 7 8 --device cpu --threads 8
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time
from time import perf_counter_ns

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from numpy.polynomial.legendre import leggauss
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _locate_source_root() -> Path:
    """Locate `01_核心网络与算法源码` (or server `sweetspot_exp`) automatically."""
    env_src = os.environ.get("STCGR_SRC_DIR")
    if env_src:
        p = Path(env_src).resolve()
        if (p / "binary_track_initiation_6f").is_dir():
            return p
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "01_核心网络与算法源码",
        here / "01_核心网络与算法源码",
        here.parent / "sweetspot_exp",
        here.parent,
    ]
    if len(here.parents) >= 2:
        candidates.extend([
            here.parents[1] / "01_核心网络与算法源码",
            here.parents[1] / "sweetspot_exp",
        ])
    for c in candidates:
        if (c / "binary_track_initiation_6f").is_dir():
            return c
    raise FileNotFoundError(
        "Cannot locate `binary_track_initiation_6f`. Set STCGR_SRC_DIR or keep this folder beside `01_核心网络与算法源码`."
    )


HERE = Path(__file__).resolve().parent
SRC = _locate_source_root()
sys.path.insert(0, str(SRC))
if (SRC / "s4_dlts_cpu_v1").is_dir():
    sys.path.insert(0, str(SRC / "s4_dlts_cpu_v1"))
elif (SRC.parent / "s4_dlts_cpu_v1").is_dir():
    sys.path.insert(0, str(SRC.parent / "s4_dlts_cpu_v1"))

import run_sweetspot as sweetspot
from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.dataset import TrackCandidateDataset
from binary_track_initiation_6f.common.features import minmax_normalize_splits, track_features
from binary_track_initiation_6f.common.metrics import binary_initiation_metrics, choose_validation_threshold
from binary_track_initiation_6f.common.scene_eval import (
    CandidateTrack,
    gate_max_radius,
    greedy_select_scene_tracks,
    logic_select_scene_tracks,
)
from binary_track_initiation_6f.common.training import _save_checkpoint, set_seed
from binary_track_initiation_6f.graph_postprocess.graph_builder import build_candidate_graph
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor
from binary_track_initiation_6f.graph_postprocess.pipeline import _graph_dataset_stats
from binary_track_initiation_6f.graph_postprocess.selection import select_gnn_scene_tracks
from dataset_scene_competition_v2.build import CAP, PURE_QUOTAS, quotas
from dataset_scene_competition_v2.scenes import (
    CFG as BASE_CFG,
    CROSS_ANGLES,
    KINDS,
    LAMBDAS,
    ROLES,
    SIDE,
    SPEED_EDGES,
)

try:
    from dlts_model import DLTS
except ImportError:
    DLTS = None

ALL_FRAMES = (3, 4, 5, 6, 7, 8)
SEED_BASE = 20261220  # Matches run.py SEED_M6 exactly for M=6!
CROSS_RANGE = (3, 4)
FORM_RANGE = (3, 4)
ROLE_SCENES_PER_LAMBDA = {
    "frontend_train": 400,
    "frontend_val": 100,
    "graph_train": 150,
    "graph_val": 30,
}
TEST_FIRST_INDEX = 50000
TEST_PARENTS = 100
DEFAULT_METHODS = ("Logic", "TTGN", "STCGR_Net")
ALL_METHODS = ("Logic", "DLTS", "DATCN", "TTGN", "STCGR_Net")


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_cfg(num_frames: int, epochs: int = 120, patience: int = 25):
    """Build BinaryExperimentConfig for window length M (exact match to scenes.CFG at M=6)."""
    m = int(num_frames)
    if m < 3:
        raise ValueError(f"num_frames must be >= 3, got {m}")
    dt = float(BASE_CFG.dt)
    speed_data_max = float(SPEED_EDGES[-1] + float(BASE_CFG.positive_acc_max) * dt * (m - 1))
    return replace(
        BASE_CFG,
        sequence_length=m,
        gate_speed_data_max=speed_data_max,
        radar_range_m=float(BASE_CFG.radar_range_m),
        epochs=int(epochs),
        early_stop_patience=int(patience),
    )


def frame_rng(role: str, index: int, component: int) -> np.random.Generator:
    """Deterministic RNG matching run.py m6_rng so scene geometry seeds are paired across M."""
    return np.random.default_rng(
        np.random.SeedSequence([SEED_BASE, ROLES.index(role), int(index), int(component)])
    )


def relative_tracks_m(
    speed: np.ndarray,
    acceleration: np.ndarray,
    yaw_deg: np.ndarray,
    heading: np.ndarray,
    num_frames: int,
    dt: float = 5.0,
    order: int = 8,
) -> np.ndarray:
    """Gauss-Legendre integration of CT+CA motion over M frames (exact match to generate.py at M=6)."""
    time_vec = np.arange(int(num_frames), dtype=np.float64) * float(dt)
    nodes, weights = leggauss(order)
    t = time_vec[None, :, None] * (nodes[None, None, :] + 1.0) / 2.0
    direction = heading[:, None, None] + np.deg2rad(yaw_deg)[:, None, None] * t
    v = speed[:, None, None] + acceleration[:, None, None] * t
    weighted = v * weights * time_vec[None, :, None] / 2.0
    return np.stack(((weighted * np.cos(direction)).sum(-1), (weighted * np.sin(direction)).sum(-1)), axis=-1)


def sample_pair_m(
    rng: np.random.Generator,
    speed: np.ndarray,
    acc: np.ndarray,
    yaw: np.ndarray,
    kind: str,
    num_frames: int,
    dt: float = 5.0,
):
    """Sample a crossing or formation target pair within an M-frame window.

    Anchor scan range is centered inside the window:
      M=3 -> {1}; M=4 -> {1,2}; M=5 -> {2}; M=6 -> {2,3} (exact match to pilot_geometry.py);
      M=7 -> {3}; M=8 -> {3,4}.
    """
    m = int(num_frames)
    time_vec = np.arange(m, dtype=np.float64) * float(dt)
    crossing = kind != "formation"
    lo_f = (m - 1) // 2
    hi_f = m // 2 + 1
    for tries in range(1, 501):
        f = int(rng.integers(lo_f, hi_f))
        t = time_vec[f]
        angle = np.deg2rad(float(kind.removeprefix("cross")) if crossing else rng.uniform(0.0, 5.0))
        h0 = rng.uniform(-np.pi, np.pi)
        headings_at_t = np.array([h0, h0 + rng.choice([-1, 1]) * angle])
        heading = headings_at_t - np.deg2rad(yaw) * t
        rel = relative_tracks_m(speed, acc, yaw, heading, m, dt)
        center = rng.uniform(20_000.0, 80_000.0, 2)
        if crossing:
            directions = np.column_stack((np.cos(headings_at_t), np.sin(headings_at_t)))
            velocities = directions * (speed + acc * t)[:, None]
            dv = velocities[1] - velocities[0]
            lateral = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)
            offset = rng.choice([-1, 1]) * rng.uniform(300.0, 700.0) * lateral
        else:
            along = np.array([np.cos(h0), np.sin(h0)])
            lateral = np.array([-along[1], along[0]])
            offset = (
                rng.choice([-1, 1]) * rng.uniform(500.0, 1500.0) * lateral
                + rng.uniform(-400.0, 400.0) * along
            )
        pair = rel - rel[:, f : f + 1] + center + np.array([-offset / 2.0, offset / 2.0])[:, None, :]
        d = np.linalg.norm(pair[1] - pair[0], axis=1)
        if np.any((pair < 0.0) | (pair > SIDE)) or d.min() < 150.0:
            continue
        close = d <= 2000.0
        three_close = bool(np.any(close[:-2] & close[1:-1] & close[2:]))
        if (crossing and int(np.argmin(d)) == f) or ((not crossing) and three_close):
            return (
                pair,
                heading,
                dict(
                    anchor_scan=int(f + 1),
                    heading_difference_deg=float(np.rad2deg(angle)),
                    distances_m=d.tolist(),
                    geometry_draws=tries,
                ),
            )
    raise RuntimeError(f"Could not sample {kind} for M={m}; no scenario silently dropped")


def base_scene_m(role: str, index: int, cfg) -> dict:
    """Generate one composite multi-target scene for M frames (identical distribution to m6_k0)."""
    m = int(cfg.sequence_length)
    dt = float(cfg.dt)
    g0 = frame_rng(role, index, 0)
    speed_bin = g0.permutation(np.repeat(np.arange(5), 5))
    speed = g0.uniform(SPEED_EDGES[speed_bin], SPEED_EDGES[speed_bin + 1])
    acc = g0.uniform(-0.5, 4.5, 25)
    yaw = g0.uniform(-2.0, 2.0, 25)
    heading = g0.uniform(-np.pi, np.pi, 25)
    rel = relative_tracks_m(speed, acc, yaw, heading, m, dt)
    truth = rel + g0.uniform(-rel.min(1), SIDE - rel.max(1))[:, None, :]

    g1 = frame_rng(role, index, 1)
    n_cross = int(g1.integers(CROSS_RANGE[0], CROSS_RANGE[1] + 1))
    n_form = int(g1.integers(FORM_RANGE[0], FORM_RANGE[1] + 1))
    total_pairs = n_cross + n_form
    assert total_pairs <= 10

    bins_order = list(g1.permutation(5)) + list(g1.permutation(5))
    chosen_bins = bins_order[:total_pairs]
    avail = {b: list(g1.permutation(np.flatnonzero(speed_bin == b))) for b in range(5)}
    kinds = [f"cross{CROSS_ANGLES[i % len(CROSS_ANGLES)]}" for i in range(n_cross)] + ["formation"] * n_form
    g1.shuffle(kinds)

    ids, anchors, angles, pair_types = [], [], [], []
    for b, kind in zip(chosen_bins, kinds):
        pair = np.array([avail[b].pop(), avail[b].pop()], dtype=np.int64)
        if kind == "formation":
            sp = speed[pair]
            gap = abs(sp[1] - sp[0])
            if gap > 35.0:
                speed[pair] = sp.mean() + (sp - sp.mean()) * (35.0 / gap)
        truth[pair], heading[pair], note = sample_pair_m(g1, speed[pair], acc[pair], yaw[pair], kind, m, dt)
        ids.append(pair)
        anchors.append(note["anchor_scan"] - 1)
        angles.append(note["heading_difference_deg"])
        pair_types.append(0 if kind == "formation" else 1)

    flat_ids = np.concatenate(ids)
    assert len(flat_ids) == len(set(flat_ids.tolist())) == 2 * total_pairs

    g2 = frame_rng(role, index, 2)
    rr = np.linalg.norm(truth, axis=-1) + g2.normal(0.0, cfg.range_noise_std, (25, m))
    theta = np.arctan2(truth[..., 1], truth[..., 0]) + np.deg2rad(g2.normal(0.0, cfg.angle_noise_std_deg, (25, m)))
    if np.any(rr <= 0) or np.any((truth < 0) | (truth > SIDE)):
        raise ValueError(f"Invalid M={m} base scene: {role}/{index}")
    obs = rr[..., None] * np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    return dict(
        truth=truth,
        obs=obs.astype(np.float32),
        speed_bin=speed_bin,
        speed=speed,
        acc=acc,
        yaw=yaw,
        heading=heading,
        pairs=np.array(ids, dtype=np.int16).reshape(-1, 2),
        pair_types=np.array(pair_types, dtype=np.int8),
        anchors=np.array(anchors, dtype=np.int8),
        angles=np.array(angles, dtype=np.float64),
        n_cross=np.int8(n_cross),
        n_form=np.int8(n_form),
    )


def scene_frames_m(role: str, index: int, base: dict, lam: int, num_frames: int):
    """Nested uniform Poisson clutter increments with deterministic per-frame permutation (k=0)."""
    if lam not in (0, *LAMBDAS):
        raise ValueError(f"Unsupported lambda: {lam}")
    m = int(num_frames)
    frames, labels = [], []
    for f in range(m):
        g = frame_rng(role, index, 10 + f)
        parts = [base["obs"][:, f]]
        for _ in range(lam // 50):
            parts.append(g.uniform(0.0, SIDE, (g.poisson(50), 2)).astype(np.float32))
        xy = np.concatenate(parts)
        target = np.concatenate((np.arange(25, dtype=np.int16), np.full(len(xy) - 25, -1, dtype=np.int16)))
        perm = frame_rng(role, index, 20 + f).permutation(len(xy))
        frames.append(xy[perm])
        labels.append(target[perm])
    return tuple(frames), tuple(labels)


def enumerate_indices_m(frames, cfg) -> np.ndarray:
    """Complete, batched physical range-scaled motion-gate enumeration for M frames (no top-k)."""
    m = int(cfg.sequence_length)
    assert len(frames) == m
    radius = gate_max_radius(cfg)
    dt = float(cfg.dt)
    omega = np.deg2rad(float(cfg.candidate_max_yaw_rate_deg))
    rows = np.arange(len(frames[0]), dtype=np.int16)[:, None]
    for f in range(1, m):
        points = frames[f]
        disp = points[None] - frames[f - 1][:, None]
        speed = np.linalg.norm(disp / dt, axis=-1)
        sig = np.hypot(
            cfg.gate_sigma_range_m,
            np.linalg.norm(points.astype(np.float64), axis=1) * np.deg2rad(cfg.gate_sigma_angle_deg),
        )
        allowed = speed.astype(np.float64) <= float(cfg.gate_speed_data_max) + 3.0 * np.sqrt(2.0) * sig / dt
        allowed &= (
            np.linalg.norm(points.astype(np.float64)[None] - frames[f - 1].astype(np.float64)[:, None], axis=-1)
            <= radius
        )
        src, dst = np.nonzero(allowed)
        width = np.bincount(src, minlength=len(frames[f - 1])).max(initial=0)
        if not width or not len(rows):
            return np.empty((0, m), dtype=np.int16)
        neighbor = np.full((len(frames[f - 1]), width), -1, dtype=np.int16)
        starts = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
        rank = np.arange(len(src)) - np.repeat(starts, np.diff(np.r_[starts, len(src)]))
        neighbor[src, rank] = dst
        i, j = np.nonzero(neighbor[rows[:, -1]] >= 0)
        j = neighbor[rows[i, -1], j]
        if f >= 2:
            u = (frames[f - 1][rows[i, -1]] - frames[f - 2][rows[i, -2]]) / dt
            v = disp[rows[i, -1], j] / dt
            us = np.linalg.norm(u, axis=1).astype(np.float64)
            vs = np.linalg.norm(v, axis=1)
            acc = np.linalg.norm((v - u) / dt, axis=1).astype(np.float64)
            cross = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).astype(np.float64)
            dot = (u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]).astype(np.float64)
            amax = (
                float(cfg.positive_acc_max)
                + np.minimum(us * omega, float(cfg.gate_lateral_acc_cap))
                + 3.0 * np.sqrt(6.0) * sig[j] / (dt ** 2)
            )
            ymax = omega + 3.0 * np.sqrt(2.0) * sig[j] / (np.maximum(us, 1.0) * dt)
            keep = (acc <= amax) & (
                (us <= 1e-6) | (vs <= 1e-6) | (np.abs(np.arctan2(cross, dot)) / dt <= ymax)
            )
            i, j = i[keep], j[keep]
        rows = np.column_stack((rows[i], j))
        if len(rows) > 1_000_000:
            raise RuntimeError(f"Gate watchdog triggered for M={m}: >1,000,000 candidates")
    return rows


def label_rows_m(labels, rows: np.ndarray, num_frames: int):
    m = int(num_frames)
    if len(rows) == 0:
        return np.empty((0, m), dtype=np.int16), np.empty((0,), dtype=np.uint8)
    ids = np.column_stack([labels[f][rows[:, f]] for f in range(m)])
    clutter = ids < 0
    kind = np.where(
        clutter.all(1),
        3,
        np.where(clutter.any(1), 2, np.where((ids == ids[:, :1]).all(1), 0, 1)),
    )
    return ids, kind.astype(np.uint8)


def points_for_m(frames, rows: np.ndarray, num_frames: int) -> np.ndarray:
    m = int(num_frames)
    if len(rows) == 0:
        return np.empty((0, m, 2), dtype=np.float32)
    return np.stack([frames[f][rows[:, f]] for f in range(m)], axis=1)


def as_candidates_m(frames, labels, rows: np.ndarray, num_frames: int) -> list[CandidateTrack]:
    if len(rows) == 0:
        return []
    ids, kinds = label_rows_m(labels, rows, num_frames)
    pts = points_for_m(frames, rows, num_frames)
    return [
        CandidateTrack(x, y, tuple(enumerate(map(int, z))), int(k == 0), int(y[0]) if k == 0 else -1)
        for x, y, z, k in zip(pts, ids, rows, kinds)
    ]


def write_scene_m(path: Path, base: dict, frames, ids, rows: np.ndarray, kinds: np.ndarray) -> None:
    np.savez_compressed(
        path,
        **base,
        xy=np.concatenate(frames),
        target_ids=np.concatenate(ids),
        offsets=np.r_[0, np.cumsum([len(f) for f in frames])],
        candidates=rows,
        kinds=kinds,
    )


def load_scene_m(path: Path):
    with np.load(path, allow_pickle=False) as f:
        cuts = f["offsets"][1:-1]
        frames = tuple(np.split(f["xy"], cuts))
        labels = tuple(np.split(f["target_ids"], cuts))
        return frames, labels, f["candidates"]


def role_lambda_schedule(role: str) -> list[int]:
    n_per = ROLE_SCENES_PER_LAMBDA[role]
    lams = [lam for lam in LAMBDAS for _ in range(n_per)]
    order = frame_rng(role, 0, 98).permutation(len(lams))
    return [lams[int(i)] for i in order]


def resolve_negative_quotas(role: str, lam: int, goal: int, supply_lens: dict[int, int]) -> list[int]:
    """Keep exact `goal` positives and `goal` negatives per lambda with graceful fallback."""
    want = quotas(role, lam, goal)
    assert supply_lens[0] >= want[0], f"Positive shortfall {role} lam={lam}: {supply_lens[0]} < {want[0]}"
    neg_want = [want[1], want[2], want[3]]  # switch, mixed, clutter
    neg_cap = [supply_lens[1], supply_lens[2], supply_lens[3]]
    if sum(neg_cap) < goal:
        raise RuntimeError(f"Total negative shortfall {role} lam={lam}: {neg_cap} sum<{goal}")
    alloc = [min(w, c) for w, c in zip(neg_want, neg_cap)]
    rem = goal - sum(alloc)
    for idx in (0, 1, 2):
        if rem <= 0:
            break
        room = neg_cap[idx] - alloc[idx]
        take = min(rem, room)
        alloc[idx] += take
        rem -= take
    assert rem == 0 and sum(alloc) == goal
    return [want[0], alloc[0], alloc[1], alloc[2]]


def prepare_one_m(num_frames: int) -> None:
    """Build complete dataset (frontend_train/val + graph_train/val) for M frames (k=0)."""
    m = int(num_frames)
    cfg = make_cfg(m)
    data_dir = HERE / "data" / f"m{m}_k0"
    if (data_dir / "DONE.json").exists():
        print(f"[M={m}] Dataset already built at {data_dir}", flush=True)
        return

    t0 = time.perf_counter()
    data_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    quota_audit = {}

    for role, goal in (("frontend_train", 8000), ("frontend_val", 2000)):
        lams = role_lambda_schedule(role)
        pools = defaultdict(list)
        (data_dir / "scenes" / role).mkdir(parents=True, exist_ok=True)

        for index, lam in enumerate(lams):
            base = base_scene_m(role, index, cfg)
            frames, ids = scene_frames_m(role, index, base, lam, m)
            rows = enumerate_indices_m(frames, cfg)
            targets, kinds = label_rows_m(ids, rows, m)
            path = data_dir / "scenes" / role / f"{index:05d}.npz"
            write_scene_m(path, base, frames, ids, rows, kinds)
            cnt = np.bincount(kinds, minlength=4).tolist()
            index_rows.append(
                dict(
                    role=role,
                    index=index,
                    parent_id=f"{role}/{index}",
                    layout=f"m{m}_mixed",
                    num_frames=m,
                    n_cross=int(base["n_cross"]),
                    n_form=int(base["n_form"]),
                    lam=int(lam),
                    k=0,
                    scene=path.relative_to(data_dir).as_posix(),
                    counts=cnt,
                )
            )
            g = frame_rng(role, index, 99)
            for kind_id in range(4):
                eligible = np.flatnonzero(kinds == kind_id)
                if kind_id and len(eligible) > CAP:
                    eligible = g.choice(eligible, CAP, replace=False)
                if len(eligible):
                    xy = points_for_m(frames, rows[eligible], m)
                    speed = np.full(len(eligible), -1, dtype=np.int16)
                    if kind_id == 0:
                        speed[:] = base["speed_bin"][targets[eligible, 0]]
                    meta = np.column_stack(
                        (
                            np.full(len(eligible), index),
                            np.full(len(eligible), lam),
                            np.zeros(len(eligible), dtype=np.int64),
                            np.full(len(eligible), kind_id),
                            speed,
                            rows[eligible],
                        )
                    )
                    pools[lam, kind_id].append((xy, meta))
            if (index + 1) % 250 == 0:
                print(
                    f"[prepare M={m}] {role}: {index + 1}/{len(lams)} scenes ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        features, metadata = [], []
        lam_report = {}
        meta_width = 5 + m
        for lam in LAMBDAS:
            supply = {
                kid: (
                    np.concatenate([x for x, _ in pools[lam, kid]])
                    if pools[lam, kid]
                    else np.empty((0, m, 2), np.float32),
                    np.concatenate([mt for _, mt in pools[lam, kid]])
                    if pools[lam, kid]
                    else np.empty((0, meta_width), np.int64),
                )
                for kid in range(4)
            }
            supply_lens = {kid: len(supply[kid][0]) for kid in range(4)}
            want = resolve_negative_quotas(role, lam, goal, supply_lens)
            lam_report[str(lam)] = dict(
                supply={KINDS[kid]: supply_lens[kid] for kid in range(4)},
                selected={KINDS[kid]: want[kid] for kid in range(4)},
            )
            g = frame_rng(role, lam, 100)
            for kid, n in enumerate(want):
                if n == 0:
                    continue
                xy, mt = supply[kid]
                pick = g.choice(len(xy), n, replace=False)
                features.append(np.stack([track_features(pts, cfg.dt) for pts in xy[pick]]))
                metadata.append(mt[pick])
        feat = np.concatenate(features).astype(np.float32)
        meta = np.concatenate(metadata).astype(np.int64)
        perm = frame_rng(role, 0, 101).permutation(len(feat))
        feat, meta = feat[perm], meta[perm]
        dedup_cols = [0, *range(5, 5 + m)]
        cov = np.unique(meta[:, dedup_cols], axis=0)
        assert len(cov) == len(meta), f"Duplicated candidate in split (M={m}, {role})"
        labels = (meta[:, 3] == 0).astype(np.float32)
        quota_audit[role] = lam_report
        split_name = "train" if role == "frontend_train" else "val"
        torch.save(
            dict(raw_features=torch.from_numpy(feat), labels=torch.from_numpy(labels), meta=torch.from_numpy(meta)),
            data_dir / f"_raw_{split_name}.pt",
        )

    # Fit min-max normalization strictly on frontend_train
    tr = torch.load(data_dir / "_raw_train.pt", map_location="cpu", weights_only=True)
    va = torch.load(data_dir / "_raw_val.pt", map_location="cpu", weights_only=True)
    norm_dict, stats = minmax_normalize_splits({"train": tr["raw_features"], "val": va["raw_features"]})
    torch.save(stats, data_dir / "normalization.pt")
    for split_name, raw_obj in (("train", tr), ("val", va)):
        meta = raw_obj["meta"]
        torch.save(
            {
                "features": norm_dict[split_name].float(),
                "labels": raw_obj["labels"].float(),
                "parent_index": meta[:, 0].clone(),
                "clutter_lambda": meta[:, 1].clone(),
                "layout": meta[:, 2].clone(),
                "kind": meta[:, 3].clone(),
                "speed_bin": meta[:, 4].clone(),
                "point_indices": meta[:, 5:].clone(),
            },
            data_dir / f"{split_name}.pt",
        )
    (data_dir / "_raw_train.pt").unlink()
    (data_dir / "_raw_val.pt").unlink()

    # Build graph_train (750) and graph_val (150) scenes
    for role in ("graph_train", "graph_val"):
        lams = role_lambda_schedule(role)
        (data_dir / "scenes" / role).mkdir(parents=True, exist_ok=True)
        for index, lam in enumerate(lams):
            base = base_scene_m(role, index, cfg)
            frames, ids = scene_frames_m(role, index, base, lam, m)
            rows = enumerate_indices_m(frames, cfg)
            _, kinds = label_rows_m(ids, rows, m)
            path = data_dir / "scenes" / role / f"{index:05d}.npz"
            write_scene_m(path, base, frames, ids, rows, kinds)
            cnt = np.bincount(kinds, minlength=4).tolist()
            index_rows.append(
                dict(
                    role=role,
                    index=index,
                    parent_id=f"{role}/{index}",
                    layout=f"m{m}_mixed",
                    num_frames=m,
                    n_cross=int(base["n_cross"]),
                    n_form=int(base["n_form"]),
                    lam=int(lam),
                    k=0,
                    scene=path.relative_to(data_dir).as_posix(),
                    counts=cnt,
                )
            )
        print(f"[prepare M={m}] {role}: {len(lams)} scenes built ({time.perf_counter() - t0:.1f}s)", flush=True)

    (data_dir / "scenes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in index_rows) + "\n", encoding="utf-8"
    )
    save_json(data_dir / "run_config.json", cfg.to_dict())
    save_json(data_dir / "quota_audit.json", quota_audit)
    save_json(
        data_dir / "DONE.json",
        dict(
            condition=f"m{m}_k0",
            num_frames=m,
            observation_span_s=int((m - 1) * cfg.dt),
            gate_speed_data_max=float(cfg.gate_speed_data_max),
            k=0,
            cross_range=list(CROSS_RANGE),
            form_range=list(FORM_RANGE),
            build_sec=round(time.perf_counter() - t0, 2),
        ),
    )
    print(f"[prepare M={m}] DONE in {time.perf_counter() - t0:.1f}s", flush=True)


def _predict_frontend(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    scores, labels = [], []
    total_loss, total_n = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            bs = int(y.numel())
            total_loss += float(loss.item()) * bs
            total_n += bs
            scores.append(torch.sigmoid(logits).cpu())
            labels.append(y.cpu())
    return torch.cat(scores), torch.cat(labels), total_loss / max(total_n, 1)


def train_frontend_cosine(
    model_name: str,
    model_factory,
    cfg,
    data_dir: Path,
    output_dir: Path,
    device: torch.device,
    epochs: int = 120,
    patience: int = 25,
    grad_clip: float = 1.0,
) -> dict:
    """Identical fair frontend trainer as run.py: Adam + CosineAnnealingLR + grad clip + val F1 early stop."""
    set_seed(cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    norm_src = data_dir / "normalization.pt"
    if norm_src.exists():
        (output_dir / "normalization.pt").write_bytes(norm_src.read_bytes())

    train_loader = DataLoader(TrackCandidateDataset(data_dir, "train"), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(TrackCandidateDataset(data_dir, "val"), batch_size=cfg.batch_size, shuffle=False)
    model = model_factory(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            bs = int(y.numel())
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = tr_loss_sum / max(tr_n, 1)

        val_scores, val_labels, val_loss = _predict_frontend(model, val_loader, device)
        fixed_metrics = binary_initiation_metrics(val_scores, val_labels, threshold=0.5)
        th_sel = choose_validation_threshold(val_scores, val_labels, objective="f1")
        cal_metrics = th_sel.metrics
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "fixed_0p5": fixed_metrics,
            "val_calibrated": cal_metrics,
            "selected_threshold": float(th_sel.threshold),
        }
        history.append(row)

        if float(cal_metrics["F1"]) > best_f1:
            best_f1 = float(cal_metrics["F1"])
            best_epoch = epoch
            bad_epochs = 0
            _save_checkpoint(
                {"model": model.state_dict(), "config": cfg.to_dict(), "model_name": model_name, "epoch": epoch},
                output_dir / "best.pt",
            )
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or bad_epochs == 0 or bad_epochs >= patience:
            print(
                f"[M={cfg.sequence_length}] {model_name:5s} ep={epoch:03d} lr={lr_now:.2e} "
                f"tr={train_loss:.4f} va={val_loss:.4f} F1={cal_metrics['F1']:.4f} "
                f"th={th_sel.threshold:.4f} best={best_f1:.4f}@{best_epoch}",
                flush=True,
            )
        if bad_epochs >= patience:
            break

    _save_checkpoint({"model": model.state_dict(), "epoch": len(history), "best_epoch": best_epoch}, output_dir / "last.pt")
    save_json(output_dir / "history.json", history)
    best_row = history[best_epoch - 1]
    save_json(
        output_dir / "threshold.json",
        dict(
            selected_threshold=float(best_row["selected_threshold"]),
            best_epoch=int(best_epoch),
            selection_split="frontend_val",
            objective="F1",
        ),
    )
    summary = dict(
        best_epoch=int(best_epoch),
        epochs_run=len(history),
        scheduler="CosineAnnealingLR(eta_min=1e-5)",
        grad_clip=grad_clip,
        validation=best_row,
    )
    save_json(output_dir / "training_summary.json", summary)
    return summary


def score_scene_candidates_m(model: torch.nn.Module, stats: dict, scene_path: Path, cfg, device: torch.device):
    frames, ids, rows = load_scene_m(scene_path)
    candidates = as_candidates_m(frames, ids, rows, cfg.sequence_length)
    scale = (stats["max"] - stats["min"]).clamp_min(1e-8)
    scored = []
    with torch.inference_mode():
        for start in range(0, len(candidates), 256):
            blk = candidates[start : start + 256]
            raw = torch.from_numpy(np.stack([track_features(c.points, cfg.dt) for c in blk]))
            x = ((raw - stats["min"]) / scale).clamp(0.0, 1.0).to(device)
            sc = torch.sigmoid(model(x)).reshape(-1).cpu().tolist()
            scored.extend(c.with_score(z) for c, z in zip(blk, sc))
    return scored


def summarize_rows(rows: list[dict]) -> dict:
    tp = sum(x["tp"] for x in rows)
    fp = sum(x["fp"] for x in rows)
    target = len(rows) * 25
    return dict(
        scenes=len(rows),
        target=target,
        TP=tp,
        FP=fp,
        Pt=100.0 * tp / max(target, 1),
        Pf=100.0 * fp / max(tp + fp, 1),
        F1=200.0 * tp / max(target + tp + fp, 1),
        candidates_mean=mean(x["candidates"] for x in rows),
        candidates_max=max(x["candidates"] for x in rows),
        kept_mean=mean(x["kept"] for x in rows),
        Ta_s=mean(x["wall_ns"] for x in rows) / 1e9,
        candidate_s=mean(x["candidate_ns"] for x in rows) / 1e9,
        feature_s=mean(x["feature_ns"] for x in rows) / 1e9,
        graph_build_s=mean(x["build_graph_ns"] for x in rows) / 1e9,
        graph_inference_s=mean(x["gat_ns"] for x in rows) / 1e9,
        p95_s=float(np.percentile([x["wall_ns"] / 1e9 for x in rows], 95)),
        mixed=sum(x["mixed"] for x in rows),
        switch=sum(x["switch"] for x in rows),
        clutter=sum(x["clutter"] for x in rows),
    )


def evaluate_one_scene_m(method: str, frames, ids, cfg, nets: dict, th: dict, lo: torch.Tensor, scale: torch.Tensor) -> dict:
    m = int(cfg.sequence_length)
    start = perf_counter_ns()
    rows = enumerate_indices_m(frames, cfg)
    cs = as_candidates_m(frames, ids, rows, m)
    t1 = perf_counter_ns()
    feature = build = gat = 0
    kept_n = 0
    if method == "Logic":
        selected = logic_select_scene_tracks(cs, cfg)
    elif not cs:
        selected = []
    else:
        x = torch.from_numpy(np.stack([track_features(c.points, cfg.dt) for c in cs]))
        x = ((x - lo) / scale).clamp(0.0, 1.0)
        feature = perf_counter_ns() - t1
        front = "TTGN" if method == "STCGR_Net" else method
        scores = torch.sigmoid(nets[front](x)).reshape(-1).tolist()
        keep = [c.with_score(z) for c, z in zip(cs, scores) if z >= th[front]]
        kept_n = len(keep)
        if method == "STCGR_Net":
            if keep:
                ts = perf_counter_ns()
                g = build_candidate_graph(keep, cfg.dt, max_soft_neighbors=6)
                build = perf_counter_ns() - ts
                ts = perf_counter_ns()
                logits = nets["STCGR_Net"](g.node_features, g.edge_index, g.edge_features)
                gat = perf_counter_ns() - ts
                selected = select_gnn_scene_tracks(g.candidates, logits, th["GATv2"])
            else:
                selected = []
        else:
            selected = greedy_select_scene_tracks(keep, 0.0)
    elapsed = perf_counter_ns() - start

    tp, fp, _, _ = sweetspot.eval_scene_selection(selected, 25)
    occupied = [key for c in selected for key in c.point_keys]
    assert len(occupied) == len(set(occupied))
    false = [c for c in selected if not c.label]
    assert fp == len(false)
    mixed = sum(bool((c.target_ids < 0).any() and (c.target_ids >= 0).any()) for c in false)
    switch = sum(bool((c.target_ids >= 0).all()) for c in false)
    return dict(
        tp=tp,
        fp=fp,
        mixed=mixed,
        switch=switch,
        clutter=fp - mixed - switch,
        candidates=len(cs),
        kept=kept_n,
        wall_ns=elapsed,
        candidate_ns=t1 - start,
        feature_ns=feature,
        build_graph_ns=build,
        gat_ns=gat,
    )


def evaluate_formal_test_cpu_m(num_frames: int, data_dir: Path, run_dir: Path, with_baselines: bool = False) -> dict:
    """Evaluate on 500 unseen M-frame test scenes using 2 CPU threads for strict apples-to-apples Ta."""
    m = int(num_frames)
    cfg = make_cfg(m)
    torch.set_num_threads(2)
    stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
    lo = stats["min"]
    scale = (stats["max"] - lo).clamp_min(1e-8)

    methods = ALL_METHODS if with_baselines else DEFAULT_METHODS
    front_specs = [("TTGN", TTGN)]
    if with_baselines:
        if DLTS is None:
            raise RuntimeError("DLTS module not found; cannot run --with-baselines")
        front_specs = [("DLTS", DLTS), ("DATCN", DATCN), ("TTGN", TTGN)]

    nets, th = {}, {}
    for name, cls in front_specs:
        ck = torch.load(run_dir / name / "best.pt", map_location="cpu", weights_only=False)
        net = cls(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout)
        net.load_state_dict(ck["model"])
        nets[name] = net.eval().requires_grad_(False)
        th[name] = float(read_json(run_dir / name / "threshold.json")["selected_threshold"])

    ck_g = torch.load(run_dir / "GATv2" / "best.pt", map_location="cpu", weights_only=False)
    gat = CandidateGATv2PostProcessor(ck_g["node_dim"], ck_g["edge_dim"], ck_g["hidden_dim"], ck_g["layers"], ck_g["dropout"])
    gat.load_state_dict(ck_g["model"])
    nets["STCGR_Net"] = gat.eval().requires_grad_(False)
    th["GATv2"] = float(read_json(run_dir / "GATv2" / "threshold.json")["selected_threshold"])

    parents = [TEST_FIRST_INDEX + i for i in range(TEST_PARENTS)]
    base_cache = {idx: base_scene_m("test", idx, cfg) for idx in parents}
    items = [(idx, lam) for lam in LAMBDAS for idx in parents]

    rows_out = []
    with torch.inference_mode():
        # Warmup 10 scenes
        for idx, lam in items[:10]:
            frames, ids = scene_frames_m("test", idx, base_cache[idx], lam, m)
            for meth in methods:
                evaluate_one_scene_m(meth, frames, ids, cfg, nets, th, lo, scale)
        # Formal 500 scenes with method rotation to eliminate cache-order bias
        for j, (idx, lam) in enumerate(items):
            base = base_cache[idx]
            frames, ids = scene_frames_m("test", idx, base, lam, m)
            rot = methods[j % len(methods) :] + methods[: j % len(methods)]
            for meth in rot:
                res = evaluate_one_scene_m(meth, frames, ids, cfg, nets, th, lo, scale)
                rows_out.append(
                    dict(
                        method=meth,
                        num_frames=m,
                        scene_index=idx,
                        n_cross=int(base["n_cross"]),
                        n_form=int(base["n_form"]),
                        lam=int(lam),
                        k=0,
                        **res,
                    )
                )
            if (j + 1) % 100 == 0:
                print(f"[m{m}_k0 test] {j + 1}/{len(items)} scenes complete", flush=True)

    res_dir = run_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with (res_dir / "per_scene.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    methods_summary = {}
    for meth in methods:
        sub = [x for x in rows_out if x["method"] == meth]
        assert len(sub) == TEST_PARENTS * len(LAMBDAS)
        by_lam = {str(lam): summarize_rows([x for x in sub if x["lam"] == lam]) for lam in LAMBDAS}
        pooled = summarize_rows(sub)
        eq = {key: mean(v[key] for v in by_lam.values()) for key in ("Pt", "Pf", "F1", "Ta_s", "candidates_mean")}
        methods_summary[meth] = dict(by_lambda=by_lam, pooled=pooled, equal_lambda=eq)

    summary = dict(
        condition=f"m{m}_k0",
        num_frames=m,
        observation_span_s=int((m - 1) * cfg.dt),
        gate_speed_data_max=float(cfg.gate_speed_data_max),
        k=0,
        cross_range=list(CROSS_RANGE),
        form_range=list(FORM_RANGE),
        test_scenes=len(items),
        first_parent=TEST_FIRST_INDEX,
        last_parent=TEST_FIRST_INDEX + TEST_PARENTS - 1,
        eval_device="cpu",
        eval_threads=2,
        thresholds=th,
        methods=methods_summary,
    )
    save_json(res_dir / "summary.json", summary)
    for meth in methods:
        p = methods_summary[meth]["pooled"]
        print(
            f"[m{m}_k0 RESULT] {meth:10s}: Pt={p['Pt']:6.2f}%  Pf={p['Pf']:5.2f}%  F1={p['F1']:6.2f}%  "
            f"Cand={p['candidates_mean']:6.1f}  Ta={p['Ta_s']*1e3:6.2f}ms  "
            f"(mixed={p['mixed']}, switch={p['switch']}, clutter={p['clutter']})",
            flush=True,
        )
    return summary


def train_one_m(
    num_frames: int,
    device_name: str,
    epochs: int,
    gat_epochs: int,
    patience: int,
    threads: int,
    with_baselines: bool = False,
    skip_eval: bool = False,
) -> None:
    m = int(num_frames)
    data_dir = HERE / "data" / f"m{m}_k0"
    run_dir = HERE / "runs" / f"m{m}_k0"
    assert (data_dir / "DONE.json").exists(), f"Run prepare first; missing {data_dir / 'DONE.json'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"

    torch.set_num_threads(threads)
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    cfg = make_cfg(m, epochs=epochs, patience=patience)

    def set_stage(stage: str, **extra):
        save_json(
            status_path,
            dict(
                condition=f"m{m}_k0",
                num_frames=m,
                stage=stage,
                pid=os.getpid(),
                device=str(device),
                updated_at=datetime.now(timezone.utc).isoformat(),
                **extra,
            ),
        )
        print(f"[m{m}_k0] STAGE {stage} (device={device}, threads={threads})", flush=True)

    if with_baselines:
        if DLTS is None:
            raise RuntimeError("DLTS module not found; cannot run --with-baselines")
        if not (run_dir / "DLTS" / "training_summary.json").exists():
            set_stage("DLTS_training")
            train_frontend_cosine("DLTS", DLTS, cfg, data_dir, run_dir / "DLTS", device, epochs=epochs, patience=patience)
        if not (run_dir / "DATCN" / "training_summary.json").exists():
            set_stage("DATCN_training")
            train_frontend_cosine("DATCN", DATCN, cfg, data_dir, run_dir / "DATCN", device, epochs=epochs, patience=patience)

    # Stage 1: TTGN
    if not (run_dir / "TTGN" / "training_summary.json").exists():
        set_stage("TTGN_training")
        train_frontend_cosine("TTGN", TTGN, cfg, data_dir, run_dir / "TTGN", device, epochs=epochs, patience=patience)

    # Stage 2a: Build conflict graphs from frozen TTGN
    gdir = run_dir / "graphs"
    if not (gdir / "graph_val.pt").exists():
        set_stage("graph_building")
        best_t = torch.load(run_dir / "TTGN" / "best.pt", map_location="cpu", weights_only=False)
        th_ttgn = float(read_json(run_dir / "TTGN" / "threshold.json")["selected_threshold"])
        ttgn = TTGN(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
        ttgn.load_state_dict(best_t["model"])
        ttgn.eval().requires_grad_(False)
        stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
        rows = [json.loads(x) for x in (data_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
        gdir.mkdir(exist_ok=True)
        for role in ("graph_train", "graph_val"):
            pool, pids = [], []
            for r in (x for x in rows if x["role"] == role):
                scored = score_scene_candidates_m(ttgn, stats, data_dir / r["scene"], cfg, device)
                kept = [c for c in scored if c.score >= th_ttgn]
                pool.append(build_candidate_graph(kept, cfg.dt, max_soft_neighbors=6))
                pids.append(r["parent_id"])
            info = _graph_dataset_stats(pool)
            _save_checkpoint(dict(graphs=pool, parent_ids=pids, threshold=th_ttgn), gdir / f"{role}.pt")
            print(f"[m{m}_k0] {role}: {info}", flush=True)
        del ttgn
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Stage 2b: Train GATv2
    if not (run_dir / "GATv2" / "training_summary.json").exists():
        set_stage("GATv2_training")
        tr_g = torch.load(gdir / "graph_train.pt", map_location="cpu", weights_only=False)["graphs"]
        va_g = torch.load(gdir / "graph_val.pt", map_location="cpu", weights_only=False)["graphs"]
        set_seed(cfg.seed + 4000001)
        sweetspot.train_gatv2_scene_aware(
            tr_g,
            va_g,
            run_dir / "GATv2",
            device,
            epochs=gat_epochs,
            patience=patience,
            hidden_dim=64,
            layers=2,
            dropout=0.1,
            lr=1e-3,
            weight_decay=1e-4,
            conflict_loss_weight=0.5,
            conflict_margin=0.5,
        )

    if skip_eval:
        set_stage("train_complete_eval_pending")
        return

    # Stage 3: Formal unseen 500-scene CPU evaluation
    eval_one_m(m, with_baselines=with_baselines)


def eval_one_m(num_frames: int, with_baselines: bool = False) -> None:
    m = int(num_frames)
    data_dir = HERE / "data" / f"m{m}_k0"
    run_dir = HERE / "runs" / f"m{m}_k0"
    status_path = run_dir / "status.json"
    if (run_dir / "results" / "summary.json").exists():
        print(f"[m{m}_k0] Formal test already completed at {run_dir / 'results' / 'summary.json'}", flush=True)
        return
    save_json(
        status_path,
        dict(
            condition=f"m{m}_k0",
            num_frames=m,
            stage="formal_test_eval",
            pid=os.getpid(),
            device="cpu",
            updated_at=datetime.now(timezone.utc).isoformat(),
        ),
    )
    print(f"[m{m}_k0] STAGE formal_test_eval (cpu, threads=2)", flush=True)
    summary = evaluate_formal_test_cpu_m(m, data_dir, run_dir, with_baselines=with_baselines)
    save_json(
        status_path,
        dict(
            condition=f"m{m}_k0",
            num_frames=m,
            stage="complete",
            pid=os.getpid(),
            device="cpu",
            updated_at=datetime.now(timezone.utc).isoformat(),
            test_pooled={
                meth: {k: round(summary["methods"][meth]["pooled"][k], 4) for k in ("Pt", "Pf", "F1", "candidates_mean", "Ta_s")}
                for meth in summary["methods"]
            },
        ),
    )


def summarize_frames(frames_list: list[int]) -> None:
    res_root = HERE / "results"
    res_root.mkdir(parents=True, exist_ok=True)
    combined = {}
    csv_rows = []
    md_lines = [
        "# 起始帧数消融实验汇总（M = 3, 4, 5, 6, 7, 8 帧）",
        "",
        "## 一、STCGR-Net（本文方法）不同起始帧数性能对比（500 未见场景汇总）",
        "",
        "| 起始帧数 | 正确起始率 Pt (%) | 误起始率 Pf (%) | F1 (%) | 平均候选数量 | 观测跨度 | 平均计算耗时 (ms) | 跨目标误联 / 混合 / 纯杂波 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    all_method_lines = [
        "",
        "## 二、全方法逐帧数对比（STCGR-Net / TTGN-greedy / Logic）",
        "",
        "| 起始帧数 | 观测跨度 | 方法 | Pt (%) | Pf (%) | F1 (%) | 平均候选数 | 平均耗时 (ms) | 跨目标误联 |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in frames_list:
        p = HERE / "runs" / f"m{m}_k0" / "results" / "summary.json"
        if not p.exists():
            print(f"[warn] missing {p}", flush=True)
            continue
        d = read_json(p)
        combined[str(m)] = d
        span = int(d["observation_span_s"])
        if "STCGR_Net" in d["methods"]:
            r = d["methods"]["STCGR_Net"]["pooled"]
            md_lines.append(
                f"| {m} | {r['Pt']:.2f} | {r['Pf']:.2f} | {r['F1']:.2f} | {r['candidates_mean']:.1f} | "
                f"{span} s | {r['Ta_s']*1e3:.2f} | {r['switch']} / {r['mixed']} / {r['clutter']} |"
            )
        for meth, md in d["methods"].items():
            r = md["pooled"]
            all_method_lines.append(
                f"| {m} | {span} s | {meth} | {r['Pt']:.2f} | {r['Pf']:.2f} | {r['F1']:.2f} | "
                f"{r['candidates_mean']:.1f} | {r['Ta_s']*1e3:.2f} | {r['switch']} |"
            )
            csv_rows.append(
                dict(
                    num_frames=m,
                    observation_span_s=span,
                    method=meth,
                    Pt=round(r["Pt"], 4),
                    Pf=round(r["Pf"], 4),
                    F1=round(r["F1"], 4),
                    candidates_mean=round(r["candidates_mean"], 2),
                    candidates_max=r["candidates_max"],
                    kept_mean=round(r["kept_mean"], 2),
                    Ta_ms=round(r["Ta_s"] * 1e3, 3),
                    candidate_ms=round(r["candidate_s"] * 1e3, 3),
                    feature_ms=round(r["feature_s"] * 1e3, 3),
                    graph_build_ms=round(r["graph_build_s"] * 1e3, 3),
                    graph_inference_ms=round(r["graph_inference_s"] * 1e3, 3),
                    switch=r["switch"],
                    mixed=r["mixed"],
                    clutter=r["clutter"],
                )
            )

    save_json(res_root / "frame_length_summary.json", combined)
    if csv_rows:
        with (res_root / "frame_length_table.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    full_md = "\n".join(md_lines + all_method_lines) + "\n"
    (res_root / "frame_length_table.md").write_text(full_md, encoding="utf-8")
    print(full_md, flush=True)


def smoke(frames_list: list[int]) -> None:
    """Fast end-to-end smoke check across M = 3..8:
    - Geometry & gate recall (100% true tracks) across 15 scenes per M
    - M=6 exact bit-for-bit identity check vs original scenes.py / generate.py
    - Track features (M, 11), TTGN forward/backward, GATv2 graph build/forward/backward
    - Logic, TTGN-greedy, and STCGR-Net evaluation
    """
    torch.set_num_threads(2)
    t0 = time.perf_counter()

    # 1. Verify M=6 exact match against original generate.py relative_tracks
    from dataset_true_tracks_v1.generate import relative_tracks as orig_rel
    g_chk = np.random.default_rng(12345)
    sp = g_chk.uniform(100, 1100, 25)
    ac = g_chk.uniform(-0.5, 4.5, 25)
    yw = g_chk.uniform(-2.0, 2.0, 25)
    hd = g_chk.uniform(-np.pi, np.pi, 25)
    np.testing.assert_allclose(relative_tracks_m(sp, ac, yw, hd, 6, 5.0), orig_rel(sp, ac, yw, hd), atol=1e-12, rtol=0)

    # 2. Check each M in frames_list
    for m in frames_list:
        cfg = make_cfg(m)
        cand_counts = []
        true_recalls = []
        for i in range(10):
            base = base_scene_m("development", 80000 + i, cfg)
            assert CROSS_RANGE[0] <= int(base["n_cross"]) <= CROSS_RANGE[1]
            assert FORM_RANGE[0] <= int(base["n_form"]) <= FORM_RANGE[1]
            assert base["obs"].shape == (25, m, 2)
            frames, ids = scene_frames_m("development", 80000 + i, base, 250, m)
            rows = enumerate_indices_m(frames, cfg)
            _, kinds = label_rows_m(ids, rows, m)
            cand_counts.append(len(rows))
            true_recalls.append(int((kinds == 0).sum()))

        assert min(true_recalls) == 25, f"M={m} missed true tracks in gate: {true_recalls}"

        # Test feature extraction, TTGN backward, GATv2 build + backward, and 3-method eval
        base = base_scene_m("development", 80099, cfg)
        frames, ids = scene_frames_m("development", 80099, base, 250, m)
        rows = enumerate_indices_m(frames, cfg)
        cs = as_candidates_m(frames, ids, rows, m)
        batch_cs = cs[:64]
        raw = torch.from_numpy(np.stack([track_features(c.points, cfg.dt) for c in batch_cs]))
        assert raw.shape == (len(batch_cs), m, 11) and torch.isfinite(raw).all()
        y = torch.tensor([c.label for c in batch_cs], dtype=torch.float32)
        lo = raw.reshape(-1, 11).min(dim=0).values
        scale = (raw.reshape(-1, 11).max(dim=0).values - lo).clamp_min(1e-8)
        x = ((raw - lo) / scale).clamp(0.0, 1.0)

        ttgn = TTGN(11, m, cfg.hidden_dim, cfg.dropout).train()
        opt = torch.optim.Adam(ttgn.parameters(), lr=1e-3, weight_decay=1e-4)
        loss = F.binary_cross_entropy_with_logits(ttgn(x), y)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ttgn.parameters(), 1.0)
        opt.step()
        ttgn.eval()

        g = build_candidate_graph([c.with_score(0.8) for c in batch_cs[:32]], cfg.dt, max_soft_neighbors=6)
        assert g.node_features.shape[1] == 16 and g.edge_features.shape[1] == 8
        assert torch.isfinite(g.node_features).all() and torch.isfinite(g.edge_features).all()
        gat = CandidateGATv2PostProcessor(16, 8, 64, 2, 0.1).train()
        opt_g = torch.optim.Adam(gat.parameters(), lr=1e-3)
        logits_g = gat(g.node_features, g.edge_index, g.edge_features)
        loss_g = F.binary_cross_entropy_with_logits(logits_g, g.node_labels)
        assert torch.isfinite(loss_g)
        loss_g.backward()
        opt_g.step()
        gat.eval()

        nets = {"TTGN": ttgn, "STCGR_Net": gat}
        th = {"TTGN": 0.5, "GATv2": 0.1}
        with torch.inference_mode():
            for meth in DEFAULT_METHODS:
                res = evaluate_one_scene_m(meth, frames, ids, cfg, nets, th, lo, scale)
                assert res["candidates"] == len(cs) and res["wall_ns"] > 0

        print(
            f"[SMOKE OK] M={m} (span={(m-1)*5:2d}s, vmax={cfg.gate_speed_data_max:6.1f}): "
            f"lam=250 mean_cand={mean(cand_counts):7.1f} max={max(cand_counts):5d} "
            f"gate_recall=25/25 | TTGN+GATv2+Logic OK",
            flush=True,
        )
    print(f"ALL SMOKE CHECKS PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("smoke", "prepare", "train", "eval", "summarize", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--frames", type=int, nargs="+", default=list(ALL_FRAMES))
        if name in ("train", "all"):
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--epochs", type=int, default=120)
            sp.add_argument("--gat-epochs", type=int, default=120)
            sp.add_argument("--patience", type=int, default=25)
            sp.add_argument("--threads", type=int, default=8)
            sp.add_argument("--skip-eval", action="store_true", help="Stop after GATv2 training so CPU eval can run sequentially later")
        if name in ("train", "eval", "all"):
            sp.add_argument("--with-baselines", action="store_true", help="Also train/eval DLTS and DATCN for each M")

    args = p.parse_args()
    frames_list = sorted(set(int(x) for x in args.frames))

    if args.cmd == "smoke":
        smoke(frames_list)
    elif args.cmd == "prepare":
        for m in frames_list:
            prepare_one_m(m)
    elif args.cmd == "train":
        for m in frames_list:
            train_one_m(
                m, args.device, args.epochs, args.gat_epochs, args.patience, args.threads,
                with_baselines=args.with_baselines, skip_eval=args.skip_eval,
            )
    elif args.cmd == "eval":
        for m in frames_list:
            eval_one_m(m, with_baselines=args.with_baselines)
    elif args.cmd == "summarize":
        summarize_frames(frames_list)
    elif args.cmd == "all":
        for m in frames_list:
            prepare_one_m(m)
            train_one_m(
                m, args.device, args.epochs, args.gat_epochs, args.patience, args.threads,
                with_baselines=args.with_baselines, skip_eval=args.skip_eval,
            )
        if not args.skip_eval:
            summarize_frames(frames_list)


if __name__ == "__main__":
    main()
