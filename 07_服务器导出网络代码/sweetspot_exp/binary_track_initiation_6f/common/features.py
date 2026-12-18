from __future__ import annotations

import math

import numpy as np
import torch


def track_features(points: np.ndarray, dt: float) -> np.ndarray:
    """Return DA-TCN-style per-time-step features with shape (T, 11)."""
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (T, 2)")
    t = np.arange(points.shape[0], dtype=np.float32) * float(dt)
    x = points[:, 0].astype(np.float32)
    y = points[:, 1].astype(np.float32)
    vx = np.gradient(x, float(dt)).astype(np.float32)
    vy = np.gradient(y, float(dt)).astype(np.float32)
    ax = np.gradient(vx, float(dt)).astype(np.float32)
    ay = np.gradient(vy, float(dt)).astype(np.float32)
    speed = np.sqrt(vx * vx + vy * vy)
    acc = np.sqrt(ax * ax + ay * ay)
    denom = np.power(vx * vx + vy * vy, 1.5)
    curv = np.divide(vx * ay - vy * ax, denom, out=np.zeros_like(vx), where=denom > 1.0e-8)
    dcurv = np.gradient(curv, float(dt)).astype(np.float32)
    heading = np.unwrap(np.arctan2(vy, vx)).astype(np.float32)
    dheading = np.gradient(heading, float(dt)).astype(np.float32)
    yaw = np.concatenate([[0.0], np.diff(heading)]).astype(np.float32)
    deltas = np.diff(points.astype(np.float32), axis=0)
    spacing = np.sqrt((deltas * deltas).sum(axis=1))
    drho = np.concatenate([[0.0], spacing]).astype(np.float32)
    rows = np.stack([x, y, t, speed, acc, curv, dcurv, heading, dheading, yaw, drho], axis=1)
    rows[~np.isfinite(rows)] = 0.0
    return rows.astype(np.float32)


def minmax_normalize_splits(splits: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    train = splits["train"]
    train = torch.nan_to_num(train.float(), nan=0.0, posinf=0.0, neginf=0.0)
    flat = train.reshape(-1, train.shape[-1])
    min_values = flat.min(dim=0).values
    max_values = flat.max(dim=0).values
    scale = (max_values - min_values).clamp_min(1.0e-8)
    normalized = {
        name: torch.nan_to_num(((features.float() - min_values) / scale).clamp(0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
        for name, features in splits.items()
    }
    return normalized, {"min": min_values, "max": max_values}


def rotate_velocity(speed: float, heading: float) -> tuple[float, float]:
    return float(speed * math.cos(heading)), float(speed * math.sin(heading))
