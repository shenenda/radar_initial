"""Isolated M6 mixed-scene experiment for k=0, 1, 2 near-track replacements.

Every scene (frontend_train, frontend_val, graph_train, graph_val, test) uses the exact same
M6 composite multi-target distribution:
  - 25 targets in 100 km x 100 km square, 6 frames, dt = 5 s
  - Polar measurement noise locked at sigma_r = 20 m, sigma_theta = 0.1 deg
  - 11-dim original track_features unchanged
  - Per scene: Uniform{3,4} crossing pairs + Uniform{3,4} formation pairs + 9..13 solo targets
  - Paired across k in {0, 1, 2} with s4 active-frame schedule (0, 1, 2, 4, 6 frames) and q in [3.5, 5.5] sigma
  - Unified fair training for DLTS, DATCN, TTGN: Adam(1e-3, wd=1e-4) + CosineAnnealingLR(1e-5) + grad_clip(1.0),
    epochs=120, early_stop_patience=25, validation F1 threshold calibration.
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

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "sweetspot_exp"
DLTS_DIR = ROOT / "s4_dlts_cpu_v1"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(DLTS_DIR))

import run_sweetspot as s
from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.dataset import TrackCandidateDataset
from binary_track_initiation_6f.common.features import minmax_normalize_splits, track_features
from binary_track_initiation_6f.common.metrics import binary_initiation_metrics, choose_validation_threshold
from binary_track_initiation_6f.common.scene_eval import (
    greedy_select_scene_tracks,
    logic_select_scene_tracks,
)
from binary_track_initiation_6f.common.training import _save_checkpoint, set_seed
from binary_track_initiation_6f.graph_postprocess.graph_builder import build_candidate_graph
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor
from binary_track_initiation_6f.graph_postprocess.pipeline import _graph_dataset_stats
from binary_track_initiation_6f.graph_postprocess.selection import select_gnn_scene_tracks
from dataset_scene_competition_v2.build import CAP, PURE_QUOTAS, quotas, write_scene
from dataset_scene_competition_v2.near import NEAR_SEED, near_point
from dataset_scene_competition_v2.scenes import (
    CFG,
    CROSS_ANGLES,
    KINDS,
    LAMBDAS,
    ROLES,
    SIDE,
    SPEED_EDGES,
    as_candidates,
    enumerate_indices,
    label_rows,
    load_scene,
    points_for,
    relative_tracks,
    sample_pair,
    scene_frames,
)
from dlts_model import DLTS

SEED_M6 = 20261220
NEAR_SEED_M6 = 20261221
COUNTS = (0, 1, 2)
CROSS_RANGE = (3, 4)
FORM_RANGE = (3, 4)
Q_MIN = 3.5
Q_MAX = 5.5
ACTIVE_FRAMES = {
    50: (),
    100: (2,),
    150: (2, 4),
    200: (1, 2, 4, 5),
    250: (0, 1, 2, 3, 4, 5),
}
ROLE_SCENES_PER_LAMBDA = {
    "frontend_train": 400,
    "frontend_val": 100,
    "graph_train": 150,
    "graph_val": 30,
}
TEST_FIRST_INDEX = 50000
TEST_PARENTS = 100
METHODS = ("Logic", "DLTS", "DATCN", "TTGN", "TTGN_GATv2")


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def m6_rng(role: str, index: int, component: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED_M6, ROLES.index(role), int(index), int(component)]))


def base_scene_m6(role: str, index: int) -> dict:
    """Generate one M6 composite scene: 3-4 cross pairs + 3-4 formation pairs + 9-13 solo targets."""
    g0 = m6_rng(role, index, 0)
    speed_bin = g0.permutation(np.repeat(np.arange(5), 5))
    speed = g0.uniform(SPEED_EDGES[speed_bin], SPEED_EDGES[speed_bin + 1])
    acc = g0.uniform(-0.5, 4.5, 25)
    yaw = g0.uniform(-2.0, 2.0, 25)
    heading = g0.uniform(-np.pi, np.pi, 25)
    rel = relative_tracks(speed, acc, yaw, heading)
    truth = rel + g0.uniform(-rel.min(1), SIDE - rel.max(1))[:, None, :]

    g1 = m6_rng(role, index, 1)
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
        truth[pair], heading[pair], note = sample_pair(g1, speed[pair], acc[pair], yaw[pair], kind)
        ids.append(pair)
        anchors.append(note["anchor_scan"] - 1)
        angles.append(note["heading_difference_deg"])
        pair_types.append(0 if kind == "formation" else 1)

    flat_ids = np.concatenate(ids)
    assert len(flat_ids) == len(set(flat_ids.tolist())) == 2 * total_pairs

    g2 = m6_rng(role, index, 2)
    rr = np.linalg.norm(truth, axis=-1) + g2.normal(0.0, CFG.range_noise_std, (25, 6))
    theta = np.arctan2(truth[..., 1], truth[..., 0]) + np.deg2rad(g2.normal(0.0, CFG.angle_noise_std_deg, (25, 6)))
    if np.any(rr <= 0) or np.any((truth < 0) | (truth > SIDE)):
        raise ValueError(f"Invalid M6 base scene: {role}/{index}")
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


def scene_frames_m6(role: str, index: int, base: dict, lam: int):
    """Nested uniform Poisson clutter increments with deterministic per-frame permutation."""
    if lam not in (0, *LAMBDAS):
        raise ValueError(f"Unsupported lambda: {lam}")
    frames, labels = [], []
    for f in range(6):
        g = m6_rng(role, index, 10 + f)
        parts = [base["obs"][:, f]]
        for _ in range(lam // 50):
            parts.append(g.uniform(0.0, SIDE, (g.poisson(50), 2)).astype(np.float32))
        xy = np.concatenate(parts)
        target = np.concatenate((np.arange(25, dtype=np.int16), np.full(len(xy) - 25, -1, dtype=np.int16)))
        perm = m6_rng(role, index, 20 + f).permutation(len(xy))
        frames.append(xy[perm])
        labels.append(target[perm])
    return tuple(frames), tuple(labels)


def replace_scene_m6(role: str, index: int, base: dict, lam: int, k: int):
    """Paired nested near-track clutter replacement: k=0 is pure uniform; k=2 strictly nests k=1."""
    assert k in COUNTS
    frames, labels = scene_frames_m6(role, index, base, lam)
    active = set(ACTIVE_FRAMES[int(lam)])
    if k == 0 or not active:
        return dict(base, near_indices=np.full((6, max(1, k)), -1, dtype=np.int16)), frames, labels

    children = np.random.SeedSequence([NEAR_SEED_M6, ROLES.index(role), int(index)]).spawn(3)
    anchor_rng, slot_rng, xy_rng = map(np.random.default_rng, children)
    max_k = max(COUNTS)
    anchors = np.stack([anchor_rng.choice(CFG.num_targets, size=max_k, replace=False) for _ in range(6)])
    used = np.full((6, k), -1, dtype=np.int16)
    result = []
    for f, (xy, ids) in enumerate(zip(frames, labels)):
        available = int(m6_rng(role, index, 10 + f).poisson(50))
        if available < max_k:
            raise ValueError(f"Shared lambda=50 clutter block too small ({available}) for {role}/{index}/f{f}")
        packed = slot_rng.choice(available, max_k, replace=False) + CFG.num_targets
        perm = m6_rng(role, index, 20 + f).permutation(len(xy))
        inverse = np.argsort(perm)
        edited = xy.copy()
        for rank, (slot, anchor) in enumerate(zip(packed, anchors[f])):
            point = near_point(base["truth"][anchor, f], xy_rng, q_min=Q_MIN, q_max=Q_MAX)
            if f in active and rank < k:
                idx_pt = int(inverse[slot])
                assert ids[idx_pt] == -1
                edited[idx_pt] = point
                used[f, rank] = idx_pt
        assert np.array_equal(edited[ids >= 0], xy[ids >= 0])
        result.append(edited)
    return dict(base, near_indices=used, near_anchors=anchors[:, :k]), tuple(result), labels


def make_scene_m6(role: str, index: int, lam: int, k: int, base: dict | None = None):
    if base is None:
        base = base_scene_m6(role, index)
    b_out, frames, ids = replace_scene_m6(role, index, base, lam, k)
    rows = enumerate_indices(frames)
    targets, kinds = label_rows(ids, rows)
    return b_out, frames, ids, rows, targets, kinds


def role_lambda_schedule(role: str) -> list[int]:
    n_per = ROLE_SCENES_PER_LAMBDA[role]
    lams = [lam for lam in LAMBDAS for _ in range(n_per)]
    order = m6_rng(role, 0, 98).permutation(len(lams))
    return [lams[int(i)] for i in order]


def resolve_negative_quotas(role: str, lam: int, goal: int, supply_lens: dict[int, int]) -> list[int]:
    """Keep exact goal positives and exact goal negatives per lambda with graceful fallback."""
    want = quotas(role, lam, goal)
    assert supply_lens[0] >= want[0], f"Positive shortfall {role} lam={lam}: {supply_lens[0]} < {want[0]}"
    # Cap each negative kind by supply and redistribute any shortfall among remaining negative kinds
    neg_want = [want[1], want[2], want[3]]  # switch, mixed, clutter
    neg_cap = [supply_lens[1], supply_lens[2], supply_lens[3]]
    if sum(neg_cap) < goal:
        raise RuntimeError(f"Total negative shortfall {role} lam={lam}: {neg_cap} sum<{goal}")
    alloc = [min(w, c) for w, c in zip(neg_want, neg_cap)]
    rem = goal - sum(alloc)
    # Prefer filling shortfall with hard negatives: switch (idx 0), then mixed (idx 1), then pure clutter (idx 2)
    for idx in (0, 1, 2):
        if rem <= 0:
            break
        room = neg_cap[idx] - alloc[idx]
        take = min(rem, room)
        alloc[idx] += take
        rem -= take
    assert rem == 0 and sum(alloc) == goal
    return [want[0], alloc[0], alloc[1], alloc[2]]


def prepare_all() -> None:
    """Build paired M6 datasets for k=0, 1, 2 simultaneously from identical base scenes."""
    t0 = time.perf_counter()
    data_dirs = {k: HERE / "data" / f"m6_k{k}" for k in COUNTS}
    if all((d / "DONE.json").exists() for d in data_dirs.values()):
        print("All M6 k=0,1,2 datasets already built.", flush=True)
        return
    for d in data_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    index_rows = {k: [] for k in COUNTS}
    audit = {f"m6_k{k}": {"roles": {}, "quotas": {}} for k in COUNTS}

    for role, goal in (("frontend_train", 8000), ("frontend_val", 2000)):
        lams = role_lambda_schedule(role)
        pools = {k: defaultdict(list) for k in COUNTS}
        for k in COUNTS:
            (data_dirs[k] / "scenes" / role).mkdir(parents=True, exist_ok=True)

        for index, lam in enumerate(lams):
            base = base_scene_m6(role, index)
            for k in COUNTS:
                d = make_scene_m6(role, index, lam, k, base=base)
                b_out, frames, _, rows, targets, kinds = d
                path = data_dirs[k] / "scenes" / role / f"{index:05d}.npz"
                write_scene(path, d)
                cnt = np.bincount(kinds, minlength=4).tolist()
                index_rows[k].append(dict(
                    role=role,
                    index=index,
                    parent_id=f"{role}/{index}",
                    layout="m6_mixed",
                    n_cross=int(base["n_cross"]),
                    n_form=int(base["n_form"]),
                    lam=int(lam),
                    k=int(k),
                    scene=path.relative_to(data_dirs[k]).as_posix(),
                    counts=cnt,
                ))
                g = m6_rng(role, index, 99)
                for kind_id in range(4):
                    eligible = np.flatnonzero(kinds == kind_id)
                    if kind_id and len(eligible) > CAP:
                        eligible = g.choice(eligible, CAP, replace=False)
                    if len(eligible):
                        xy = points_for(frames, rows[eligible])
                        speed = np.full(len(eligible), -1, dtype=np.int16)
                        if kind_id == 0:
                            speed[:] = base["speed_bin"][targets[eligible, 0]]
                        meta = np.column_stack((
                            np.full(len(eligible), index),
                            np.full(len(eligible), lam),
                            np.zeros(len(eligible), dtype=np.int64),
                            np.full(len(eligible), kind_id),
                            speed,
                            rows[eligible],
                        ))
                        pools[k][lam, kind_id].append((xy, meta))
            if (index + 1) % 250 == 0:
                print(f"[prepare] {role}: {index + 1}/{len(lams)} scenes ({time.perf_counter() - t0:.1f}s)", flush=True)

        for k in COUNTS:
            features, metadata = [], []
            lam_report = {}
            for lam in LAMBDAS:
                supply = {
                    kid: (
                        np.concatenate([x for x, _ in pools[k][lam, kid]]) if pools[k][lam, kid] else np.empty((0, 6, 2), np.float32),
                        np.concatenate([m for _, m in pools[k][lam, kid]]) if pools[k][lam, kid] else np.empty((0, 11), np.int64),
                    )
                    for kid in range(4)
                }
                supply_lens = {kid: len(supply[kid][0]) for kid in range(4)}
                want = resolve_negative_quotas(role, lam, goal, supply_lens)
                lam_report[str(lam)] = dict(
                    supply={KINDS[kid]: supply_lens[kid] for kid in range(4)},
                    selected={KINDS[kid]: want[kid] for kid in range(4)},
                )
                g = m6_rng(role, lam, 100)
                for kid, n in enumerate(want):
                    if n == 0:
                        continue
                    xy, meta = supply[kid]
                    pick = g.choice(len(xy), n, replace=False)
                    features.append(np.stack([track_features(pts, CFG.dt) for pts in xy[pick]]))
                    metadata.append(meta[pick])
            feat = np.concatenate(features).astype(np.float32)
            meta = np.concatenate(metadata).astype(np.int64)
            perm = m6_rng(role, 0, 101).permutation(len(feat))
            feat, meta = feat[perm], meta[perm]
            cov = np.unique(meta[:, [0, 5, 6, 7, 8, 9, 10]], axis=0)
            assert len(cov) == len(meta), "Duplicated candidate in split"
            labels = (meta[:, 3] == 0).astype(np.float32)
            audit[f"m6_k{k}"]["quotas"][role] = lam_report
            split_name = "train" if role == "frontend_train" else "val"
            torch.save(
                dict(raw_features=torch.from_numpy(feat), labels=torch.from_numpy(labels), meta=torch.from_numpy(meta)),
                data_dirs[k] / f"_raw_{split_name}.pt",
            )

    # Fit min-max normalization strictly on frontend_train for each k
    for k in COUNTS:
        tr = torch.load(data_dirs[k] / "_raw_train.pt", map_location="cpu", weights_only=True)
        va = torch.load(data_dirs[k] / "_raw_val.pt", map_location="cpu", weights_only=True)
        norm_dict, stats = minmax_normalize_splits({"train": tr["raw_features"], "val": va["raw_features"]})
        torch.save(stats, data_dirs[k] / "normalization.pt")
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
                data_dirs[k] / f"{split_name}.pt",
            )
        (data_dirs[k] / "_raw_train.pt").unlink()
        (data_dirs[k] / "_raw_val.pt").unlink()

    # Build paired graph_train (750) and graph_val (150) scenes
    for role in ("graph_train", "graph_val"):
        lams = role_lambda_schedule(role)
        for k in COUNTS:
            (data_dirs[k] / "scenes" / role).mkdir(parents=True, exist_ok=True)
        for index, lam in enumerate(lams):
            base = base_scene_m6(role, index)
            for k in COUNTS:
                d = make_scene_m6(role, index, lam, k, base=base)
                _, _, _, _, _, kinds = d
                path = data_dirs[k] / "scenes" / role / f"{index:05d}.npz"
                write_scene(path, d)
                cnt = np.bincount(kinds, minlength=4).tolist()
                index_rows[k].append(dict(
                    role=role,
                    index=index,
                    parent_id=f"{role}/{index}",
                    layout="m6_mixed",
                    n_cross=int(base["n_cross"]),
                    n_form=int(base["n_form"]),
                    lam=int(lam),
                    k=int(k),
                    scene=path.relative_to(data_dirs[k]).as_posix(),
                    counts=cnt,
                ))
        print(f"[prepare] {role}: {len(lams)} scenes built ({time.perf_counter() - t0:.1f}s)", flush=True)

    for k in COUNTS:
        (data_dirs[k] / "scenes.jsonl").write_text(
            "\n".join(json.dumps(r) for r in index_rows[k]) + "\n", encoding="utf-8"
        )
        save_json(data_dirs[k] / "run_config.json", CFG.to_dict())
        save_json(
            data_dirs[k] / "DONE.json",
            dict(
                condition=f"m6_k{k}",
                k=int(k),
                cross_range=list(CROSS_RANGE),
                form_range=list(FORM_RANGE),
                q_min=Q_MIN,
                q_max=Q_MAX,
                active_frames={str(l): list(v) for l, v in ACTIVE_FRAMES.items()},
                build_sec=round(time.perf_counter() - t0, 2),
            ),
        )
    save_json(HERE / "data_audit.json", audit)
    print(f"[prepare] ALL DONE in {time.perf_counter() - t0:.1f}s", flush=True)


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
    """Unified fair frontend trainer: Adam + CosineAnnealingLR + grad clip + val F1 early stopping."""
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
                f"{model_name:5s} ep={epoch:03d} lr={lr_now:.2e} tr={train_loss:.4f} va={val_loss:.4f} "
                f"F1={cal_metrics['F1']:.4f} th={th_sel.threshold:.4f} best={best_f1:.4f}@{best_epoch}",
                flush=True,
            )
        if bad_epochs >= patience:
            break

    _save_checkpoint({"model": model.state_dict(), "epoch": len(history), "best_epoch": best_epoch}, output_dir / "last.pt")
    save_json(output_dir / "history.json", history)
    best_row = history[best_epoch - 1]
    save_json(
        output_dir / "threshold.json",
        dict(selected_threshold=float(best_row["selected_threshold"]), best_epoch=int(best_epoch), selection_split="frontend_val", objective="F1"),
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


def evaluate_one_scene(method: str, frames, ids, nets: dict, th: dict, lo: torch.Tensor, scale: torch.Tensor) -> dict:
    start = perf_counter_ns()
    rows = enumerate_indices(frames)
    cs = as_candidates(frames, ids, rows)
    t1 = perf_counter_ns()
    feature = build = gat = 0
    if method == "Logic":
        selected = logic_select_scene_tracks(cs, CFG)
    elif not cs:
        selected = []
    else:
        x = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in cs]))
        x = ((x - lo) / scale).clamp(0.0, 1.0)
        feature = perf_counter_ns() - t1
        front = "TTGN" if method == "TTGN_GATv2" else method
        scores = torch.sigmoid(nets[front](x)).reshape(-1).tolist()
        keep = [c.with_score(z) for c, z in zip(cs, scores) if z >= th[front]]
        if method == "TTGN_GATv2":
            if keep:
                ts = perf_counter_ns()
                g = build_candidate_graph(keep, CFG.dt, max_soft_neighbors=6)
                build = perf_counter_ns() - ts
                ts = perf_counter_ns()
                logits = nets["TTGN_GATv2"](g.node_features, g.edge_index, g.edge_features)
                gat = perf_counter_ns() - ts
                selected = select_gnn_scene_tracks(g.candidates, logits, th["GATv2"])
            else:
                selected = []
        else:
            selected = greedy_select_scene_tracks(keep, 0.0)
    elapsed = perf_counter_ns() - start

    tp, fp, _, _ = s.eval_scene_selection(selected, 25)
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
        wall_ns=elapsed,
        candidate_ns=t1 - start,
        feature_ns=feature,
        build_graph_ns=build,
        gat_ns=gat,
    )


def evaluate_formal_test_cpu(k: int, data_dir: Path, run_dir: Path) -> dict:
    """Evaluate all 5 methods on 500 unseen paired M6 test scenes using 2 CPU threads for apples-to-apples Ta."""
    torch.set_num_threads(2)
    stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
    lo = stats["min"]
    scale = (stats["max"] - lo).clamp_min(1e-8)

    nets = {}
    th = {}
    for name, cls in (("DLTS", DLTS), ("DATCN", DATCN), ("TTGN", TTGN)):
        ck = torch.load(run_dir / name / "best.pt", map_location="cpu", weights_only=False)
        net = cls(CFG.feature_dim, CFG.sequence_length, CFG.hidden_dim, CFG.dropout)
        net.load_state_dict(ck["model"])
        nets[name] = net.eval().requires_grad_(False)
        th[name] = float(read_json(run_dir / name / "threshold.json")["selected_threshold"])

    ck_g = torch.load(run_dir / "GATv2" / "best.pt", map_location="cpu", weights_only=False)
    gat = CandidateGATv2PostProcessor(ck_g["node_dim"], ck_g["edge_dim"], ck_g["hidden_dim"], ck_g["layers"], ck_g["dropout"])
    gat.load_state_dict(ck_g["model"])
    nets["TTGN_GATv2"] = gat.eval().requires_grad_(False)
    th["GATv2"] = float(read_json(run_dir / "GATv2" / "threshold.json")["selected_threshold"])

    parents = [TEST_FIRST_INDEX + i for i in range(TEST_PARENTS)]
    base_cache = {idx: base_scene_m6("test", idx) for idx in parents}
    items = [(idx, lam) for lam in LAMBDAS for idx in parents]

    rows_out = []
    with torch.inference_mode():
        for idx, lam in items[:10]:
            _, frames, ids = replace_scene_m6("test", idx, base_cache[idx], lam, k)
            for m in METHODS:
                evaluate_one_scene(m, frames, ids, nets, th, lo, scale)
        for j, (idx, lam) in enumerate(items):
            base = base_cache[idx]
            _, frames, ids = replace_scene_m6("test", idx, base, lam, k)
            rot = METHODS[j % len(METHODS):] + METHODS[:j % len(METHODS)]
            for m in rot:
                res = evaluate_one_scene(m, frames, ids, nets, th, lo, scale)
                rows_out.append(dict(
                    method=m,
                    scene_index=idx,
                    n_cross=int(base["n_cross"]),
                    n_form=int(base["n_form"]),
                    lam=int(lam),
                    k=int(k),
                    **res,
                ))
            if (j + 1) % 100 == 0:
                print(f"[m6_k{k} test] {j + 1}/{len(items)} scenes complete", flush=True)

    res_dir = run_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with (res_dir / "per_scene.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    methods_summary = {}
    for m in METHODS:
        sub = [x for x in rows_out if x["method"] == m]
        assert len(sub) == TEST_PARENTS * len(LAMBDAS)
        by_lam = {str(lam): summarize_rows([x for x in sub if x["lam"] == lam]) for lam in LAMBDAS}
        pooled = summarize_rows(sub)
        eq = {key: mean(v[key] for v in by_lam.values()) for key in ("Pt", "Pf", "F1", "Ta_s")}
        methods_summary[m] = dict(by_lambda=by_lam, pooled=pooled, equal_lambda=eq)

    summary = dict(
        condition=f"m6_k{k}",
        k=int(k),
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
    for m in METHODS:
        p = methods_summary[m]["pooled"]
        print(
            f"[m6_k{k} RESULT] {m:12s}: Pt={p['Pt']:6.2f}%  Pf={p['Pf']:5.2f}%  F1={p['F1']:6.2f}%  "
            f"Ta={p['Ta_s']*1e3:6.2f}ms  (mixed={p['mixed']}, switch={p['switch']}, clutter={p['clutter']})",
            flush=True,
        )
    return summary


def train_one_k(k: int, device_name: str, epochs: int, gat_epochs: int, patience: int, threads: int) -> None:
    data_dir = HERE / "data" / f"m6_k{k}"
    run_dir = HERE / "runs" / f"m6_k{k}"
    assert (data_dir / "DONE.json").exists(), f"Run prepare first; missing {data_dir / 'DONE.json'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"

    torch.set_num_threads(threads)
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")

    def set_stage(stage: str, **extra):
        save_json(
            status_path,
            dict(
                condition=f"m6_k{k}",
                k=int(k),
                stage=stage,
                pid=os.getpid(),
                device=str(device),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                updated_at=datetime.now(timezone.utc).isoformat(),
                **extra,
            ),
        )
        print(f"[m6_k{k}] STAGE {stage} (device={device}, threads={threads})", flush=True)

    cfg = replace(CFG, epochs=epochs, early_stop_patience=patience, radar_range_m=float(CFG.radar_range_m))

    # 1. DLTS
    if not (run_dir / "DLTS" / "training_summary.json").exists():
        set_stage("DLTS_training")
        train_frontend_cosine("DLTS", DLTS, cfg, data_dir, run_dir / "DLTS", device, epochs=epochs, patience=patience)

    # 2. DATCN
    if not (run_dir / "DATCN" / "training_summary.json").exists():
        set_stage("DATCN_training")
        train_frontend_cosine("DATCN", DATCN, cfg, data_dir, run_dir / "DATCN", device, epochs=epochs, patience=patience)

    # 3. TTGN
    if not (run_dir / "TTGN" / "training_summary.json").exists():
        set_stage("TTGN_training")
        train_frontend_cosine("TTGN", TTGN, cfg, data_dir, run_dir / "TTGN", device, epochs=epochs, patience=patience)

    # 4. Build conflict graphs from frozen TTGN
    gdir = run_dir / "graphs"
    if not (gdir / "graph_val.pt").exists():
        set_stage("graph_building")
        best_t = torch.load(run_dir / "TTGN" / "best.pt", map_location="cpu", weights_only=False)
        th_ttgn = float(read_json(run_dir / "TTGN" / "threshold.json")["selected_threshold"])
        ttgn = TTGN(CFG.feature_dim, CFG.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
        ttgn.load_state_dict(best_t["model"])
        ttgn.eval().requires_grad_(False)
        stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
        rows = [json.loads(x) for x in (data_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
        gdir.mkdir(exist_ok=True)
        for role in ("graph_train", "graph_val"):
            pool, pids = [], []
            for r in (x for x in rows if x["role"] == role):
                scored = s.score_scene_candidates(ttgn, stats, data_dir / r["scene"], device)
                kept = [c for c in scored if c.score >= th_ttgn]
                pool.append(build_candidate_graph(kept, CFG.dt, max_soft_neighbors=6))
                pids.append(r["parent_id"])
            info = _graph_dataset_stats(pool)
            _save_checkpoint(dict(graphs=pool, parent_ids=pids, threshold=th_ttgn), gdir / f"{role}.pt")
            print(f"[m6_k{k}] {role}: {info}", flush=True)
        del ttgn
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 5. Train GATv2
    if not (run_dir / "GATv2" / "training_summary.json").exists():
        set_stage("GATv2_training")
        tr_g = torch.load(gdir / "graph_train.pt", map_location="cpu", weights_only=False)["graphs"]
        va_g = torch.load(gdir / "graph_val.pt", map_location="cpu", weights_only=False)["graphs"]
        set_seed(cfg.seed + 4000001)
        s.train_gatv2_scene_aware(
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

    # 6. Formal 500-scene unseen CPU test evaluation
    set_stage("formal_test_eval")
    summary = evaluate_formal_test_cpu(k, data_dir, run_dir)
    set_stage(
        "complete",
        test_pooled={m: {key: round(summary["methods"][m]["pooled"][key], 4) for key in ("Pt", "Pf", "F1", "Ta_s")} for m in METHODS},
    )


def summarize_all() -> None:
    out = {}
    lines = [
        "# M6 Mixed-Scene Paired Experiment Summary (`k = 0, 1, 2`)",
        "",
        "Every scene: 25 targets = Uniform{3,4} cross pairs + Uniform{3,4} formation pairs + 9..13 independent targets; 100 km square; 20 m / 0.1 deg; 11-dim features; CosineAnnealingLR + grad_clip=1.0.",
        "",
        "| k | Method | Pt (%) | Pf (%) | F1 (%) | Ta (ms) | mixed / switch / clutter |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for k in COUNTS:
        p = HERE / "runs" / f"m6_k{k}" / "results" / "summary.json"
        if not p.exists():
            continue
        d = read_json(p)
        out[f"m6_k{k}"] = d
        for m in METHODS:
            r = d["methods"][m]["pooled"]
            lines.append(
                f"| {k} | {m} | {r['Pt']:.2f} | {r['Pf']:.2f} | {r['F1']:.2f} | {r['Ta_s']*1e3:.2f} | {r['mixed']} / {r['switch']} / {r['clutter']} |"
            )
    save_json(HERE / "comparison.json", out)
    (HERE / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def smoke() -> None:
    """Read-only smoke check across k=0,1,2: pairing, nesting, M6 geometry, backward, and 5-method eval."""
    torch.set_num_threads(2)
    for i in range(5):
        base = base_scene_m6("development", 80000 + i)
        assert CROSS_RANGE[0] <= int(base["n_cross"]) <= CROSS_RANGE[1]
        assert FORM_RANGE[0] <= int(base["n_form"]) <= FORM_RANGE[1]
        for lam in LAMBDAS:
            _, f0, id0 = replace_scene_m6("development", 80000 + i, base, lam, 0)
            b1, f1, id1 = replace_scene_m6("development", 80000 + i, base, lam, 1)
            b2, f2, id2 = replace_scene_m6("development", 80000 + i, base, lam, 2)
            for f in range(6):
                assert np.array_equal(id0[f], id1[f]) and np.array_equal(id0[f], id2[f])
                assert np.array_equal(f0[f][id0[f] >= 0], f1[f][id1[f] >= 0])
                assert np.array_equal(f0[f][id0[f] >= 0], f2[f][id2[f] >= 0])
                diff1 = int((~np.all(f0[f] == f1[f], axis=1)).sum())
                diff2 = int((~np.all(f0[f] == f2[f], axis=1)).sum())
                expected = 1 if f in ACTIVE_FRAMES[lam] else 0
                assert diff1 == expected and diff2 == 2 * expected, (lam, f, diff1, diff2, expected)
                if expected:
                    idx1 = int(b1["near_indices"][f, 0])
                    assert int(b2["near_indices"][f, 0]) == idx1 and np.array_equal(f1[f][idx1], f2[f][idx1])

    # Backward + optimizer + cosine step check on real M6 candidate tensors
    base = base_scene_m6("development", 80099)
    _, frames, ids = replace_scene_m6("development", 80099, base, 250, 1)
    rows = enumerate_indices(frames)
    cs = as_candidates(frames, ids, rows)
    raw = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in cs[:64]]))
    y = torch.tensor([c.label for c in cs[:64]], dtype=torch.float32)
    lo = raw.reshape(-1, 11).min(dim=0).values
    scale = (raw.reshape(-1, 11).max(dim=0).values - lo).clamp_min(1e-8)
    x = ((raw - lo) / scale).clamp(0, 1)
    nets = {}
    for name, cls in (("DLTS", DLTS), ("DATCN", DATCN), ("TTGN", TTGN)):
        m = cls(11, 6, CFG.hidden_dim, CFG.dropout).train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-5)
        loss = F.binary_cross_entropy_with_logits(m(x), y)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        nets[name] = m.eval()
    g = build_candidate_graph([c.with_score(0.8) for c in cs[:32]], CFG.dt, max_soft_neighbors=6)
    gat = CandidateGATv2PostProcessor(g.node_features.shape[1], g.edge_features.shape[1], 64, 2, 0.1).eval()
    nets["TTGN_GATv2"] = gat
    th = dict(DLTS=0.5, DATCN=0.5, TTGN=0.5, GATv2=0.1)
    with torch.inference_mode():
        for m in METHODS:
            r = evaluate_one_scene(m, frames, ids, nets, th, lo, scale)
            assert r["candidates"] >= r["tp"] + r["fp"] and r["wall_ns"] > 0
    print("Smoke passed: M6 paired k=0/1/2 nesting, geometry, cosine backward, and 5-method eval OK.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("prepare")
    tr = sub.add_parser("train")
    tr.add_argument("--k", type=int, required=True, choices=COUNTS)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--epochs", type=int, default=120)
    tr.add_argument("--gat-epochs", type=int, default=120)
    tr.add_argument("--patience", type=int, default=25)
    tr.add_argument("--threads", type=int, default=8)
    sub.add_parser("summarize")
    args = p.parse_args()

    if args.cmd == "smoke":
        smoke()
    elif args.cmd == "prepare":
        prepare_all()
    elif args.cmd == "train":
        train_one_k(args.k, args.device, args.epochs, args.gat_epochs, args.patience, args.threads)
    elif args.cmd == "summarize":
        summarize_all()


if __name__ == "__main__":
    main()
