from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from binary_track_initiation_6f.common.config import BinaryExperimentConfig, LOCAL_HARD_PROTOCOLS
from binary_track_initiation_6f.common.features import minmax_normalize_splits, track_features
from binary_track_initiation_6f.common.simulation import (
    candidate_label_from_target_ids,
    generate_paper_track_sample,
    generate_scene,
    sample_false_candidate,
    sample_true_candidate,
)


class TrackCandidateDataset(Dataset):
    def __init__(self, root: str | Path, split: str) -> None:
        path = Path(root) / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu")
        self.features = payload["features"].float()
        self.labels = payload["labels"].float()

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def build_candidate_dataset(root: str | Path, cfg: BinaryExperimentConfig) -> dict[str, dict[str, torch.Tensor]]:
    if getattr(cfg, "local_clutter_protocol", None) in LOCAL_HARD_PROTOCOLS:
        raise ValueError("Build and audit the local protocol explicitly with dataset_v2/build_local_hard_dataset.py; legacy rebuild is forbidden")
    if str(cfg.protocol_name) == "paper6f_v2" and cfg.scene_geometry == "square":
        from dataset_v2.build_table1_dataset import build_dataset
        from binary_track_initiation_6f.common.simulation import _square_generator_config

        positive_total = int(cfg.positive_train_samples + cfg.candidate_eval_positive_samples)
        negative_total = int(cfg.negative_train_samples + cfg.candidate_eval_negative_samples)
        groups = len(cfg.clutter_lambdas) * len(cfg.speed_bins)
        if positive_total != negative_total or groups == 0 or positive_total % groups:
            raise ValueError("Square/Table-1 requires equal classes and exact lambda/speed quotas")
        if cfg.candidate_eval_positive_samples != cfg.candidate_eval_negative_samples:
            raise ValueError("Square/Table-1 validation classes must be balanced")
        build_dataset(Path(root), per_bin=positive_total // groups,
                      val_fraction=cfg.candidate_eval_positive_samples / positive_total,
                      seed=int(cfg.seed),
                      cfg=replace(_square_generator_config(cfg), clutter_lambdas=tuple(cfg.clutter_lambdas)))
        return {split: torch.load(Path(root) / f"{split}.pt", map_location="cpu", weights_only=False)
                for split in ("train", "val")}
    if str(cfg.protocol_name) == "paper6f_v2":
        return _build_paper6f_v2_dataset(root, cfg)
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    sizes = {"train": cfg.train_samples, "val": cfg.val_samples, "test": cfg.test_samples}
    raw_features: dict[str, torch.Tensor] = {}
    labels_by_split: dict[str, torch.Tensor] = {}
    for offset, (split, size) in enumerate(sizes.items()):
        features, labels = _generate_split(
            cfg,
            int(size),
            int(cfg.seed) + offset * 100003,
            tuple(float(value) for value in cfg.clutter_lambdas),
        )
        raw_features[split] = features
        labels_by_split[split] = labels
    if len(tuple(cfg.clutter_lambdas)) > 1:
        lambda_splits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for lambda_idx, clutter_lambda in enumerate(cfg.clutter_lambdas):
            split_name = f"test_lam{int(clutter_lambda)}"
            lambda_splits[split_name] = _generate_split(
                cfg,
                int(cfg.eval_samples_per_lambda),
                int(cfg.seed) + 300009 + lambda_idx * 100003,
                (float(clutter_lambda),),
            )
            raw_features[split_name] = lambda_splits[split_name][0]
            labels_by_split[split_name] = lambda_splits[split_name][1]
    normalized, stats = minmax_normalize_splits(raw_features)
    payloads: dict[str, dict[str, torch.Tensor]] = {}
    for split in raw_features:
        payload = {"features": normalized[split], "labels": labels_by_split[split]}
        torch.save(payload, root_path / f"{split}.pt")
        payloads[split] = payload
    torch.save(stats, root_path / "normalization.pt")
    (root_path / "manifest.json").write_text(
        json.dumps(
            {
                "config": cfg.to_dict(),
                "lambda_clutter": int(cfg.clutter_lambdas[0]) if len(tuple(cfg.clutter_lambdas)) == 1 else None,
                "splits": {name: int(labels.numel()) for name, labels in labels_by_split.items()},
                "generation": "scene_clutter_candidate_sampling",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return payloads


def _build_paper6f_v2_dataset(root: str | Path, cfg: BinaryExperimentConfig) -> dict[str, dict[str, torch.Tensor]]:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    train_features, train_labels, train_bins = _generate_paper6f_candidate_split(
        cfg,
        int(cfg.positive_train_samples),
        int(cfg.negative_train_samples),
        int(cfg.seed) + 101,
    )
    val_features, val_labels, val_bins = _generate_paper6f_candidate_split(
        cfg,
        int(cfg.candidate_eval_positive_samples),
        int(cfg.candidate_eval_negative_samples),
        int(cfg.seed) + 202,
    )
    normalized, stats = minmax_normalize_splits({"train": train_features, "val": val_features})
    train_payload = {"features": normalized["train"], "labels": train_labels}
    val_payload = {"features": normalized["val"], "labels": val_labels}
    torch.save(train_payload, root_path / "train.pt")
    torch.save(val_payload, root_path / "val.pt")
    torch.save(stats, root_path / "normalization.pt")
    manifest = _paper6f_manifest(cfg, train_labels, val_labels, train_bins, val_bins)
    (root_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"train": train_payload, "val": val_payload}


def _generate_paper6f_candidate_split(
    cfg: BinaryExperimentConfig,
    positive_count: int,
    negative_count: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, list[int]]]:
    rng = np.random.default_rng(seed)
    feature_rows = []
    labels = []
    speed_bins = tuple(cfg.speed_bins)
    speed_bin_counts = {
        "positive": [0 for _ in range(len(speed_bins))],
        "negative": [0 for _ in range(len(speed_bins))],
    }
    for index in range(int(positive_count)):
        bin_index = index % len(speed_bins)
        sample = generate_paper_track_sample(rng, cfg, label=1, speed_bin_index=bin_index)
        feature_rows.append(track_features(sample.points, cfg.dt))
        labels.append(1.0)
        speed_bin_counts["positive"][int(sample.speed_bin)] += 1
    for index in range(int(negative_count)):
        bin_index = index % len(speed_bins)
        sample = generate_paper_track_sample(rng, cfg, label=0, speed_bin_index=bin_index)
        feature_rows.append(track_features(sample.points, cfg.dt))
        labels.append(0.0)
        speed_bin_counts["negative"][int(sample.speed_bin)] += 1
    order = rng.permutation(len(labels))
    features = torch.tensor(np.stack(feature_rows, axis=0)[order], dtype=torch.float32)
    labels_tensor = torch.tensor(np.asarray(labels, dtype=np.float32)[order], dtype=torch.float32)
    return features, labels_tensor, speed_bin_counts


def _paper6f_manifest(
    cfg: BinaryExperimentConfig,
    train_labels: torch.Tensor,
    val_labels: torch.Tensor,
    train_bins: dict[str, list[int]],
    val_bins: dict[str, list[int]],
) -> dict[str, Any]:
    return {
        "protocol_name": "paper6f_v2",
        "sequence_length": int(cfg.sequence_length),
        "feature_shape": [int(cfg.sequence_length), int(cfg.feature_dim)],
        "splits": {
            "train": int(train_labels.numel()),
            "val": int(val_labels.numel()),
        },
        "class_counts": {
            "train": {
                "positive": int(train_labels.sum().item()),
                "negative": int(train_labels.numel() - train_labels.sum().item()),
            },
            "val": {
                "positive": int(val_labels.sum().item()),
                "negative": int(val_labels.numel() - val_labels.sum().item()),
            },
        },
        "speed_bins": [list(row) for row in cfg.speed_bins],
        "speed_bin_counts": {
            "train": train_bins,
            "val": val_bins,
        },
        "generation": {
            "positive_motion": "constant acceleration and yaw rate over the whole six-frame candidate",
            "negative_motion": "acceleration and yaw rate resampled step by step",
            "training_lambdas": [int(value) for value in cfg.clutter_lambdas],
            "candidate_max_neighbors": cfg.candidate_max_neighbors,
            "scene_candidate_limit": cfg.scene_candidate_limit,
            "gate": {
                "candidate_max_speed": float(cfg.candidate_max_speed),
                "candidate_max_acc": float(cfg.candidate_max_acc),
                "candidate_max_yaw_rate_deg": float(cfg.candidate_max_yaw_rate_deg),
                "candidate_position_slack_m": float(cfg.candidate_position_slack_m),
            },
        },
        "config": cfg.to_dict(),
    }


def _generate_split(
    cfg: BinaryExperimentConfig,
    size: int,
    seed: int,
    clutter_lambdas: tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    if size <= 0:
        return (
            torch.empty((0, cfg.sequence_length, cfg.feature_dim), dtype=torch.float32),
            torch.empty((0,), dtype=torch.float32),
        )
    rng = np.random.default_rng(seed)
    feature_rows = []
    labels = []
    positive_needed = size // 2
    negative_needed = size - positive_needed
    while len(labels) < size:
        clutter_lambda = float(rng.choice(clutter_lambdas))
        scene = generate_scene(rng, cfg, clutter_lambda)
        target_order = rng.permutation(scene.target_tracks.shape[0])
        for target_index in target_order:
            if positive_needed <= 0:
                break
            points, target_ids = sample_true_candidate(scene, int(target_index))
            feature_rows.append(track_features(points, cfg.dt))
            labels.append(float(candidate_label_from_target_ids(target_ids)))
            positive_needed -= 1
        negatives_this_scene = min(negative_needed, int(cfg.num_targets))
        while negatives_this_scene > 0 and negative_needed > 0 and len(labels) < size:
            points, target_ids = sample_false_candidate(rng, cfg, scene)
            label = candidate_label_from_target_ids(target_ids)
            if label != 0:
                continue
            feature_rows.append(track_features(points, cfg.dt))
            labels.append(0.0)
            negative_needed -= 1
            negatives_this_scene -= 1
        if positive_needed <= 0 and negative_needed <= 0:
            break
    order = rng.permutation(len(labels))
    features_np = np.stack(feature_rows, axis=0)[order]
    labels_np = np.asarray(labels, dtype=np.float32)[order]
    features = torch.tensor(features_np, dtype=torch.float32)
    return features, torch.tensor(labels_np, dtype=torch.float32)
