from __future__ import annotations

import torch

from binary_track_initiation_6f.common.scene_eval import CandidateTrack


def select_gnn_scene_tracks(
    candidates: list[CandidateTrack],
    logits: torch.Tensor,
    threshold: float,
) -> list[CandidateTrack]:
    if not candidates:
        return []
    scores = torch.sigmoid(logits.detach().cpu().float()).tolist()
    thresholded: list[CandidateTrack] = []
    for candidate, score in zip(candidates, scores):
        if float(score) >= float(threshold):
            thresholded.append(candidate.with_score(float(score)))
    selected: list[CandidateTrack] = []
    used: set[tuple[int, int]] = set()
    for candidate in sorted(thresholded, key=lambda row: float(row.score), reverse=True):
        keys = set(candidate.point_keys)
        if keys & used:
            continue
        selected.append(candidate)
        used.update(keys)
    return selected
