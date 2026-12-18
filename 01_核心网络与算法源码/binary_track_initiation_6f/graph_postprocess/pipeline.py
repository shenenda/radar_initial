from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Sequence
import hashlib
import math
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from binary_track_initiation_6f.common.config import BinaryExperimentConfig, LOCAL_HARD_PROTOCOLS, load_config
from binary_track_initiation_6f.common.training import _save_checkpoint
from binary_track_initiation_6f.common.scene_eval import (
    CandidateTrack,
    SceneRunResult,
    _score_candidates,
    generate_scene_candidates,
    greedy_select_scene_tracks,
    logic_select_scene_tracks,
    _logic_motion_score,
    _passes_full_track_gate,
    scene_initiation_metrics,
    threshold_select_scene_tracks,
)
from binary_track_initiation_6f.common.simulation import generate_paper_scene
from binary_track_initiation_6f.graph_postprocess.graph_builder import CandidateGraph, build_candidate_graph
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor
from binary_track_initiation_6f.graph_postprocess.selection import select_gnn_scene_tracks
from binary_track_initiation_6f.run_lambda_sweep import render_paper_table_rows


ModelFactory = Callable[[int, int, int, float], torch.nn.Module]


@dataclass(frozen=True)
class BaseModelContext:
    cfg: BinaryExperimentConfig
    model: torch.nn.Module
    threshold: float
    min_values: torch.Tensor
    scale: torch.Tensor
    data_dir: Path
    device: torch.device
    checkpoint_path: Path | None = None
    normalization_path: Path | None = None


def load_base_model_context(
    model_name: str,
    model_factory: ModelFactory,
    source_output_dir: str | Path,
    data_dir: str | Path,
    device_name: str,
) -> BaseModelContext:
    source = Path(source_output_dir)
    data_path = Path(data_dir)
    cfg = load_config(source / "run_config.json")
    local_protocol = cfg.local_clutter_protocol in LOCAL_HARD_PROTOCOLS
    if local_protocol and device_name != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    if local_protocol:
        manifest = json.loads((data_path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("protocol") != cfg.local_clutter_protocol:
            raise ValueError("Frontend config and dataset manifest protocol differ")
    device = torch.device(device_name if str(device_name) == "cpu" or torch.cuda.is_available() else "cpu")
    model = model_factory(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
    checkpoint = torch.load(source / str(model_name) / "best.pt", map_location=device)
    if local_protocol and checkpoint.get("config", {}).get("local_clutter_protocol") != cfg.local_clutter_protocol:
        raise ValueError("Frontend checkpoint and run config protocol differ; old checkpoints cannot be reused")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    threshold_path = source / str(model_name) / "threshold.json"
    threshold = 0.5
    if threshold_path.exists():
        threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["selected_threshold"])
    stats_path = source / str(model_name) / "normalization.pt"
    if not stats_path.exists():
        stats_path = data_path / "normalization.pt"
    if not stats_path.exists():
        raise FileNotFoundError(
            "normalization.pt not found beside the base checkpoint or in the requested data directory"
        )
    if local_protocol and file_sha256(stats_path) != file_sha256(data_path / "normalization.pt"):
        raise ValueError("Frontend normalization differs from the sealed training normalization")
    stats = torch.load(stats_path, map_location="cpu")
    min_values = stats["min"].float()
    scale = (stats["max"].float() - min_values).clamp_min(1.0e-8)
    return BaseModelContext(cfg, model, threshold, min_values, scale, data_path, device,
                            source / str(model_name) / "best.pt", stats_path)


def build_graph_dataset(
    context: BaseModelContext,
    lambdas: tuple[int, ...],
    scenes_per_lambda: int,
    seed_offset: int,
    max_soft_neighbors: int,
) -> list[CandidateGraph]:
    graphs: list[CandidateGraph] = []
    for lambda_value in lambdas:
        rng = np.random.default_rng(int(context.cfg.seed) + int(seed_offset) + int(lambda_value) * 1009)
        for _ in range(int(scenes_per_lambda)):
            scene = generate_paper_scene(rng, context.cfg, float(lambda_value))
            candidates = generate_scene_candidates(scene, context.cfg)
            scored = _score_candidates(
                context.model,
                candidates,
                context.cfg,
                context.min_values,
                context.scale,
                context.device,
            )
            selected = threshold_select_scene_tracks(scored, context.threshold)
            graph = build_candidate_graph(selected, dt=context.cfg.dt, max_soft_neighbors=int(max_soft_neighbors))
            if graph.node_features.shape[0] > 0:
                graphs.append(graph)
    return graphs


def train_gatv2_postprocessor(
    train_graphs: Sequence[CandidateGraph],
    val_graphs: Sequence[CandidateGraph],
    output_dir: str | Path,
    device_name: str,
    epochs: int,
    early_stop_patience: int,
    hidden_dim: int,
    layers: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    threshold_objective: str = "f1",
    min_pt: float = 0.95,
    max_pf: float = 0.10,
    conflict_loss_weight: float = 0.0,
    conflict_margin: float = 0.2,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, object]:
    if not train_graphs:
        raise ValueError("no training graphs were generated")
    if not val_graphs:
        raise ValueError("no validation graphs were generated")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name if str(device_name) == "cpu" or torch.cuda.is_available() else "cpu")
    node_dim = int(train_graphs[0].node_features.shape[1])
    edge_dim = int(train_graphs[0].edge_features.shape[1])
    model = CandidateGATv2PostProcessor(node_dim, edge_dim, hidden_dim, layers, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    pos_weight = _pos_weight(train_graphs).to(device)
    best_score: tuple[float, ...] | None = None
    best_f1 = -1.0
    bad_epochs = 0
    history: list[dict[str, object]] = []
    best_threshold = 0.5
    best_metrics: dict[str, float] = {}
    start_epoch = 1
    best_epoch = 0
    resume_from_epoch = None
    if resume_checkpoint is not None:
        from binary_track_initiation_6f.graph_postprocess.checkpoint_resume import restore_postprocessor_training
        checkpoint_path = Path(resume_checkpoint).resolve()
        if checkpoint_path != (output_path / "last.pt").resolve():
            raise ValueError("Resume must use last.pt from this exact backend output directory")
        expected = {"node_feature_dim":node_dim,"edge_feature_dim":edge_dim,"hidden_dim":int(hidden_dim),
                    "layers":int(layers),"dropout":float(dropout),"threshold_objective":str(threshold_objective),
                    "threshold_min_pt":float(min_pt),"threshold_max_pf":float(max_pf),
                    "conflict_loss_weight":float(conflict_loss_weight),"conflict_margin":float(conflict_margin),
                    "lr":float(lr),"weight_decay":float(weight_decay),"early_stop_patience":int(early_stop_patience)}
        state = restore_postprocessor_training(model,optimizer,checkpoint_path,output_path / "best.pt",
            expected=expected,device=device,pos_weight=pos_weight,
            score_fn=lambda metrics: _threshold_score(metrics,objective=str(threshold_objective),
                                                     min_pt=float(min_pt),max_pf=float(max_pf)))
        start_epoch, resume_from_epoch = state["start_epoch"], state["checkpoint_epoch"]
        if resume_from_epoch > int(epochs):
            raise ValueError("Maximum epochs is below the saved completed epoch")
        history, best_score, best_f1 = state["history"], state["best_score"], state["best_f1"]
        best_threshold, best_metrics = state["best_threshold"], state["best_metrics"]
        bad_epochs, best_epoch = state["bad_epochs"], state["best_epoch"]
        print(f"GATv2 RESUME verified: saved_epoch={resume_from_epoch}, next_epoch={start_epoch}, "
              f"best_epoch={best_epoch}, bad_epochs={bad_epochs}; optimizer and RNG restored", flush=True)
    for epoch in range(start_epoch, int(epochs) + 1):
        if bad_epochs >= int(early_stop_patience):
            break
        model.train()
        train_losses = []
        bce_losses = []
        conflict_losses = []
        for graph in train_graphs:
            if not graph.node_labels.numel():
                continue  # Empty scenes remain in the disk dataset and its audit.
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                graph.node_features.to(device),
                graph.edge_index.to(device),
                graph.edge_features.to(device),
            )
            labels = graph.node_labels.to(device)
            bce_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            conflict_loss = _conflict_ranking_loss(
                logits,
                labels,
                graph.edge_index.to(device),
                graph.edge_features.to(device),
                margin=float(conflict_margin),
            )
            loss = bce_loss + float(conflict_loss_weight) * conflict_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            bce_losses.append(float(bce_loss.detach().cpu()))
            conflict_losses.append(float(conflict_loss.detach().cpu()))
        val_scores, val_labels, val_loss = predict_graphs(model, val_graphs, device)
        threshold, metrics = _choose_threshold(
            val_scores,
            val_labels,
            objective=str(threshold_objective),
            min_pt=float(min_pt),
            max_pf=float(max_pf),
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
            "train_bce_loss": float(np.mean(bce_losses)) if bce_losses else 0.0,
            "train_conflict_loss": float(np.mean(conflict_losses)) if conflict_losses else 0.0,
            "val_loss": float(val_loss),
            "threshold": float(threshold),
            "val_metrics": metrics,
        }
        history.append(row)
        score = _threshold_score(
            metrics,
            objective=str(threshold_objective),
            min_pt=float(min_pt),
            max_pf=float(max_pf),
        )
        improved = best_score is None or score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_f1 = float(metrics["F1"])
            best_threshold = float(threshold)
            best_metrics = dict(metrics)
            bad_epochs = 0
            _save_checkpoint(
                {
                    "model": model.state_dict(),
                    "node_feature_dim": node_dim,
                    "edge_feature_dim": edge_dim,
                    "hidden_dim": int(hidden_dim),
                    "layers": int(layers),
                    "dropout": float(dropout),
                    "threshold": best_threshold,
                    "threshold_objective": str(threshold_objective),
                    "threshold_min_pt": float(min_pt),
                    "threshold_max_pf": float(max_pf),
                    "conflict_loss_weight": float(conflict_loss_weight),
                    "conflict_margin": float(conflict_margin),
                    "threshold_metrics": best_metrics,
                    "epoch": epoch,
                },
                output_path / "best.pt",
            )
        else:
            bad_epochs += 1
        _save_checkpoint(
            {
                "model": model.state_dict(),
                "node_feature_dim": node_dim,
                "edge_feature_dim": edge_dim,
                "hidden_dim": int(hidden_dim),
                "layers": int(layers),
                "dropout": float(dropout),
                "threshold": best_threshold,
                "threshold_objective": str(threshold_objective),
                "threshold_min_pt": float(min_pt),
                "threshold_max_pf": float(max_pf),
                "conflict_loss_weight": float(conflict_loss_weight),
                "conflict_margin": float(conflict_margin),
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                "early_stop_patience": int(early_stop_patience), "lr": float(lr),
                "weight_decay": float(weight_decay), "train_pos_weight": pos_weight.detach().cpu(),
                "history": history,
            },
            output_path / "last.pt",
        )
        print(
            "GATv2 epoch=%03d train_loss=%.6f bce=%.6f conflict=%.6f val_loss=%.6f th=%.4f F1=%.4f Pt=%.4f Pf=%.4f"
            % (
                epoch,
                float(row["train_loss"]),
                float(row["train_bce_loss"]),
                float(row["train_conflict_loss"]),
                float(val_loss),
                float(threshold),
                float(metrics["F1"]),
                float(metrics["Pt"]),
                float(metrics["Pf_paper"]),
            ),
            flush=True,
        )
        if bad_epochs >= int(early_stop_patience):
            break
    (output_path / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_path / "threshold.json").write_text(
        json.dumps(
            {
                "selected_threshold": best_threshold,
                "objective": str(threshold_objective),
                "min_pt": float(min_pt),
                "max_pf": float(max_pf),
                "conflict_loss_weight": float(conflict_loss_weight),
                "conflict_margin": float(conflict_margin),
                "best_f1": best_f1,
                "best_metrics": best_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "best_metrics": best_metrics,
        "threshold_objective": str(threshold_objective),
        "min_pt": float(min_pt),
        "max_pf": float(max_pf),
        "conflict_loss_weight": float(conflict_loss_weight),
        "conflict_margin": float(conflict_margin),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "resume_from_epoch": resume_from_epoch,
        "train_graph_stats": _graph_dataset_stats(train_graphs),
        "val_graph_stats": _graph_dataset_stats(val_graphs),
    }


@torch.no_grad()
def predict_graphs(
    model: CandidateGATv2PostProcessor,
    graphs: Sequence[CandidateGraph],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    model.eval()
    scores: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    losses: list[float] = []
    for graph in graphs:
        if not graph.node_labels.numel():
            continue
        logits = model(graph.node_features.to(device), graph.edge_index.to(device), graph.edge_features.to(device))
        label = graph.node_labels.to(device)
        loss = F.binary_cross_entropy_with_logits(logits, label)
        scores.append(torch.sigmoid(logits).detach().cpu())
        labels.append(label.detach().cpu())
        losses.append(float(loss.detach().cpu()))
    return (torch.cat(scores) if scores else torch.empty(0),
            torch.cat(labels) if labels else torch.empty(0),
            float(np.mean(losses)) if losses else 0.0)


def load_postprocessor(checkpoint_path: str | Path, device_name: str) -> tuple[CandidateGATv2PostProcessor, float]:
    device = torch.device(device_name if str(device_name) == "cpu" or torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(checkpoint_path), map_location=device)
    model = CandidateGATv2PostProcessor(
        int(payload["node_feature_dim"]),
        int(payload["edge_feature_dim"]),
        int(payload["hidden_dim"]),
        int(payload["layers"]),
        float(payload["dropout"]),
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, float(payload.get("threshold", 0.5))


@torch.no_grad()
def evaluate_gatv2_scene(
    context: BaseModelContext,
    postprocessor: CandidateGATv2PostProcessor,
    gnn_threshold: float,
    lambdas: tuple[int, ...],
    output_dir: str | Path,
    scene_runs: int,
    seed_offset: int,
    max_soft_neighbors: int,
) -> dict[str, dict[int, dict[str, float]]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results = {"scene_binary": {}, "scene_greedy": {}, "scene_gatv2": {}}
    for lambda_value in lambdas:
        rng = np.random.default_rng(int(context.cfg.seed) + int(seed_offset) + 700001 + int(lambda_value) * 101)
        rows = {"scene_binary": [], "scene_greedy": [], "scene_gatv2": []}
        for _ in range(int(scene_runs)):
            _synchronize_device(context.device)
            common_start = time.perf_counter()
            scene = generate_paper_scene(rng, context.cfg, float(lambda_value))
            candidates = generate_scene_candidates(scene, context.cfg)
            scored = _score_candidates(
                context.model,
                candidates,
                context.cfg,
                context.min_values,
                context.scale,
                context.device,
            )
            _synchronize_device(context.device)
            common_elapsed = time.perf_counter() - common_start

            binary_start = time.perf_counter()
            binary_selected = threshold_select_scene_tracks(scored, context.threshold)
            binary_elapsed = time.perf_counter() - binary_start

            greedy_start = time.perf_counter()
            greedy_selected = greedy_select_scene_tracks(scored, context.threshold)
            greedy_elapsed = time.perf_counter() - greedy_start

            _synchronize_device(context.device)
            gatv2_start = time.perf_counter()
            graph = build_candidate_graph(binary_selected, dt=context.cfg.dt, max_soft_neighbors=int(max_soft_neighbors))
            if graph.node_features.shape[0] == 0:
                gatv2_selected: list[CandidateTrack] = []
            else:
                logits = postprocessor(
                    graph.node_features.to(context.device),
                    graph.edge_index.to(context.device),
                    graph.edge_features.to(context.device),
                )
                gatv2_selected = select_gnn_scene_tracks(binary_selected, logits, float(gnn_threshold))
            _synchronize_device(context.device)
            gatv2_elapsed = time.perf_counter() - gatv2_start

            for mode, selected, postprocess_elapsed in (
                ("scene_binary", binary_selected, binary_elapsed),
                ("scene_greedy", greedy_selected, greedy_elapsed),
                ("scene_gatv2", gatv2_selected, gatv2_elapsed),
            ):
                true_targets = {int(candidate.target_id) for candidate in selected if int(candidate.label) == 1}
                false_count = sum(1 for candidate in selected if int(candidate.label) == 0)
                rows[mode].append(
                    SceneRunResult(
                        true_initiated=len(true_targets),
                        false_initiated=false_count,
                        total_initiated=len(selected),
                        target_count=int(context.cfg.scene_eval_targets or context.cfg.num_targets),
                        runtime_sec=common_elapsed + postprocess_elapsed,
                        candidate_count=len(candidates),
                        common_runtime_sec=common_elapsed,
                        postprocess_runtime_sec=postprocess_elapsed,
                    )
                )
        lambda_dir = output_path / ("lambda_%03d" % int(lambda_value))
        lambda_dir.mkdir(parents=True, exist_ok=True)
        for mode in rows:
            metrics = scene_initiation_metrics(rows[mode])
            metrics.update(
                {
                    "evaluation_mode": mode,
                    "lambda_clutter": float(lambda_value),
                    "base_threshold": float(context.threshold),
                    "gnn_threshold": float(gnn_threshold),
                }
            )
            results[mode][int(lambda_value)] = metrics
            (lambda_dir / ("metrics_%s.json" % mode)).write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    for mode, rows_by_lambda in results.items():
        table = render_paper_table_rows({"GATv2": rows_by_lambda})
        (output_path / ("paper_table_%s.md" % mode)).write_text(table, encoding="utf-8")
        if mode == "scene_gatv2":
            (output_path / "paper_table_scene_gnn.md").write_text(table, encoding="utf-8")
    _write_summary(output_path, results)
    return results


def _pos_weight(graphs: Sequence[CandidateGraph]) -> torch.Tensor:
    stats = _graph_dataset_stats(graphs)
    return torch.tensor([stats["negative_nodes"] / max(stats["positive_nodes"], 1.0)], dtype=torch.float32)


def _conflict_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    edge_index: torch.Tensor,
    edge_features: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    if edge_index.numel() == 0 or edge_features.numel() == 0:
        return logits.new_tensor(0.0)
    shared_mask = edge_features[:, 0] > 0.5
    if not bool(shared_mask.any()):
        return logits.new_tensor(0.0)
    src = edge_index[0, shared_mask].long()
    dst = edge_index[1, shared_mask].long()
    src_label = labels[src] > 0.5
    dst_label = labels[dst] > 0.5
    pos_src = src_label & (~dst_label)
    pos_dst = (~src_label) & dst_label
    losses = []
    if bool(pos_src.any()):
        losses.append(F.relu(float(margin) - (logits[src[pos_src]] - logits[dst[pos_src]])))
    if bool(pos_dst.any()):
        losses.append(F.relu(float(margin) - (logits[dst[pos_dst]] - logits[src[pos_dst]])))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.cat(losses).mean()


def _graph_dataset_stats(graphs: Sequence[CandidateGraph]) -> dict[str, float]:
    graph_count = len(graphs)
    node_counts, edge_counts = [], []
    positives = negatives = 0.0
    for graph in graphs:
        node_counts.append(int(graph.node_features.shape[0]))
        edge_counts.append(int(graph.edge_index.shape[1]))
        positives += float((graph.node_labels > 0.5).sum())
        negatives += float((graph.node_labels <= 0.5).sum())
    total_nodes = positives + negatives
    return {
        "graph_count": float(graph_count),
        "empty_graph_count": float(sum(n == 0 for n in node_counts)),
        "node_count_total": float(total_nodes),
        "node_count_mean": float(np.mean(node_counts)) if node_counts else 0.0,
        "node_count_min": float(min(node_counts)) if node_counts else 0.0,
        "node_count_max": float(max(node_counts)) if node_counts else 0.0,
        "edge_count_mean": float(np.mean(edge_counts)) if edge_counts else 0.0,
        "positive_nodes": positives,
        "negative_nodes": negatives,
        "positive_fraction": positives / max(total_nodes, 1.0),
    }


def _choose_threshold(
    scores: torch.Tensor,
    labels: torch.Tensor,
    objective: str = "f1",
    min_pt: float = 0.95,
    max_pf: float = 0.10,
) -> tuple[float, dict[str, float]]:
    from binary_track_initiation_6f.common.metrics import binary_initiation_metrics, choose_validation_threshold

    if str(objective).lower() in {"fixed_0p5", "fixed_0.5", "fixed"}:
        metrics = binary_initiation_metrics(scores, labels, threshold=0.5)
        return 0.5, metrics

    if str(objective).lower() in {"f1", "val_f1"}:
        selection = choose_validation_threshold(scores, labels, objective="f1")
        if float(selection.threshold) >= 0.5:
            return float(selection.threshold), selection.metrics
        metrics = binary_initiation_metrics(scores, labels, threshold=0.5)
        return 0.5, metrics

    if str(objective).lower() not in {"pt_constrained_pf", "recall_pf", "high_pt_low_pf"}:
        raise ValueError(f"Unsupported GATv2 threshold objective: {objective}")

    selection = choose_validation_threshold(scores, labels, objective="f1")
    feasible = [row for row in selection.sweep if float(row["Pt"]) >= float(min_pt)]
    if feasible:
        pf_constrained = [row for row in feasible if float(row["Pf_paper"]) <= float(max_pf)]
        if pf_constrained:
            best = max(
                pf_constrained,
                key=lambda row: (
                    float(row["F1"]),
                    float(row["Pt"]),
                    -float(row["Pf_paper"]),
                    -float(row["FPR_candidate"]),
                    -abs(float(row["threshold"]) - 0.5),
                ),
            )
            return float(best["threshold"]), best
        best = min(
            feasible,
            key=lambda row: (
                float(row["Pf_paper"]),
                float(row["FPR_candidate"]),
                -float(row["F1"]),
                -float(row["Pt"]),
            ),
        )
        return float(best["threshold"]), best
    best = max(selection.sweep, key=lambda row: (float(row["Pt"]), float(row["F1"]), -float(row["Pf_paper"])))
    return float(best["threshold"]), best


def _threshold_score(
    metrics: dict[str, float],
    objective: str = "f1",
    min_pt: float = 0.95,
    max_pf: float = 0.10,
) -> tuple[float, ...]:
    if str(objective).lower() in {"fixed_0p5", "fixed_0.5", "fixed"}:
        return (
            float(metrics["F1"]),
            float(metrics["Pt"]),
            -float(metrics["Pf_paper"]),
            -float(metrics.get("FPR_candidate", 0.0)),
        )
    if str(objective).lower() in {"f1", "val_f1"}:
        return (
            float(metrics["F1"]),
            float(metrics["Pt"]),
            -float(metrics["Pf_paper"]),
            -float(metrics.get("FPR_candidate", 0.0)),
        )
    if float(metrics["Pt"]) >= float(min_pt) and float(metrics["Pf_paper"]) <= float(max_pf):
        return (
            1.0,
            float(metrics["F1"]),
            float(metrics["Pt"]),
            -float(metrics["Pf_paper"]),
            -float(metrics.get("FPR_candidate", 0.0)),
            -abs(float(metrics.get("threshold", 0.0)) - 0.5),
        )
    if float(metrics["Pt"]) >= float(min_pt):
        return (
            0.5,
            -float(metrics["Pf_paper"]),
            -float(metrics.get("FPR_candidate", 0.0)),
            float(metrics["F1"]),
            float(metrics["Pt"]),
        )
    return (
        0.0,
        float(metrics["Pt"]),
        float(metrics["F1"]),
        -float(metrics["Pf_paper"]),
    )


def _write_summary(output_path: Path, results: dict[str, dict[int, dict[str, float]]]) -> None:
    lines = [
        "| mode | mean Pt (%) | mean Pf (%) | mean Ta (s) | common Ta (s) | postprocess Ta (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("scene_binary", "scene_greedy", "scene_gatv2"):
        rows = list(results[mode].values())
        mean_pt = float(np.mean([100.0 * float(row["Pt"]) for row in rows])) if rows else 0.0
        mean_pf = float(np.mean([100.0 * float(row["Pf_paper"]) for row in rows])) if rows else 0.0
        mean_ta = float(np.mean([float(row["Ta_sec"]) for row in rows])) if rows else 0.0
        mean_common_ta = float(np.mean([float(row.get("common_Ta_sec", 0.0)) for row in rows])) if rows else 0.0
        mean_post_ta = float(np.mean([float(row.get("postprocess_Ta_sec", 0.0)) for row in rows])) if rows else 0.0
        lines.append(
            "| %s | %.4f | %.4f | %.6f | %.6f | %.6f |"
            % (mode, mean_pt, mean_pf, mean_ta, mean_common_ta, mean_post_ta)
        )
    (output_path / "summary_compare_binary_greedy_gatv2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _synchronize_device(device: torch.device) -> None:
    if str(device.type) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


LOCAL_HARD_VERSION = "square_local_hard_v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frontend_fingerprint(context: BaseModelContext) -> dict[str, str]:
    """Hash live tensors as well as their sealed source files; no parameter copies retained."""
    def tensor_hash(items):
        digest = hashlib.sha256()
        for name, tensor in items:
            tensor = tensor.detach().cpu().contiguous()
            digest.update(str((name, tuple(tensor.shape), str(tensor.dtype))).encode())
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()

    result = {"model_state_sha256": tensor_hash(sorted(context.model.state_dict().items())),
              "normalization_state_sha256": tensor_hash((("min", context.min_values), ("scale", context.scale)))}
    for key, path in (("checkpoint_sha256", context.checkpoint_path),
                      ("normalization_sha256", context.normalization_path)):
        if path is not None:
            result[key] = file_sha256(path)
    return result


def assert_frontend_immutable(context: BaseModelContext, expected: dict[str, str]) -> None:
    if (context.model.training or any(p.requires_grad or p.grad is not None for p in context.model.parameters())
            or frontend_fingerprint(context) != expected):
        raise RuntimeError("Frozen frontend checkpoint, parameters or normalization changed")


def validate_audited_local_dataset(data: str | Path, expected_protocol: str | None = None) -> dict:
    """Verify the released formal manifest and every sealed file, without rebuilding."""
    root = Path(data).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest.get("protocol")
    if protocol not in LOCAL_HARD_PROTOCOLS or (expected_protocol is not None and protocol != expected_protocol):
        raise ValueError("Dataset manifest protocol differs from the requested local protocol")
    if not manifest.get("formal"):
        raise ValueError("Development datasets cannot be used for formal training/evaluation")
    audit = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if audit.get("passed") is not True or audit.get("manifest_sha256") != file_sha256(root / "manifest.json"):
        raise ValueError("Dataset manifest changed after audit or audit did not pass")
    hashes = manifest.get("sha256", {})
    required = {"train.pt", "val.pt", "normalization.pt", "run_config.json", "scenes.jsonl", "sealed_test_plan.json"}
    if not required.issubset(hashes):
        raise ValueError("Audited manifest is missing required sealed file hashes")
    for name, digest in hashes.items():
        path = (root / name).resolve()
        if root not in path.parents or file_sha256(path) != digest:
            raise ValueError(f"Dataset hash mismatch or unsafe path: {name}")
    cfg = load_config(root / "run_config.json")
    from dataset_v2.local_clutter_protocol import protocol_mus
    if cfg.local_clutter_protocol != protocol or cfg.local_clutter_mu not in protocol_mus(protocol):
        raise ValueError("Dataset config differs from its manifest protocol/mu")
    if ((cfg.sequence_length, cfg.feature_dim, cfg.scene_geometry, cfg.scene_score_threshold) != (6, 11, "square", 0.5)
            or cfg.candidate_max_neighbors is not None or cfg.scene_candidate_limit is not None):
        raise ValueError("Local protocol requires fixed 6x11 square inputs, threshold 0.5 and no truncation")
    return manifest


def read_local_scene_manifest(manifest_path: str | Path, role: str,
                              expected_protocol: str | None = None) -> tuple[Path, list[dict]]:
    """Read metadata only. Never load scenes belonging to another role."""
    path = Path(manifest_path).resolve()
    if path.is_dir():
        path = path / "manifest.json"
    root = path.parent
    meta_path = root / "manifest.json" if path.suffix == ".jsonl" else path
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    protocol = meta.get("protocol")
    if protocol not in LOCAL_HARD_PROTOCOLS or (expected_protocol is not None and protocol != expected_protocol):
        raise ValueError("Scene manifest protocol differs from the requested local protocol")
    from dataset_v2.local_clutter_protocol import protocol_mus
    allowed_mus = protocol_mus(protocol)
    if meta.get("formal"):
        validate_audited_local_dataset(root, protocol)
    scene_path = path if path.suffix == ".jsonl" else root / "scenes.jsonl"
    rows, ids, parents = [], set(), {}
    with scene_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if float(row["local_mu"]) not in allowed_mus:
                raise ValueError(f"Scene manifest {protocol} does not allow mu={row['local_mu']}")
            scene_id, parent = row["scene_id"], row["parent_scene_id"]
            if scene_id in ids:
                raise ValueError(f"Duplicate scene_id: {scene_id}")
            ids.add(scene_id)
            if parent in parents and parents[parent] != row["role"]:
                raise ValueError(f"Parent crosses scene roles: {parent}")
            parents[parent] = row["role"]
            if row["role"] == role:
                scene_file = (root / row["path"]).resolve()
                if root not in scene_file.parents:
                    raise ValueError("Scene path escapes data root")
                rows.append(row)
    if not rows:
        raise ValueError(f"No scenes in manifest for role {role}")
    return root, rows


def load_manifest_scene(root: Path, row: dict):
    from dataset_v2.local_clutter_protocol import load_scene

    path = root / row["path"]
    if file_sha256(path) != row["sha256"]:
        raise ValueError(f"Scene SHA256 mismatch: {row['scene_id']}")
    scene = load_scene(path)
    for key in ("scene_id", "parent_scene_id", "clutter_lambda", "local_mu", "uniform_control"):
        value = getattr(scene, key, None)
        if value is not None and value != row[key]:
            raise ValueError(f"Scene metadata differs from manifest: {key}")
    return scene


class DiskGraphDataset(Sequence):
    """Scene-indexed CPU graphs. Empty scenes occupy entries; no graph cache."""
    def __init__(self, output_dir: str | Path):
        self.root = Path(output_dir)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.entries = self.manifest["graphs"]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise TypeError("Use individual indices; materializing graph slices is disabled")
        row = self.entries[index]
        path = self.root / row["path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Graph SHA256 mismatch: {path}")
        return torch.load(path, map_location="cpu", weights_only=False)["graph"]


def candidate_source_audit(scene, candidates, selected, cfg, logic_selected=None):
    """Source/identity information stays in audit records, never in graph features."""
    logic_selected = logic_select_scene_tracks(candidates, cfg) if logic_selected is None else logic_selected
    logic_keys = {tuple(c.point_keys) for c in logic_selected}
    retained_keys = {tuple(c.point_keys) for c in selected}
    true_by_key = {}
    for c in candidates:
        if c.label:
            for key in c.point_keys:
                true_by_key.setdefault(key, []).append(c)
    details = []
    sources = getattr(scene, "source_kind_by_frame", None)
    parents = getattr(scene, "local_parent_target_ids_by_frame", None)
    uids = getattr(scene, "point_uids_by_frame", None)
    for index, c in enumerate(candidates):
        kinds = [str(sources[f][i]) for f, i in c.point_keys] if sources is not None else [
            "true" if int(t) >= 0 else "uniform" for t in c.target_ids]
        anchors = []
        for (f, i), kind, tid in zip(c.point_keys, kinds, c.target_ids):
            anchors.append(int(tid) if kind == "true" else
                           int(parents[f][i]) if kind == "local" and parents is not None else -1)
        counts = {a: anchors.count(a) for a in set(anchors) if a >= 0}
        anchor = max(counts, key=counts.get) if counts else -1
        eligible = not c.label and "local" in kinds and counts.get(anchor, 0) >= 4
        logic_chosen = tuple(c.point_keys) in logic_keys
        conflicts = {t.target_id: t for key in c.point_keys for t in true_by_key.get(key, [])}
        h2 = eligible and not logic_chosen and _passes_full_track_gate(c.points, cfg) and any(
            _logic_motion_score(c.points, cfg) >= _logic_motion_score(t.points, cfg) for t in conflicts.values())
        hard_kind = ("H1" if logic_chosen else "H2" if h2 else "H3") if eligible else None
        details.append({"candidate_index": index, "point_keys": c.point_keys,
                        "point_uids": [str(uids[f][i]) for f, i in c.point_keys] if uids is not None else [],
                        "label": int(c.label), "target_id": int(c.target_id), "score": float(c.score),
                        "source_kinds": kinds, "local_point_count": kinds.count("local"),
                        "uniform_point_count": kinds.count("uniform"), "anchor_target_id": anchor,
                        "hard_kind": hard_kind, "conflicting_true_targets": sorted(conflicts),
                        "logic_selected": logic_chosen, "retained": tuple(c.point_keys) in retained_keys})
    target_count = len(scene.target_tracks)
    summary = {"target_count": target_count, "point_counts_by_frame": [len(p) for p in scene.points_by_frame],
               "raw_cartesian_candidate_count": math.prod(len(p) for p in scene.points_by_frame),
               "gate_candidate_count": len(candidates), "node_count": len(selected),
               "gate_true_target_recall": len({c.target_id for c in candidates if c.label}) / max(target_count, 1),
               "frontend_true_target_recall": len({c.target_id for c in selected if c.label}) / max(target_count, 1)}
    summary["source_point_counts"] = {kind: sum(sum(str(x) == kind for x in frame) for frame in sources)
                                      if sources is not None else None for kind in ("true", "uniform", "local")}
    strata = {"positive": lambda d: d["label"] == 1, "negative": lambda d: d["label"] == 0,
              "local_negative": lambda d: d["label"] == 0 and d["local_point_count"] > 0,
              "uniform_only_negative": lambda d: d["label"] == 0 and d["local_point_count"] == 0 and d["uniform_point_count"] > 0,
              "identity_mix_negative": lambda d: d["label"] == 0 and not d["local_point_count"] and not d["uniform_point_count"],
              "logic_false_selected": lambda d: d["label"] == 0 and d["logic_selected"],
              "true_conflicting_negative": lambda d: d["label"] == 0 and bool(d["conflicting_true_targets"])}
    strata.update({kind: lambda d, k=kind: d["hard_kind"] == k for kind in ("H1", "H2", "H3")})
    for name, predicate in strata.items():
        pool = [d for d in details if predicate(d)]
        retained = sum(d["retained"] for d in pool)
        summary[name] = {"gate": len(pool), "retained": retained,
                         "retention": retained / len(pool) if pool else None}
    return summary, details


@torch.no_grad()
def build_graph_dataset_from_manifest(context: BaseModelContext, manifest_path: str | Path,
                                      role: str, output_dir: str | Path,
                                      max_soft_neighbors: int = 6) -> DiskGraphDataset:
    if role not in {"graph_train", "graph_val"}:
        raise ValueError("Graph building only accepts graph_train/graph_val; test scenes are sealed")
    protocol = getattr(context.cfg, "local_clutter_protocol", None)
    if protocol not in LOCAL_HARD_PROTOCOLS or context.threshold != 0.5:
        raise ValueError("Local graph building requires its versioned config and fixed threshold 0.5")
    from dataset_v2.local_clutter_protocol import protocol_mus
    if context.cfg.local_clutter_mu not in protocol_mus(protocol):
        raise ValueError("Graph config mu is not allowed by its protocol")
    if not 0 <= int(max_soft_neighbors) <= 6 or (protocol != LOCAL_HARD_VERSION and int(max_soft_neighbors) != 6):
        raise ValueError("Local protocol requires six soft neighbors (legacy permits fewer)")
    root, rows = read_local_scene_manifest(manifest_path, role, expected_protocol=protocol)
    output = Path(output_dir).resolve()
    if output == root or root in output.parents:
        raise ValueError("Graph outputs must not modify the sealed data root")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Graph output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    context.model.eval().requires_grad_(False)
    for parameter in context.model.parameters():
        parameter.grad = None
    fingerprint = frontend_fingerprint(context)
    entries = []
    with (output / "audit.jsonl").open("w", encoding="utf-8") as audit, (output / "candidates.jsonl").open("w", encoding="utf-8") as candidate_audit:
        for index, row in enumerate(rows):
            started = time.perf_counter()
            try:
                scene = load_manifest_scene(root, row)
                candidates = generate_scene_candidates(scene, context.cfg)
                scored = _score_candidates(context.model, candidates, context.cfg, context.min_values, context.scale, context.device)
                selected = threshold_select_scene_tracks(scored, 0.5)  # Deliberately no pregraph greedy.
                graph = build_candidate_graph(selected, dt=context.cfg.dt, max_soft_neighbors=int(max_soft_neighbors))
                if not torch.isfinite(graph.node_features).all() or not torch.isfinite(graph.edge_features).all():
                    raise ValueError("Nonfinite graph features")
                summary, details = candidate_source_audit(scene, scored, selected, context.cfg)
                summary.update({**row, "empty": not bool(selected), "edge_count": int(graph.edge_index.shape[1]),
                                "hard_conflict_edges_directed": int((graph.edge_features[:, 0] > 0.5).sum()),
                                "runtime_sec": time.perf_counter() - started})
                for detail in details:
                    candidate_audit.write(json.dumps({"scene_id": row["scene_id"], **detail}) + "\n")
                path = output / f"graph_{index:06d}.pt"
                _save_checkpoint({"graph": graph, "scene_id": row["scene_id"]}, path)
                entries.append({"scene_id": row["scene_id"], "path": path.name, "sha256": file_sha256(path),
                                "empty": not bool(selected)})
                audit.write(json.dumps(summary) + "\n")
                audit.flush()
                assert_frontend_immutable(context, fingerprint)
            except Exception as exc:
                audit.write(json.dumps({**row, "error": f"{type(exc).__name__}: {exc}", "complete": False}) + "\n")
                raise  # Never truncate, silently skip a difficult scene, or resample.
    manifest = {"protocol": protocol, "role": role, "frontend_threshold": 0.5,
                "source_manifest_sha256": file_sha256(root / "scenes.jsonl"), "frontend": fingerprint,
                "max_soft_neighbors": int(max_soft_neighbors), "node_dim": 13, "edge_dim": 6,
                "scene_count": len(rows), "graphs": entries, "complete": True}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return DiskGraphDataset(output)
