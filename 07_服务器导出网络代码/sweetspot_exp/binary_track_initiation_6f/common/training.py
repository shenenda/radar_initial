from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from binary_track_initiation_6f.common.config import BinaryExperimentConfig, LOCAL_HARD_PROTOCOLS, load_config
from binary_track_initiation_6f.common.dataset import TrackCandidateDataset, build_candidate_dataset
from binary_track_initiation_6f.common.metrics import ThresholdSelection, binary_initiation_metrics, choose_validation_threshold
from binary_track_initiation_6f.common.scene_eval import evaluate_scene_model


ModelFactory = Callable[[int, int, int, float], torch.nn.Module]


def train_cli(model_name: str, model_factory: ModelFactory) -> None:
    parser = argparse.ArgumentParser(description=f"Train {model_name} on six-frame binary track initiation.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default="binary_track_initiation_6f/data/paper_style_6f_v1")
    parser.add_argument("--output-dir", default=f"binary_track_initiation_6f/outputs/{model_name}")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lambda-clutter", type=int, default=None)
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--positive-train-samples", type=int, default=None)
    parser.add_argument("--negative-train-samples", type=int, default=None)
    parser.add_argument("--candidate-eval-positive-samples", type=int, default=None)
    parser.add_argument("--candidate-eval-negative-samples", type=int, default=None)
    parser.add_argument("--scene-runs", type=int, default=None)
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()
    cfg = _config_with_overrides(
        load_config(args.config),
        args.lambda_clutter,
        args.protocol,
        args.positive_train_samples,
        args.negative_train_samples,
        args.candidate_eval_positive_samples,
        args.candidate_eval_negative_samples,
        args.scene_runs,
    )
    train_model(model_name, model_factory, cfg, Path(args.data_dir), Path(args.output_dir), args.device, args.epochs, args.rebuild_data)


def eval_cli(model_name: str, model_factory: ModelFactory) -> None:
    parser = argparse.ArgumentParser(description=f"Evaluate {model_name} on six-frame binary track initiation.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default="binary_track_initiation_6f/data/paper_style_6f_v1")
    parser.add_argument("--output-dir", default=f"binary_track_initiation_6f/outputs/{model_name}")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lambda-clutter", type=int, default=None)
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--eval-mode", choices=("candidate", "scene_binary", "scene_greedy"), default="candidate")
    parser.add_argument("--scene-runs", type=int, default=None)
    args = parser.parse_args()
    cfg = _config_with_overrides(
        load_config(args.config),
        args.lambda_clutter,
        args.protocol,
        None,
        None,
        None,
        None,
        args.scene_runs,
    )
    evaluate_model(
        model_name,
        model_factory,
        cfg,
        Path(args.data_dir),
        Path(args.output_dir),
        args.device,
        args.checkpoint,
        eval_mode=args.eval_mode,
    )


def _save_checkpoint(payload: dict, path: Path) -> None:
    """Atomic save via Python streams; old Windows Torch cannot write Unicode paths directly."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
    temporary.replace(path)


def train_model(
    model_name: str,
    model_factory: ModelFactory,
    cfg: BinaryExperimentConfig,
    data_dir: Path,
    output_dir: Path,
    device_name: str,
    epochs_override: int | None = None,
    rebuild_data: bool = False,
) -> dict[str, float]:
    set_seed(cfg.seed)
    if rebuild_data or not (data_dir / "train.pt").exists():
        build_candidate_dataset(data_dir, cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalization_path = data_dir / "normalization.pt"
    if normalization_path.exists():
        shutil.copy2(normalization_path, output_dir / "normalization.pt")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(TrackCandidateDataset(data_dir, "train"), batch_size=cfg.batch_size, shuffle=True)
    val_path = data_dir / "val.pt"
    val_loader = DataLoader(TrackCandidateDataset(data_dir, "val"), batch_size=cfg.batch_size, shuffle=False) if val_path.exists() else None
    model = model_factory(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_f1 = -1.0
    best_loss = float("inf")
    bad_epochs = 0
    history = []
    epochs = int(epochs_override or cfg.epochs)
    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, device, optimizer)
        if val_loader is None:
            row = {"epoch": epoch, "train_loss": train_loss}
            improved = bool(train_loss < best_loss)
            if improved:
                best_loss = train_loss
        else:
            val_scores, val_labels, val_loss, _ = _predict(model, val_loader, device)
            fixed_metrics = binary_initiation_metrics(val_scores, val_labels, threshold=0.5)
            if getattr(cfg, "local_clutter_protocol", None) in LOCAL_HARD_PROTOCOLS:
                threshold_selection = ThresholdSelection(0.5, "val", "fixed_0p5", fixed_metrics, [])
            else:
                threshold_selection = choose_validation_threshold(val_scores, val_labels, objective="f1")
            calibrated_metrics = threshold_selection.metrics
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "fixed_0p5": fixed_metrics,
                "val_calibrated": calibrated_metrics,
                "selected_threshold": threshold_selection.threshold,
            }
            selection_metrics = (fixed_metrics if getattr(cfg, "local_clutter_protocol", None)
                                 in LOCAL_HARD_PROTOCOLS else calibrated_metrics)
            improved = bool(selection_metrics["F1"] > best_f1)
        history.append(row)
        if improved:
            if val_loader is not None:
                best_f1 = selection_metrics["F1"]
            bad_epochs = 0
            _save_checkpoint({"model": model.state_dict(), "config": cfg.to_dict(),
                              "model_name": model_name, "epoch": epoch}, output_dir / "best.pt")
        else:
            bad_epochs += 1
        _save_checkpoint(
            {"model": model.state_dict(), "config": cfg.to_dict(), "model_name": model_name,
             "epoch": epoch, "optimizer": optimizer.state_dict(),
             "torch_rng_state": torch.get_rng_state(), "best_f1": best_f1,
             "best_loss": best_loss, "bad_epochs": bad_epochs, "history": history},
            output_dir / "last.pt",
        )
        if val_loader is None:
            print(f"{model_name} epoch={epoch:03d} train_loss={train_loss:.6f}", flush=True)
        else:
            print(
                f"{model_name} epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"fixed@0.5(Pt={fixed_metrics['Pt']:.4f}, Pf_paper={fixed_metrics['Pf_paper']:.4f}, "
                f"FPR={fixed_metrics['FPR_candidate']:.4f}, F1={fixed_metrics['F1']:.4f}) "
                f"val_calibrated(th={threshold_selection.threshold:.4f}, Pt={calibrated_metrics['Pt']:.4f}, "
                f"Pf_paper={calibrated_metrics['Pf_paper']:.4f}, FPR={calibrated_metrics['FPR_candidate']:.4f}, "
                f"F1={calibrated_metrics['F1']:.4f})",
                flush=True,
            )
        if bad_epochs >= cfg.early_stop_patience:
            break
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return history[-1] if history else {}


def evaluate_model(
    model_name: str,
    model_factory: ModelFactory,
    cfg: BinaryExperimentConfig,
    data_dir: Path,
    output_dir: Path,
    device_name: str,
    checkpoint: str | None = None,
    eval_mode: str = "candidate",
) -> dict[str, float]:
    required_split = "train.pt" if str(cfg.protocol_name) == "paper6f_v2" else "test.pt"
    if not (data_dir / required_split).exists():
        build_candidate_dataset(data_dir, cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    model = model_factory(cfg.feature_dim, cfg.sequence_length, cfg.hidden_dim, cfg.dropout).to(device)
    ckpt = Path(checkpoint) if checkpoint else output_dir / "best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    if str(cfg.protocol_name) == "paper6f_v2" and str(eval_mode) in {"scene_binary", "scene_greedy"}:
        clutter_lambda = int(cfg.clutter_lambdas[0])
        metrics, rows = evaluate_scene_model(model, cfg, data_dir, device, clutter_lambda, selection_mode=str(eval_mode))
        metrics.update({"evaluation_mode": str(eval_mode)})
        metrics.update({"threshold": float(cfg.scene_score_threshold), "lambda_clutter": float(clutter_lambda)})
        metrics_name = "metrics_scene_binary.json" if str(eval_mode) == "scene_binary" else "metrics_scene_greedy.json"
        runs_name = "scene_binary_runs.json" if str(eval_mode) == "scene_binary" else "scene_greedy_runs.json"
        (output_dir / metrics_name).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / runs_name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if str(eval_mode) == "scene_greedy":
            (output_dir / "metrics_scene.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            (output_dir / "scene_runs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return metrics
    eval_split = "val" if (data_dir / "val.pt").exists() else "test"
    if getattr(cfg, "local_clutter_protocol", None) in LOCAL_HARD_PROTOCOLS:
        threshold = 0.5
        threshold_payload = {"selection_split": "predeclared", "objective": "fixed_0p5",
                             "selected_threshold": 0.5, "test_split": eval_split}
        threshold_sweep = {"selected_threshold": 0.5, "rows": []}
    elif (data_dir / "val.pt").exists():
        val_scores, val_labels, _, _ = _predict(model, DataLoader(TrackCandidateDataset(data_dir, "val"), batch_size=cfg.batch_size), device)
        threshold_selection = choose_validation_threshold(val_scores, val_labels, objective="f1")
        threshold = threshold_selection.threshold
        threshold_payload = {
            "selection_split": threshold_selection.split,
            "objective": threshold_selection.objective,
            "selected_threshold": threshold,
            "validation_metrics": threshold_selection.metrics,
            "test_split": eval_split,
        }
        threshold_sweep = {"selected_threshold": threshold, "rows": threshold_selection.sweep}
    else:
        threshold = float(cfg.scene_score_threshold)
        threshold_payload = {
            "selection_split": "fixed",
            "objective": "paper6f_candidate_default",
            "selected_threshold": threshold,
            "test_split": eval_split,
        }
        threshold_sweep = {"selected_threshold": threshold, "rows": []}
    test_scores, test_labels, test_loss, runtime = _predict(
        model,
        DataLoader(TrackCandidateDataset(data_dir, eval_split), batch_size=cfg.batch_size),
        device,
    )
    metrics = binary_initiation_metrics(test_scores, test_labels, threshold)
    metrics.update(
        {
            "test_loss": test_loss,
            "Ta_sec": runtime["runtime_ms_per_sample"] / 1000.0,
            "evaluation_mode": "candidate",
            "evaluation_split": eval_split,
            **runtime,
        }
    )
    split_metrics = {eval_split: metrics}
    for path in sorted(data_dir.glob("test_lam*.pt")):
        split = path.stem
        scores, labels, split_loss, split_runtime = _predict(
            model,
            DataLoader(TrackCandidateDataset(data_dir, split), batch_size=cfg.batch_size),
            device,
        )
        row = binary_initiation_metrics(scores, labels, threshold)
        row.update({"test_loss": split_loss, "Ta_sec": split_runtime["runtime_ms_per_sample"] / 1000.0, **split_runtime})
        split_metrics[split] = row
    (output_dir / "threshold.json").write_text(json.dumps(threshold_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "threshold_sweep_val.json").write_text(
        json.dumps(threshold_sweep, indent=2),
        encoding="utf-8",
    )
    (output_dir / "metrics_test.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_by_split.json").write_text(json.dumps(split_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _run_epoch(model: torch.nn.Module, loader: DataLoader, device: torch.device, optimizer: torch.optim.Optimizer) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite frontend training logits")
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * labels.numel()
        total += labels.numel()
    return total_loss / max(total, 1)


@torch.no_grad()
def _predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, float, dict[str, float]]:
    model.eval()
    scores = []
    labels_out = []
    loss_sum = 0.0
    total = 0
    start = time.perf_counter()
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        logits = model(features)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite frontend validation logits")
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss_sum += float(loss.detach().cpu()) * labels.numel()
        total += labels.numel()
        scores.append(torch.sigmoid(logits).detach().cpu())
        labels_out.append(labels.detach().cpu())
    elapsed = time.perf_counter() - start
    return (
        torch.cat(scores) if scores else torch.empty(0),
        torch.cat(labels_out) if labels_out else torch.empty(0),
        loss_sum / max(total, 1),
        {"runtime_total_sec": elapsed, "runtime_ms_per_sample": 1000.0 * elapsed / max(total, 1)},
    )


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _config_with_overrides(
    cfg: BinaryExperimentConfig,
    lambda_clutter: int | None,
    protocol: str | None,
    positive_train_samples: int | None,
    negative_train_samples: int | None,
    candidate_eval_positive_samples: int | None,
    candidate_eval_negative_samples: int | None,
    scene_runs: int | None,
) -> BinaryExperimentConfig:
    values = {}
    if lambda_clutter is not None:
        values["clutter_lambdas"] = (int(lambda_clutter),)
        values["eval_samples_per_lambda"] = int(cfg.test_samples)
    if protocol is not None:
        values["protocol_name"] = str(protocol)
        if str(protocol) == "paper6f_v2":
            values["dt"] = 5.0
            values["measurement_noise_std"] = float(cfg.range_noise_std)
    if positive_train_samples is not None:
        values["positive_train_samples"] = int(positive_train_samples)
    if negative_train_samples is not None:
        values["negative_train_samples"] = int(negative_train_samples)
    if candidate_eval_positive_samples is not None:
        values["candidate_eval_positive_samples"] = int(candidate_eval_positive_samples)
    if candidate_eval_negative_samples is not None:
        values["candidate_eval_negative_samples"] = int(candidate_eval_negative_samples)
    if scene_runs is not None:
        values["scene_monte_carlo_runs"] = int(scene_runs)
    return replace(cfg, **values) if values else cfg
