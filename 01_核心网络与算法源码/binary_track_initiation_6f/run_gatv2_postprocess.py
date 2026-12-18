from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.graph_postprocess.pipeline import (
    build_graph_dataset,
    evaluate_gatv2_scene,
    load_base_model_context,
    load_postprocessor,
    train_gatv2_postprocessor,
)


MODEL_FACTORIES = {
    "DATCN": DATCN,
    "TTGN": TTGN,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate GATv2 candidate-track graph post-processing.")
    parser.add_argument("--base-model", choices=tuple(MODEL_FACTORIES), default="DATCN")
    parser.add_argument(
        "--source-output-dir",
        default="binary_track_initiation_6f/outputs/formal6f_shared_dt5_20260528_112135",
    )
    parser.add_argument(
        "--data-dir",
        default="binary_track_initiation_6f/data/formal6f_shared_dt5_20260528_112135",
    )
    parser.add_argument("--output-dir", default="binary_track_initiation_6f/outputs/gatv2_postprocess")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lambdas", nargs="+", type=int, default=[50, 100, 150, 200, 250])
    parser.add_argument("--train-scenes-per-lambda", type=int, default=24)
    parser.add_argument("--val-scenes-per-lambda", type=int, default=8)
    parser.add_argument("--eval-scenes-per-lambda", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--max-soft-neighbors", type=int, default=6)
    parser.add_argument(
        "--gat-threshold-objective",
        choices=("f1", "pt_constrained_pf", "fixed_0p5"),
        default="fixed_0p5",
        help="Validation objective for selecting the saved GATv2 threshold.",
    )
    parser.add_argument("--gat-min-pt", type=float, default=0.95)
    parser.add_argument("--gat-max-pf", type=float, default=0.10)
    parser.add_argument("--gat-conflict-loss-weight", type=float, default=0.0)
    parser.add_argument("--gat-conflict-margin", type=float, default=0.2)
    parser.add_argument("--gat-threshold-override", type=float, default=None)
    parser.add_argument("--seed-offset", type=int, default=920001)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.train_scenes_per_lambda = min(int(args.train_scenes_per_lambda), 1)
        args.val_scenes_per_lambda = min(int(args.val_scenes_per_lambda), 1)
        args.eval_scenes_per_lambda = min(int(args.eval_scenes_per_lambda), 1)
        args.epochs = min(int(args.epochs), 2)
        args.early_stop_patience = min(int(args.early_stop_patience), 2)
        args.hidden_dim = min(int(args.hidden_dim), 16)

    model_name = str(args.base_model)
    output_root = Path(args.output_dir) / model_name
    checkpoint_dir = output_root / "gatv2"
    output_root.mkdir(parents=True, exist_ok=True)
    context = load_base_model_context(
        model_name,
        MODEL_FACTORIES[model_name],
        args.source_output_dir,
        args.data_dir,
        args.device,
    )
    lambdas = tuple(int(value) for value in args.lambdas)
    if args.eval_only:
        checkpoint = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / "best.pt"
    else:
        print("building train graphs", flush=True)
        train_graphs = build_graph_dataset(
            context,
            lambdas,
            int(args.train_scenes_per_lambda),
            int(args.seed_offset),
            int(args.max_soft_neighbors),
        )
        print("building val graphs", flush=True)
        val_graphs = build_graph_dataset(
            context,
            lambdas,
            int(args.val_scenes_per_lambda),
            int(args.seed_offset) + 100000,
            int(args.max_soft_neighbors),
        )
        print("train_graphs=%d val_graphs=%d" % (len(train_graphs), len(val_graphs)), flush=True)
        train_summary = train_gatv2_postprocessor(
            train_graphs,
            val_graphs,
            checkpoint_dir,
            args.device,
            int(args.epochs),
            int(args.early_stop_patience),
            int(args.hidden_dim),
            int(args.layers),
            float(args.dropout),
            float(args.lr),
            float(args.weight_decay),
            str(args.gat_threshold_objective),
            float(args.gat_min_pt),
            float(args.gat_max_pf),
            float(args.gat_conflict_loss_weight),
            float(args.gat_conflict_margin),
        )
        (output_root / "train_summary.json").write_text(
            json.dumps(train_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        checkpoint = checkpoint_dir / "best.pt"
    postprocessor, gnn_threshold = load_postprocessor(checkpoint, args.device)
    if args.gat_threshold_override is not None:
        gnn_threshold = float(args.gat_threshold_override)
    print("evaluating GATv2 scene postprocess threshold=%.6f" % float(gnn_threshold), flush=True)
    results = evaluate_gatv2_scene(
        context,
        postprocessor,
        float(gnn_threshold),
        lambdas,
        output_root,
        int(args.eval_scenes_per_lambda),
        int(args.seed_offset) + 200000,
        int(args.max_soft_neighbors),
    )
    payload = {
        "base_model": model_name,
        "base_threshold": context.threshold,
        "gnn_threshold": gnn_threshold,
        "gat_threshold_objective": str(args.gat_threshold_objective),
        "gat_min_pt": float(args.gat_min_pt),
        "gat_max_pf": float(args.gat_max_pf),
        "gat_conflict_loss_weight": float(args.gat_conflict_loss_weight),
        "gat_conflict_margin": float(args.gat_conflict_margin),
        "gat_threshold_override": None if args.gat_threshold_override is None else float(args.gat_threshold_override),
        "lambdas": list(lambdas),
        "results": results,
    }
    (output_root / "run_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GATV2_POSTPROCESS_DONE", flush=True)


if __name__ == "__main__":
    main()
