from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.config import load_config
from binary_track_initiation_6f.common.training import evaluate_model, train_model
from binary_track_initiation_6f.run_lambda_sweep import render_paper_table_rows


MODEL_FACTORIES = {
    "DATCN": DATCN,
    "TTGN": TTGN,
}


def lambda_tag(value: int) -> str:
    return "lambda_%03d" % int(value)


def eval_modes_for_model(model_name: str) -> tuple[str, ...]:
    if str(model_name) in {"DATCN", "TTGN"}:
        return ("scene_binary", "scene_greedy")
    raise ValueError("unsupported model: %s" % model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shared-dataset six-frame DATCN/TTGN training and per-lambda evaluation.")
    parser.add_argument("--config", default="binary_track_initiation_6f/DATCN/config.yaml")
    parser.add_argument("--data-dir", default="binary_track_initiation_6f/data/paper6f_v2_shared")
    parser.add_argument("--outputs-dir", default="binary_track_initiation_6f/outputs/paper6f_v2_shared")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", nargs="+", default=["DATCN", "TTGN"])
    parser.add_argument("--lambdas", nargs="+", type=int, default=[50, 100, 150, 200, 250])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--scene-runs", type=int, default=None)
    parser.add_argument("--train-positive-samples", type=int, default=None)
    parser.add_argument("--train-negative-samples", type=int, default=None)
    parser.add_argument("--val-positive-samples", type=int, default=None)
    parser.add_argument("--val-negative-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    override_values = {
        "protocol_name": "paper6f_v2",
        "sequence_length": 6,
        "epochs": args.epochs,
        "scene_monte_carlo_runs": args.scene_runs,
        "positive_train_samples": args.train_positive_samples,
        "negative_train_samples": args.train_negative_samples,
        "candidate_eval_positive_samples": args.val_positive_samples,
        "candidate_eval_negative_samples": args.val_negative_samples,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "clutter_lambdas": tuple(int(value) for value in args.lambdas),
    }
    if args.smoke:
        override_values.update(
            {
                "epochs": 1 if args.epochs is None else args.epochs,
                "scene_monte_carlo_runs": 1 if args.scene_runs is None else args.scene_runs,
                "positive_train_samples": 24 if args.train_positive_samples is None else args.train_positive_samples,
                "negative_train_samples": 24 if args.train_negative_samples is None else args.train_negative_samples,
                "candidate_eval_positive_samples": 12 if args.val_positive_samples is None else args.val_positive_samples,
                "candidate_eval_negative_samples": 12 if args.val_negative_samples is None else args.val_negative_samples,
                "batch_size": 8 if args.batch_size is None else args.batch_size,
                "hidden_dim": 16 if args.hidden_dim is None else args.hidden_dim,
                "scene_eval_targets": 2,
            }
        )
    cfg = replace(cfg, **{key: value for key, value in override_values.items() if value is not None})

    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, dict[str, dict[int, dict[str, float]]]] = {
        "scene_binary": {},
        "scene_greedy": {},
    }
    for model_index, model_name in enumerate([str(value) for value in args.models]):
        if model_name not in MODEL_FACTORIES:
            raise ValueError("unsupported model: %s" % model_name)
        model_factory = MODEL_FACTORIES[model_name]
        model_dir = outputs_dir / model_name
        train_model(
            model_name,
            model_factory,
            cfg,
            data_dir,
            model_dir,
            str(args.device),
            epochs_override=args.epochs,
            rebuild_data=bool(args.rebuild_data and model_index == 0),
        )
        evaluate_model(model_name, model_factory, cfg, data_dir, model_dir, str(args.device), eval_mode="candidate")
        for lambda_value in cfg.clutter_lambdas:
            eval_cfg = replace(cfg, clutter_lambdas=(int(lambda_value),))
            lambda_dir = model_dir / lambda_tag(int(lambda_value))
            for mode in eval_modes_for_model(model_name):
                metrics = evaluate_model(
                    model_name,
                    model_factory,
                    eval_cfg,
                    data_dir,
                    lambda_dir,
                    str(args.device),
                    checkpoint=str(model_dir / "best.pt"),
                    eval_mode=mode,
                )
                all_metrics[mode].setdefault(model_name, {})[int(lambda_value)] = metrics

    for mode, rows in all_metrics.items():
        if not rows:
            continue
        table = render_paper_table_rows(rows)
        (outputs_dir / ("paper_table_%s.md" % mode)).write_text(table, encoding="utf-8")
        if mode == "scene_binary":
            (outputs_dir / "paper_table.md").write_text(table, encoding="utf-8")
    (outputs_dir / "run_config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
