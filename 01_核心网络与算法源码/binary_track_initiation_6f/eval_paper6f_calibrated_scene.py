from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from dataclasses import replace

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.config import load_config
from binary_track_initiation_6f.common.training import evaluate_model
from binary_track_initiation_6f.run_lambda_sweep import render_paper_table_rows


MODEL_FACTORIES = {
    "DATCN": DATCN,
    "TTGN": TTGN,
}


def lambda_tag(value: int) -> str:
    return "lambda_%03d" % int(value)


def eval_modes_for_model(model_name: str, include_ttgn_greedy: bool = False) -> tuple[str, ...]:
    if str(model_name) == "DATCN":
        return ("scene_binary", "scene_greedy")
    if str(model_name) == "TTGN":
        if include_ttgn_greedy:
            return ("scene_binary", "scene_greedy")
        return ("scene_binary",)
    raise ValueError("unsupported model: %s" % model_name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate six-frame scene metrics with each model's validation-calibrated threshold."
    )
    parser.add_argument(
        "--source-output-dir",
        default="binary_track_initiation_6f/outputs/formal6f_shared_dt5_20260528_112135",
        help="Completed shared-training output directory that contains model checkpoints and threshold.json files.",
    )
    parser.add_argument(
        "--data-dir",
        default="binary_track_initiation_6f/data/formal6f_shared_dt5_20260528_112135",
        help="Shared candidate dataset directory used by the source run.",
    )
    parser.add_argument(
        "--output-dir",
        default="binary_track_initiation_6f/outputs/formal6f_shared_dt5_calibrated_scene",
        help="Directory for calibrated-threshold scene evaluation outputs.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", nargs="+", default=["DATCN", "TTGN"])
    parser.add_argument("--lambdas", nargs="+", type=int, default=[50, 100, 150, 200, 250])
    parser.add_argument("--scene-runs", type=int, default=None)
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Offset added to the source run seed so scene evaluation uses a fresh Monte Carlo batch.",
    )
    parser.add_argument(
        "--include-ttgn-greedy",
        action="store_true",
        help="Also evaluate TTGN with greedy point-conflict post-processing.",
    )
    args = parser.parse_args()

    source_output_dir = Path(args.source_output_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(source_output_dir / "run_config.json")
    if args.scene_runs is not None:
        cfg = replace(cfg, scene_monte_carlo_runs=int(args.scene_runs))
    if int(args.seed_offset) != 0:
        cfg = replace(cfg, seed=int(cfg.seed) + int(args.seed_offset))

    all_metrics: dict[str, dict[str, dict[int, dict[str, float]]]] = {
        "scene_binary": {},
        "scene_greedy": {},
    }
    threshold_sources: dict[str, dict[str, object]] = {}

    for model_name in [str(value) for value in args.models]:
        if model_name not in MODEL_FACTORIES:
            raise ValueError("unsupported model: %s" % model_name)
        model_factory = MODEL_FACTORIES[model_name]
        source_model_dir = source_output_dir / model_name
        threshold_path = source_model_dir / "threshold.json"
        if not threshold_path.exists():
            raise FileNotFoundError(threshold_path)
        threshold_payload = json.loads(threshold_path.read_text(encoding="utf-8"))
        threshold = float(threshold_payload["selected_threshold"])
        threshold_sources[model_name] = threshold_payload

        print("%s calibrated_threshold=%.10f" % (model_name, threshold), flush=True)
        for lambda_value in [int(value) for value in args.lambdas]:
            eval_cfg = replace(
                cfg,
                clutter_lambdas=(int(lambda_value),),
                scene_score_threshold=threshold,
            )
            lambda_dir = output_dir / model_name / lambda_tag(int(lambda_value))
            for mode in eval_modes_for_model(model_name, bool(args.include_ttgn_greedy)):
                print(
                    "eval model=%s lambda=%d mode=%s threshold=%.10f"
                    % (model_name, int(lambda_value), mode, threshold),
                    flush=True,
                )
                metrics = evaluate_model(
                    model_name,
                    model_factory,
                    eval_cfg,
                    data_dir,
                    lambda_dir,
                    str(args.device),
                    checkpoint=str(source_model_dir / "best.pt"),
                    eval_mode=mode,
                )
                all_metrics[mode].setdefault(model_name, {})[int(lambda_value)] = metrics
                print(
                    "done model=%s lambda=%d mode=%s Pt=%.4f Pf=%.4f false=%.0f total=%.0f Ta=%.4f"
                    % (
                        model_name,
                        int(lambda_value),
                        mode,
                        100.0 * float(metrics["Pt"]),
                        100.0 * float(metrics["Pf_paper"]),
                        float(metrics["false_initiated"]),
                        float(metrics["total_initiated"]),
                        float(metrics["Ta_sec"]),
                    ),
                    flush=True,
                )

    for mode, rows in all_metrics.items():
        if not rows:
            continue
        table = render_paper_table_rows(rows)
        (output_dir / ("paper_table_%s.md" % mode)).write_text(table, encoding="utf-8")
        if mode == "scene_binary":
            (output_dir / "paper_table.md").write_text(table, encoding="utf-8")

    (output_dir / "threshold_sources.json").write_text(
        json.dumps(threshold_sources, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "run_config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("CALIBRATED_SCENE_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
