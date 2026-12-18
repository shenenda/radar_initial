from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


DEFAULT_LAMBDAS = (50, 100, 150, 200, 250)
DEFAULT_MODELS = ("DATCN", "TTGN")
DEFAULT_EVAL_MODES_BY_MODEL = {
    "DATCN": ("scene_binary", "scene_greedy"),
    "TTGN": ("scene_binary", "scene_greedy"),
}
METRICS_FILE_BY_MODE = {
    "candidate": "metrics_test.json",
    "scene_binary": "metrics_scene_binary.json",
    "scene_greedy": "metrics_scene_greedy.json",
}


def lambda_tag(lambda_value: int | float) -> str:
    return f"lambda_{int(lambda_value):03d}"


def lambda_data_dir(root: str | Path, lambda_value: int | float, protocol: str | None = None) -> Path:
    base = Path(root)
    if protocol:
        base = base / str(protocol)
    return base / lambda_tag(lambda_value)


def lambda_output_dir(root: str | Path, model_name: str, lambda_value: int | float, protocol: str | None = None) -> Path:
    model_dir = f"{model_name}_{protocol}" if protocol else model_name
    return Path(root) / model_dir / lambda_tag(lambda_value)


def resolve_eval_modes(model_name: str, eval_mode: str) -> tuple[str, ...]:
    if str(eval_mode) == "auto":
        return tuple(DEFAULT_EVAL_MODES_BY_MODEL.get(str(model_name), ("candidate",)))
    return (str(eval_mode),)


def render_paper_table_rows(metrics_by_model_lambda: dict[str, dict[int, dict[str, float]]]) -> str:
    lines = [
        "| model | lambda | Pt (%) | Pf_paper (%) | Ta (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name in sorted(metrics_by_model_lambda):
        for lambda_value in sorted(metrics_by_model_lambda[model_name]):
            row = metrics_by_model_lambda[model_name][lambda_value]
            lines.append(
                f"| {model_name} | {int(lambda_value)} | "
                f"{100.0 * float(row['Pt']):.4f} | "
                f"{100.0 * float(row['Pf_paper']):.4f} | "
                f"{float(row['Ta_sec']):.4f} |"
            )
    return "\n".join(lines) + "\n"


def collect_metrics(outputs_root: str | Path, models: tuple[str, ...], lambdas: tuple[int, ...]) -> dict[str, dict[int, dict[str, float]]]:
    collected: dict[str, dict[int, dict[str, float]]] = {}
    for model_name in models:
        per_lambda: dict[int, dict[str, float]] = {}
        for lambda_value in lambdas:
            metrics_path = lambda_output_dir(outputs_root, model_name, lambda_value) / "metrics_scene_binary.json"
            if not metrics_path.exists():
                metrics_path = lambda_output_dir(outputs_root, model_name, lambda_value) / "metrics_scene.json"
            if not metrics_path.exists():
                metrics_path = lambda_output_dir(outputs_root, model_name, lambda_value) / "metrics_test.json"
            if metrics_path.exists():
                per_lambda[int(lambda_value)] = json.loads(metrics_path.read_text(encoding="utf-8"))
        if per_lambda:
            collected[model_name] = per_lambda
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-lambda DATCN/TTGN training and evaluation.")
    parser.add_argument("--python-exe", default=r"D:\Anaconda\envs\sleep33\python.exe")
    parser.add_argument("--data-root", default="binary_track_initiation_6f/data")
    parser.add_argument("--outputs-root", default="binary_track_initiation_6f/outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lambdas", nargs="+", type=int, default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--protocol", default="paper6f_v2")
    parser.add_argument("--eval-mode", choices=("auto", "candidate", "scene_binary", "scene_greedy"), default="auto")
    parser.add_argument("--positive-train-samples", type=int, default=None)
    parser.add_argument("--negative-train-samples", type=int, default=None)
    parser.add_argument("--candidate-eval-positive-samples", type=int, default=None)
    parser.add_argument("--candidate-eval-negative-samples", type=int, default=None)
    parser.add_argument("--scene-runs", type=int, default=None)
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()

    lambdas = tuple(int(value) for value in args.lambdas)
    models = tuple(str(value) for value in args.models)
    for lambda_value in lambdas:
        data_dir = lambda_data_dir(args.data_root, lambda_value, protocol=args.protocol)
        for model_index, model_name in enumerate(models):
            output_dir = lambda_output_dir(args.outputs_root, model_name, lambda_value, protocol=args.protocol)
            config = Path("binary_track_initiation_6f") / model_name / "config.yaml"
            train_args = [
                args.python_exe,
                "-X",
                "utf8",
                str(Path("binary_track_initiation_6f") / model_name / "train.py"),
                "--config",
                str(config),
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(output_dir),
                "--device",
                args.device,
                "--lambda-clutter",
                str(lambda_value),
                "--protocol",
                str(args.protocol),
            ]
            if args.epochs is not None:
                train_args.extend(["--epochs", str(args.epochs)])
            if args.positive_train_samples is not None:
                train_args.extend(["--positive-train-samples", str(args.positive_train_samples)])
            if args.negative_train_samples is not None:
                train_args.extend(["--negative-train-samples", str(args.negative_train_samples)])
            if args.candidate_eval_positive_samples is not None:
                train_args.extend(["--candidate-eval-positive-samples", str(args.candidate_eval_positive_samples)])
            if args.candidate_eval_negative_samples is not None:
                train_args.extend(["--candidate-eval-negative-samples", str(args.candidate_eval_negative_samples)])
            if args.scene_runs is not None:
                train_args.extend(["--scene-runs", str(args.scene_runs)])
            if model_index == 0 and args.rebuild_data:
                train_args.append("--rebuild-data")
            subprocess.run(train_args, check=True)
            for eval_mode in resolve_eval_modes(model_name, str(args.eval_mode)):
                eval_args = [
                    args.python_exe,
                    "-X",
                    "utf8",
                    str(Path("binary_track_initiation_6f") / model_name / "eval.py"),
                    "--config",
                    str(config),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(output_dir),
                    "--device",
                    args.device,
                    "--lambda-clutter",
                    str(lambda_value),
                    "--protocol",
                    str(args.protocol),
                    "--eval-mode",
                    str(eval_mode),
                ]
                if args.scene_runs is not None:
                    eval_args.extend(["--scene-runs", str(args.scene_runs)])
                subprocess.run(eval_args, check=True)

    output_root = Path(args.outputs_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for table_mode, filename in (
        ("scene_binary", f"paper_table_scene_binary_{args.protocol}.md"),
        ("scene_greedy", f"paper_table_scene_greedy_{args.protocol}.md"),
        ("candidate", f"paper_table_candidate_diagnostic_{args.protocol}.md"),
    ):
        metrics: dict[str, dict[int, dict[str, float]]] = {}
        for model_name in models:
            if table_mode not in resolve_eval_modes(model_name, str(args.eval_mode)):
                continue
            per_lambda = {}
            for lambda_value in lambdas:
                metrics_name = METRICS_FILE_BY_MODE[table_mode]
                metrics_path = lambda_output_dir(args.outputs_root, model_name, lambda_value, protocol=args.protocol) / metrics_name
                if table_mode == "scene_greedy" and not metrics_path.exists():
                    metrics_path = (
                        lambda_output_dir(args.outputs_root, model_name, lambda_value, protocol=args.protocol)
                        / "metrics_scene.json"
                    )
                if metrics_path.exists():
                    per_lambda[int(lambda_value)] = json.loads(metrics_path.read_text(encoding="utf-8"))
            if per_lambda:
                metrics[model_name] = per_lambda
        if metrics:
            (output_root / filename).write_text(render_paper_table_rows(metrics), encoding="utf-8")
    scene_binary_table = output_root / f"paper_table_scene_binary_{args.protocol}.md"
    if scene_binary_table.exists():
        (output_root / f"paper_table_{args.protocol}.md").write_text(
            scene_binary_table.read_text(encoding="utf-8"),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
