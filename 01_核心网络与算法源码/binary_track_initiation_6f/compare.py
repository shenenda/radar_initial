from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DATCN/TTGN metric comparison tables.")
    parser.add_argument("--outputs-root", default="binary_track_initiation_6f/outputs")
    parser.add_argument("--models", nargs="+", default=["DATCN", "TTGN"])
    parser.add_argument("--out", default="binary_track_initiation_6f/outputs/comparison.md")
    args = parser.parse_args()
    rows = []
    for model_name in args.models:
        metrics_path = Path(args.outputs_root) / model_name / "metrics_by_split.json"
        if not metrics_path.exists():
            continue
        metrics_by_split = json.loads(metrics_path.read_text(encoding="utf-8"))
        for split, metrics in metrics_by_split.items():
            rows.append(
                {
                    "model": model_name,
                    "split": split,
                    "Pt": float(metrics["Pt"]),
                    "Pf_paper": float(metrics["Pf_paper"]),
                    "Ta_sec": float(metrics.get("Ta_sec", 0.0)),
                    "FPR_candidate": float(metrics.get("FPR_candidate", 0.0)),
                    "FDR": float(metrics["FDR"]),
                    "precision": float(metrics["precision"]),
                    "F1": float(metrics["F1"]),
                    "runtime_ms_per_sample": float(metrics["runtime_ms_per_sample"]),
                }
            )
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown(rows), encoding="utf-8")


def render_markdown(rows: list[dict[str, float | str]]) -> str:
    header = "| model | split | Pt | Pf_paper | Ta (s) | FPR_candidate | FDR | precision | F1 | ms/sample |\n"
    divider = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    body = []
    for row in rows:
        body.append(
            "| {model} | {split} | {Pt:.4f} | {Pf_paper:.4f} | {Ta_sec:.4f} | {FPR_candidate:.4f} | {FDR:.4f} | {precision:.4f} | {F1:.4f} | {runtime_ms_per_sample:.4f} |".format(
                **row
            )
        )
    return "# Six-frame binary initiation comparison\n\n" + header + divider + "\n".join(body) + "\n"


if __name__ == "__main__":
    main()
