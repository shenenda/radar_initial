from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import re

LOCAL_HARD_PROTOCOLS = ("square_local_hard_v1", "square_local_hard_mu05_v1")


@dataclass(frozen=True)
class BinaryExperimentConfig:
    protocol_name: str = "scene_clutter_candidate_sampling"
    sequence_length: int = 6
    feature_dim: int = 11
    train_samples: int = 80000
    val_samples: int = 20000
    test_samples: int = 20000
    positive_train_samples: int = 40000
    negative_train_samples: int = 40000
    candidate_eval_positive_samples: int = 10000
    candidate_eval_negative_samples: int = 10000
    seed: int = 20260527
    dt: float = 1.0
    num_targets: int = 25
    scene_eval_targets: int = 25
    scene_monte_carlo_runs: int = 50
    ghost_tracks_per_target: int = 1
    clutter_lambdas: tuple[int, ...] = (50, 100, 150, 200, 250)
    eval_samples_per_lambda: int = 20000
    measurement_noise_std: float = 10.0
    region_size: float = 10000.0
    scene_geometry: str = "disk"             # disk (legacy) | square (0..region_size)
    radar_range_m: float = 100000.0
    range_noise_std: float = 20.0
    target_region_factor: float = 0.18
    target_region_bands: tuple[tuple[float, float], ...] | None = None
    clutter_region_radius_m: float | None = None
    angle_noise_std_deg: float = 0.1
    speed_bins: tuple[tuple[float, float], ...] = (
        (50.0, 250.0),
        (250.0, 450.0),
        (450.0, 650.0),
        (650.0, 850.0),
        (850.0, 1050.0),
    )
    positive_speed_min: float = 50.0
    positive_speed_max: float = 1050.0
    positive_acc_min: float = -0.5
    positive_acc_max: float = 4.5
    positive_yaw_min_deg: float = -2.0
    positive_yaw_max_deg: float = 2.0
    negative_acc_min: float = -5.0
    negative_acc_max: float = 45.0
    negative_yaw_min_deg: float = -20.0
    negative_yaw_max_deg: float = 20.0
    false_replacement_radius: float = 1800.0
    ghost_position_noise_std: float = 25.0
    candidate_max_speed: float = 1300.0
    candidate_max_acc: float = 500.0
    candidate_max_yaw_rate_deg: float = 120.0
    candidate_position_slack_m: float = 500.0
    gate_mode: str = "range_scaled"          # range_scaled | fixed
    gate_sigma_range_m: float = 20.0          # 量测噪声：测距标准差
    gate_sigma_angle_deg: float = 0.1         # 量测噪声：测角标准差
    gate_lateral_acc_cap: float = 70.0        # 侧向加速度上限 (m/s²)，约 7 g
    gate_speed_data_max: float = 1050.0       # 数据速度上限，用作 v_max 基线
    candidate_max_neighbors: int | None = None
    scene_candidate_limit: int | None = None
    scene_score_threshold: float = 0.5
    batch_size: int = 64
    epochs: int = 200
    early_stop_patience: int = 20
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    hidden_dim: int = 64
    dropout: float = 0.2
    local_clutter_protocol: str | None = None
    local_clutter_mu: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> BinaryExperimentConfig:
    if path is None:
        return BinaryExperimentConfig()
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    text = config_path.read_text(encoding="utf-8")
    values: dict[str, Any]
    if config_path.suffix.lower() in {".json", ".jsn"}:
        values = json.loads(text)
    else:
        try:
            import yaml

            values = yaml.safe_load(text) or {}
        except Exception:
            values = _parse_simple_yaml(text)
    allowed = set(BinaryExperimentConfig.__dataclass_fields__)
    filtered = {key: value for key, value in values.items() if key in allowed}
    return BinaryExperimentConfig(**_coerce_values(filtered))


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        value = raw_value.strip().strip("\"'")
        if value.lower() in {"true", "false"}:
            values[key.strip()] = value.lower() == "true"
            continue
        if value.lower() in {"none", "null", "~"}:
            values[key.strip()] = None
            continue
        try:
            values[key.strip()] = int(value)
            continue
        except ValueError:
            pass
        try:
            values[key.strip()] = float(value)
            continue
        except ValueError:
            pass
        values[key.strip()] = value
    return values


def _coerce_values(values: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(values)
    if "clutter_lambdas" in coerced:
        value = coerced["clutter_lambdas"]
        if isinstance(value, str):
            parts = [part for part in re.split(r"[\s,\[\]]+", value) if part]
            coerced["clutter_lambdas"] = tuple(int(float(part)) for part in parts)
        else:
            coerced["clutter_lambdas"] = tuple(int(item) for item in value)
    if "speed_bins" in coerced:
        value = coerced["speed_bins"]
        coerced["speed_bins"] = tuple((float(lo), float(hi)) for lo, hi in value)
    if "target_region_bands" in coerced:
        coerced["target_region_bands"] = parse_region_bands(coerced["target_region_bands"])
    return coerced


def parse_region_bands(value: Any) -> tuple[tuple[float, float], ...] | None:
    """Parse radial band definitions into ``((lo, hi), ...)`` fractions of the radar range.

    Accepts ``None``; a bare number list, which is read as ring *edges*
    (``"0,0.447,0.632,0.775,0.894,1"`` -> five consecutive rings); or an explicit
    pair form, detected by parentheses/brackets (``"(0,0.447),(0.447,0.632)"``) or a
    nested sequence. Bare ``lo,hi,lo,hi,...`` strings are ambiguous, so they are
    always treated as edges unless wrapped in parentheses/brackets.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "~"}:
            return None
        numbers = [float(part) for part in re.split(r"[\s,;()\[\]]+", text) if part]
        if any(character in text for character in "()[]"):
            if len(numbers) % 2:
                raise ValueError("target_region_bands pair form needs an even number of values")
            pairs = [(numbers[index], numbers[index + 1]) for index in range(0, len(numbers), 2)]
            return _normalize_bands(pairs)
        return _bands_from_edges(numbers)
    rows = list(value)
    if not rows:
        return None
    if all(isinstance(row, (list, tuple)) for row in rows):
        return _normalize_bands([(float(row[0]), float(row[1])) for row in rows])
    return _bands_from_edges([float(item) for item in rows])


def _bands_from_edges(edges: list[float]) -> tuple[tuple[float, float], ...]:
    unique = sorted({float(item) for item in edges})
    if len(unique) < 2:
        raise ValueError("target_region_bands needs at least two distinct edges")
    return tuple((unique[index], unique[index + 1]) for index in range(len(unique) - 1))


def _normalize_bands(pairs: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    bands = tuple((float(lo), float(hi)) for lo, hi in pairs if float(lo) < float(hi))
    if not bands:
        raise ValueError("target_region_bands contains no valid (lo, hi) pair")
    return bands
