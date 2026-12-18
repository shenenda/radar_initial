"""Paired development pilot: random geometry vs crossing and close formation, no clutter."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from generate import SIDE, SPEED_EDGES, TIME, relative_tracks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.scene_eval import (
    _score_candidates, generate_scene_candidates, greedy_select_scene_tracks,
)
from binary_track_initiation_6f.common.simulation import PaperScene
from binary_track_initiation_6f.graph_postprocess.pipeline import load_base_model_context

LAYOUTS = ('random', 'cross30', 'cross60', 'cross90', 'formation')
SOURCE = ROOT / 'binary_track_initiation_6f/outputs/ttgn_gatv2_square_table1_6x11_e120'
SEED = 20261123


def sample_pair(rng, speed, acc, yaw, kind):
    crossing = kind != 'formation'
    for tries in range(1, 201):
        f = int(rng.integers(2, 4))
        t = TIME[f]
        angle = np.deg2rad(float(kind.removeprefix('cross')) if crossing else rng.uniform(0, 5))
        h0 = rng.uniform(-np.pi, np.pi)
        headings_at_t = np.array([h0, h0 + rng.choice([-1, 1]) * angle])
        heading = headings_at_t - np.deg2rad(yaw) * t
        rel = relative_tracks(speed, acc, yaw, heading)
        center = rng.uniform(20_000, 80_000, 2)
        if crossing:
            directions = np.column_stack((np.cos(headings_at_t), np.sin(headings_at_t)))
            velocities = directions * (speed + acc * t)[:, None]
            dv = velocities[1] - velocities[0]
            lateral = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)
            offset = rng.choice([-1, 1]) * rng.uniform(300, 700) * lateral
        else:
            along = np.array([np.cos(h0), np.sin(h0)])
            lateral = np.array([-along[1], along[0]])
            offset = (rng.choice([-1, 1]) * rng.uniform(500, 1500) * lateral
                      + rng.uniform(-400, 400) * along)
        pair = rel - rel[:, f:f+1] + center + np.array([-offset / 2, offset / 2])[:, None, :]
        d = np.linalg.norm(pair[1] - pair[0], axis=1)
        if np.any((pair < 0) | (pair > SIDE)) or d.min() < 150:
            continue
        close = d <= 2000
        three_close = np.any(close[:-2] & close[1:-1] & close[2:])
        if (crossing and np.argmin(d) == f) or (not crossing and three_close):
            return pair, heading, dict(anchor_scan=int(f + 1), heading_difference_deg=float(np.rad2deg(angle)),
                                       distances_m=d.tolist(), geometry_draws=tries)
    raise RuntimeError(f'Could not sample {kind}; no scenario silently dropped')


def layout(rng, parent, pairs, kind):
    truth, speed, acc, yaw, heading = (parent[k].copy() for k in (
        'truth_xy_m', 'initial_speed_mps', 'acceleration_mps2', 'yaw_rate_degps', 'initial_heading_rad'))
    pair_notes = []
    if kind != 'random':
        for ids in pairs:
            if kind == 'formation':
                # Compress the pair's speed difference without changing either target's speed bin.
                s = speed[ids]
                gap = abs(s[1] - s[0])
                if gap > 35:
                    speed[ids] = s.mean() + (s - s.mean()) * (35 / gap)
            truth[ids], heading[ids], note = sample_pair(rng, speed[ids], acc[ids], yaw[ids], kind)
            pair_notes.append(note)
    r = np.linalg.norm(truth, axis=-1) + parent['range_noise_m']
    a = np.arctan2(truth[..., 1], truth[..., 0]) + np.deg2rad(parent['angle_noise_deg'])
    if not np.all(r > 0):
        raise ValueError('Nonpositive noisy range')
    measured = r[..., None] * np.stack((np.cos(a), np.sin(a)), axis=-1)
    return truth, measured, speed, heading, pair_notes


def candidate_metrics(candidates, pairs):
    true = [c for c in candidates if c.label]
    false = [c for c in candidates if not c.label]
    positive_keys = {key for c in true for key in c.point_keys}
    if len(true) != len({c.target_id for c in true}):
        raise AssertionError('A no-clutter target has more than one identical true candidate')
    pair_ids = [set(pair.tolist()) for pair in pairs]
    def uses_only_pair(c):
        return set(c.target_ids.tolist()) in pair_ids
    def shares(c):
        return not positive_keys.isdisjoint(c.point_keys)
    pair_false = [c for c in false if uses_only_pair(c)]
    shared = [c for c in pair_false if shares(c)]
    both_true_sharing = [c for c in shared if set(c.target_ids.tolist()).issubset({x.target_id for x in true})]
    return dict(true=len(true), false=len(false), false_shared=sum(shares(c) for c in false),
                pair_false=len(pair_false), pair_false_shared=len(shared),
                pair_false_sharing_both_true=len(both_true_sharing))


def summary(rows):
    stages = ('gate', 'ttgn')
    result = {'scenes': len(rows)}
    for stage in stages:
        keys = rows[0][stage]
        result[stage] = {key: sum(row[stage][key] for row in rows) for key in keys}
        result[stage]['scenes_with_pair_conflict'] = sum(row[stage]['pair_false_shared'] > 0 for row in rows)
        result[stage]['scenes_with_any_conflict'] = sum(row[stage]['false_shared'] > 0 for row in rows)
        result[stage]['true_recall'] = result[stage]['true'] / (25 * len(rows))
    result['greedy'] = {key: sum(row['greedy'][key] for row in rows) for key in rows[0]['greedy']}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--parents', type=int, default=60)
    parser.add_argument('--out', type=Path, default=ROOT / 'Temp/out/true_track_geometry_pilot_v1')
    args = parser.parse_args()
    if not 1 <= args.parents <= 2000:
        parser.error('--parents must be in [1, 2000]')
    if args.out.exists():
        parser.error('--out must not exist')
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    data_path = Path(__file__).resolve().parent / 'output/true_tracks.npz'
    context = load_base_model_context('TTGN', TTGN, SOURCE, SOURCE, 'cpu')
    cfg = replace(context.cfg, gate_speed_data_max=float(SPEED_EDGES[-1] + 4.5 * TIME[-1]))
    layout_rows = {name: [] for name in LAYOUTS}
    archive = {k: [] for k in ('parent_index', 'layout', 'pair_ids', 'truth_xy_m', 'measured_xy_m',
                              'initial_speed_mps', 'initial_heading_rad', 'acceleration_mps2', 'yaw_rate_degps')}
    examples = {}
    with np.load(data_path, allow_pickle=False) as f:
        fields = {k: f[k] for k in f.files if k != 'time_s'}
    parents = np.sort(rng.choice(len(fields['truth_xy_m']), size=args.parents, replace=False))
    for parent_index in parents:
        parent = {k: v[parent_index] for k, v in fields.items()}
        order = rng.choice(5, size=2, replace=False)
        pairs = np.array([rng.choice(np.flatnonzero(parent['speed_bin'] == b), size=2, replace=False) for b in order])
        for kind in LAYOUTS:
            truth, measured, speeds, headings, notes = layout(rng, parent, pairs, kind)
            untouched = np.setdiff1d(np.arange(25), pairs.ravel())
            np.testing.assert_array_equal(truth[untouched], parent['truth_xy_m'][untouched])
            np.testing.assert_allclose(measured[untouched], parent['measured_xy_m'][untouched], atol=1e-9, rtol=0)
            bins = parent['speed_bin']
            assert np.all((speeds >= SPEED_EDGES[bins]) & (speeds <= SPEED_EDGES[bins + 1]))
            target_ids = np.arange(25, dtype=np.int64)
            points = measured.astype(np.float32)
            scene = PaperScene(points, tuple(points[:, frame].copy() for frame in range(6)), (target_ids,) * 6)
            candidates = generate_scene_candidates(scene, cfg, watchdog_max_candidates=30000, watchdog_seconds=20)
            assert all(np.all(c.target_ids >= 0) for c in candidates)
            with torch.inference_mode():
                scored = _score_candidates(context.model, candidates, cfg, context.min_values, context.scale, context.device)
            kept = [c for c in scored if c.score >= context.threshold]
            metrics = candidate_metrics(kept, pairs)
            greedy = greedy_select_scene_tracks(scored, context.threshold)
            greedy_true = sum(c.label for c in greedy)
            row = dict(parent_index=int(parent_index), parent_scene_number=int(parent_index)+1,
                       pair_ids=pairs.tolist(), geometry=notes, gate=candidate_metrics(candidates, pairs),
                       ttgn=metrics, greedy=dict(true=greedy_true, false=len(greedy)-greedy_true,
                                                true_dropped_after_threshold=metrics['true']-greedy_true))
            layout_rows[kind].append(row)
            for key, val in zip(archive, (parent_index, kind, pairs, truth, measured, speeds, headings,
                                         parent['acceleration_mps2'], parent['yaw_rate_degps'])):
                archive[key].append(val)
            if kind not in examples and metrics['pair_false_sharing_both_true']:
                real = {c.target_id: c.score for c in kept if c.label}
                pair_sets = [set(p.tolist()) for p in pairs]
                false = next(c for c in kept if not c.label and set(c.target_ids.tolist()) in pair_sets
                             and set(c.target_ids.tolist()).issubset(real))
                examples[kind] = dict(parent_scene_number=row['parent_scene_number'],
                                      false_target_sequence=false.target_ids.tolist(),
                                      measurement_keys=[list(k) for k in false.point_keys], false_score=false.score,
                                      true_scores={int(k): v for k, v in real.items() if k in false.target_ids})
        if (len(layout_rows['random']) % 15 == 0):
            print(f"Completed {len(layout_rows['random'])}/{args.parents} paired parents", flush=True)
    report = dict(seed=SEED, clutter='none', paired_parents=args.parents, total_scenes=args.parents * len(LAYOUTS),
                  source_data_sha256=sha256(data_path.read_bytes()).hexdigest(),
                  frontend_checkpoint=str(context.checkpoint_path.relative_to(ROOT)),
                  frontend_checkpoint_sha256=sha256(context.checkpoint_path.read_bytes()).hexdigest(),
                  frontend_normalization_sha256=sha256(context.normalization_path.read_bytes()).hexdigest(),
                  frontend_threshold=context.threshold, frontend_training_speed_bounds_mps=[50, 1050],
                  gate=dict(mode=cfg.gate_mode, speed_data_max_mps=cfg.gate_speed_data_max,
                            yaw_base_degps=cfg.candidate_max_yaw_rate_deg, lateral_cap_mps2=cfg.gate_lateral_acc_cap),
                  summary={kind: summary(rows) for kind, rows in layout_rows.items()}, examples=examples, rows=layout_rows)
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / 'paired_scenes.npz', **{key: np.array(values) for key, values in archive.items()})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
