"""Zero-shot evaluation of frozen m6_k0 models on a Missile Multi-Seeker Dispersion Scenario.

Scenario:
  A mother missile disperses into M sub-seekers fanning out from a common release zone
  under heavy uniform Poisson clutter (lambda=250), locked polar noise (20 m, 0.1 deg),
  and 5 s radar scan interval. We slide a 6-frame initiation window starting at
  w = 0, 1, 2, 3, 4, 5 (t_start = 0, 5, 10, 15, 20, 25 s after dispersion) and measure:
    - Per-window Pt (%), Pf (%), switch FP count, full-cluster clean initiation rate (%)
    - Earliest clean initiation window / time for each cluster (how many seconds earlier
      STCGR-Net initiates cleanly compared to Logic, DLTS-greedy, DATCN-greedy, TTGN-greedy).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as m6
import run_ablations_and_export as rae

_WORKER_STATE = {}


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _, lo, scale, nets, th = rae.load_frontends()
    _WORKER_STATE["lo"] = lo
    _WORKER_STATE["scale"] = scale
    _WORKER_STATE["nets"] = nets
    _WORKER_STATE["th"] = th


def simulate_dispersion_sequence(
    rng: np.random.Generator,
    n_groups: int,
    sub_per_group: int,
    total_frames: int,
    adj_angle_deg: float,
    init_sep_m: float,
    v_range: Tuple[float, float] = (500.0, 750.0),
    n_bg_targets: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    dt = float(m6.CFG.dt)
    SIDE = float(m6.SIDE)
    t_max = (total_frames - 1) * dt
    tracks = []
    group_ids = []

    centers = []
    for gi in range(n_groups):
        for _ in range(200):
            base_heading = float(rng.uniform(-np.pi, np.pi))
            base_speed = float(rng.uniform(*v_range))
            travel = base_speed * t_max + 6000.0
            cx = float(rng.uniform(12000.0, SIDE - 12000.0))
            cy = float(rng.uniform(12000.0, SIDE - 12000.0))
            ex = cx + travel * np.cos(base_heading)
            ey = cy + travel * np.sin(base_heading)
            if not (8000.0 <= ex <= SIDE - 8000.0 and 8000.0 <= ey <= SIDE - 8000.0):
                continue
            if any(np.hypot(cx - ox, cy - oy) < 22000.0 for ox, oy in centers):
                continue
            centers.append((cx, cy))
            break

        along = np.array([np.cos(base_heading), np.sin(base_heading)])
        lat = np.array([-along[1], along[0]])
        rel_idx = np.arange(sub_per_group, dtype=np.float64) - (sub_per_group - 1) / 2.0
        rel_angles_deg = rel_idx * adj_angle_deg + rng.uniform(-0.8, 0.8, sub_per_group)
        offsets_lat = rel_idx * init_sep_m

        for si in range(sub_per_group):
            v0 = base_speed + float(rng.uniform(-25.0, 25.0))
            acc = float(rng.uniform(-0.4, 2.0))
            yaw_deg = float(rng.uniform(-0.8, 0.8))
            hdg0 = base_heading + np.deg2rad(rel_angles_deg[si])
            pts = np.zeros((total_frames, 2), dtype=np.float64)
            p0 = np.array([cx, cy]) + offsets_lat[si] * lat + float(rng.uniform(-60.0, 60.0)) * along
            pts[0] = p0
            sub_n = 10
            h_dt = dt / sub_n
            cur_p = p0.copy()
            cur_v = v0
            cur_h = hdg0
            w = np.deg2rad(yaw_deg)
            for fi in range(1, total_frames):
                for _ in range(sub_n):
                    cur_p = cur_p + np.array([np.cos(cur_h), np.sin(cur_h)]) * cur_v * h_dt
                    cur_v = cur_v + acc * h_dt
                    cur_h = cur_h + w * h_dt
                pts[fi] = cur_p
            tracks.append(pts)
            group_ids.append(gi)

    # Optional independent cruising background targets
    for _ in range(n_bg_targets):
        for _ in range(100):
            hdg0 = float(rng.uniform(-np.pi, np.pi))
            v0 = float(rng.uniform(250.0, 750.0))
            cx = float(rng.uniform(10000.0, SIDE - 10000.0))
            cy = float(rng.uniform(10000.0, SIDE - 10000.0))
            ex = cx + v0 * t_max * np.cos(hdg0)
            ey = cy + v0 * t_max * np.sin(hdg0)
            if 6000.0 <= ex <= SIDE - 6000.0 and 6000.0 <= ey <= SIDE - 6000.0:
                break
        acc = float(rng.uniform(-1.0, 2.5))
        w = np.deg2rad(float(rng.uniform(-1.5, 1.5)))
        pts = np.zeros((total_frames, 2), dtype=np.float64)
        cur_p = np.array([cx, cy])
        cur_v, cur_h = v0, hdg0
        pts[0] = cur_p
        sub_n = 10
        h_dt = dt / sub_n
        for fi in range(1, total_frames):
            for _ in range(sub_n):
                cur_p = cur_p + np.array([np.cos(cur_h), np.sin(cur_h)]) * cur_v * h_dt
                cur_v = cur_v + acc * h_dt
                cur_h = cur_h + w * h_dt
            pts[fi] = cur_p
        tracks.append(pts)
        group_ids.append(-1)

    truth = np.stack(tracks, axis=0)
    rr = np.linalg.norm(truth, axis=-1) + rng.normal(0.0, 20.0, truth.shape[:2])
    th_p = np.arctan2(truth[..., 1], truth[..., 0]) + np.deg2rad(rng.normal(0.0, 0.1, truth.shape[:2]))
    obs = (rr[..., None] * np.stack((np.cos(th_p), np.sin(th_p)), axis=-1)).astype(np.float32)
    return truth, obs, group_ids


def _eval_one_mc(args):
    mc, seed, n_groups, sub_per_group, adj_angle_deg, init_sep_m, lam, n_bg = args
    lo = _WORKER_STATE["lo"]
    scale = _WORKER_STATE["scale"]
    nets = _WORKER_STATE["nets"]
    th = _WORKER_STATE["th"]

    rng = np.random.default_rng(seed)
    n_disp = n_groups * sub_per_group
    n_tgt = n_disp + n_bg
    window_starts = [0, 1, 2, 3, 4, 5]
    methods = ("Logic", "DLTS", "DATCN", "TTGN", "STCGR")
    total_frames = window_starts[-1] + 6

    truth, obs, gids = simulate_dispersion_sequence(
        rng,
        n_groups=n_groups,
        sub_per_group=sub_per_group,
        total_frames=total_frames,
        adj_angle_deg=adj_angle_deg,
        init_sep_m=init_sep_m,
        n_bg_targets=n_bg,
    )
    clutter_seq = [
        rng.uniform(0.0, float(m6.SIDE), (rng.poisson(lam), 2)).astype(np.float32)
        for _ in range(total_frames)
    ]

    out = {"mc": mc, "windows": {}, "earliest_clean": {m: [] for m in methods}}
    # Track per-group earliest clean window
    group_clean_w = {(m, gi): None for m in methods for gi in range(n_groups)}

    with torch.inference_mode():
        for w in window_starts:
            d_start = float(
                np.mean([
                    np.linalg.norm(truth[g * sub_per_group + s + 1, w] - truth[g * sub_per_group + s, w])
                    for g in range(n_groups)
                    for s in range(sub_per_group - 1)
                ])
            )
            d_end = float(
                np.mean([
                    np.linalg.norm(truth[g * sub_per_group + s + 1, w + 5] - truth[g * sub_per_group + s, w + 5])
                    for g in range(n_groups)
                    for s in range(sub_per_group - 1)
                ])
            )

            frames, ids = [], []
            for f in range(6):
                xy = np.concatenate([obs[:, w + f], clutter_seq[w + f]], axis=0)
                tid = np.concatenate([
                    np.arange(n_tgt, dtype=np.int16),
                    np.full(len(clutter_seq[w + f]), -1, dtype=np.int16),
                ])
                perm = rng.permutation(len(xy))
                frames.append(xy[perm])
                ids.append(tid[perm])

            rows = m6.enumerate_indices(tuple(frames))
            cs = m6.as_candidates(tuple(frames), tuple(ids), rows)
            n_cand = len(cs)
            w_res = {"d_start": d_start, "d_end": d_end, "n_cand": n_cand, "methods": {}}

            if cs:
                x = torch.from_numpy(np.stack([m6.track_features(c.points, m6.CFG.dt) for c in cs]))
                x = ((x - lo) / scale).clamp(0.0, 1.0)
                sc = {fn: torch.sigmoid(nets[fn](x)).reshape(-1).tolist() for fn in ("DLTS", "DATCN", "TTGN")}
            else:
                sc = {fn: [] for fn in ("DLTS", "DATCN", "TTGN")}

            for m in methods:
                if not cs:
                    sel = []
                elif m == "Logic":
                    sel = m6.logic_select_scene_tracks(cs, m6.CFG)
                elif m == "STCGR":
                    keep = [c.with_score(z) for c, z in zip(cs, sc["TTGN"]) if z >= th["TTGN"]]
                    if keep:
                        g = m6.build_candidate_graph(keep, m6.CFG.dt, max_soft_neighbors=6)
                        logits = nets["TTGN_GATv2"](g.node_features, g.edge_index, g.edge_features)
                        sel = m6.select_gnn_scene_tracks(g.candidates, logits, th["GATv2"])
                    else:
                        sel = []
                else:
                    keep = [c.with_score(z) for c, z in zip(cs, sc[m]) if z >= th[m]]
                    sel = m6.greedy_select_scene_tracks(keep, 0.0)

                # Evaluate overall AND specifically on dispersing seekers (target_ids in 0..n_disp-1)
                tp_all, fp_all, _, _ = m6.s.eval_scene_selection(sel, n_tgt)
                disp_tp_ids = {int(c.target_ids[0]) for c in sel if c.label and int(c.target_ids[0]) < n_disp}
                disp_fp = 0
                disp_sw = 0
                for c in sel:
                    if not c.label:
                        if any(0 <= int(v) < n_disp for v in c.target_ids):
                            disp_fp += 1
                            if all(0 <= int(v) < n_disp for v in c.target_ids):
                                disp_sw += 1

                # Per-group clean check: all sub_per_group targets initiated AND zero false tracks involving that group
                clean_groups = 0
                for gi in range(n_groups):
                    g_tids = set(range(gi * sub_per_group, (gi + 1) * sub_per_group))
                    g_ok_tp = g_tids.issubset(disp_tp_ids)
                    g_has_fp = any(
                        (not c.label) and any(int(v) in g_tids for v in c.target_ids)
                        for c in sel
                    )
                    if g_ok_tp and not g_has_fp:
                        clean_groups += 1
                        if group_clean_w[(m, gi)] is None:
                            group_clean_w[(m, gi)] = w

                w_res["methods"][m] = {
                    "tp_all": tp_all,
                    "fp_all": fp_all,
                    "disp_tp": len(disp_tp_ids),
                    "disp_fp": disp_fp,
                    "disp_sw": disp_sw,
                    "clean_groups": clean_groups,
                }
            out["windows"][w] = w_res

    for m in methods:
        out["earliest_clean"][m] = [group_clean_w[(m, gi)] for gi in range(n_groups)]
    return out


def run_config(name, n_groups, sub_per_group, adj_angle_deg, init_sep_m, lam=250, n_bg=0, n_mc=50, workers=16):
    t0 = time.time()
    tasks = [
        (mc, 20261123 + abs(hash(name)) % 100000 + mc * 97, n_groups, sub_per_group, adj_angle_deg, init_sep_m, lam, n_bg)
        for mc in range(n_mc)
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        results = list(ex.map(_eval_one_mc, tasks))

    n_disp = n_groups * sub_per_group
    n_tgt = n_disp + n_bg
    methods = ("Logic", "DLTS", "DATCN", "TTGN", "STCGR")
    window_starts = [0, 1, 2, 3, 4, 5]

    print(f"\n=== [{name}] {n_groups}x{sub_per_group}={n_disp} seekers (+{n_bg} bg), adj={adj_angle_deg}deg, sep0={init_sep_m}m, lam={lam}, MC={n_mc} ({time.time()-t0:.1f}s) ===", flush=True)
    summary = {"config": name, "n_groups": n_groups, "sub_per_group": sub_per_group, "adj_angle_deg": adj_angle_deg, "init_sep_m": init_sep_m, "lam": lam, "n_bg": n_bg, "n_mc": n_mc, "windows": {}, "earliest_clean": {}}

    for w in window_starts:
        d0 = float(np.mean([r["windows"][w]["d_start"] for r in results]))
        d1 = float(np.mean([r["windows"][w]["d_end"] for r in results]))
        nc = float(np.mean([r["windows"][w]["n_cand"] for r in results]))
        parts = [f"w={w} (t={w*5:2d}..{(w+5)*5:2d}s, gap {d0:4.0f}->{d1:4.0f}m, cands={nc:5.0f})"]
        w_sum = {"t_start_s": w * 5, "t_end_s": (w + 5) * 5, "gap_start_m": d0, "gap_end_m": d1, "mean_cands": nc, "methods": {}}
        for m in methods:
            dtp = sum(r["windows"][w]["methods"][m]["disp_tp"] for r in results)
            dfp = sum(r["windows"][w]["methods"][m]["disp_fp"] for r in results)
            dsw = sum(r["windows"][w]["methods"][m]["disp_sw"] for r in results)
            cg = sum(r["windows"][w]["methods"][m]["clean_groups"] for r in results)
            tp_all = sum(r["windows"][w]["methods"][m]["tp_all"] for r in results)
            fp_all = sum(r["windows"][w]["methods"][m]["fp_all"] for r in results)
            pt_d = 100.0 * dtp / (n_mc * n_disp)
            pf_d = 100.0 * dfp / max(dtp + dfp, 1)
            cg_r = 100.0 * cg / (n_mc * n_groups)
            pt_all = 100.0 * tp_all / (n_mc * n_tgt)
            pf_all = 100.0 * fp_all / max(tp_all + fp_all, 1)
            w_sum["methods"][m] = {
                "disp_Pt": pt_d, "disp_Pf": pf_d, "disp_switch": dsw, "clean_group_rate": cg_r,
                "all_Pt": pt_all, "all_Pf": pf_all,
            }
            parts.append(f"{m}:{pt_d:5.1f}/{pf_d:4.1f}(cg={cg_r:4.1f}%,sw={dsw:3d})")
        summary["windows"][str(w)] = w_sum
        print(" | ".join(parts), flush=True)

    # Earliest clean initiation stats
    ec_parts = ["Earliest clean window:"]
    for m in methods:
        vals = [v for r in results for v in r["earliest_clean"][m]]
        ever = [v for v in vals if v is not None]
        # Treat never-clean as window 6 (30s) for conservative mean comparison, and also report ever-clean rate
        mean_w_ever = float(np.mean(ever)) if ever else 6.0
        mean_t_cens = float(np.mean([v * 5.0 if v is not None else 30.0 for v in vals]))
        summary["earliest_clean"][m] = {
            "ever_clean_pct": 100.0 * len(ever) / len(vals),
            "mean_t_start_ever_s": mean_w_ever * 5.0,
            "mean_t_start_censored_s": mean_t_cens,
        }
        ec_parts.append(f"{m}:ever={100*len(ever)/len(vals):4.1f}%,t0_cens={mean_t_cens:4.1f}s")
    print(" | ".join(ec_parts), flush=True)
    return summary


def main():
    out = {}
    # Test 3 realistic dispersion settings (zero-shot with frozen m6_k0 models!)
    configs = [
        ("3x4_adj6_sep300", 3, 4, 6.0, 300.0, 250, 0, 50),
        ("3x4_adj8_sep300", 3, 4, 8.0, 300.0, 250, 0, 50),
        ("2x4_adj7_sep300_bg12", 2, 4, 7.0, 300.0, 250, 12, 50),
    ]
    for cfg in configs:
        out[cfg[0]] = run_config(*cfg, workers=16)
    out_path = HERE / "runs" / "m6_k0" / "dispersion_pilot.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
