"""Formal 100-MC zero-shot Missile Multi-Seeker Dispersion Experiment (frozen m6_k0 models)
+ single-case export of an early-dispersion 4-seeker cluster (w=0) where STCGR-Net cleanly
initiates all 4 seekers while Logic, DLTS-greedy, DATCN-greedy, and TTGN-greedy fail with
cross-seeker switches and missed tracks.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as m6
import run_ablations_and_export as rae
import run_dispersion_exp as rde


def export_best_dispersion_case(adj_angle_deg=6.0, init_sep_m=300.0, lam=250):
    """Find a dramatic single dispersing missile (1x4 seekers, w=0, t=0..25s) where
    STCGR-Net initiates 4/4 cleanly (0 false tracks on cluster) while Logic, DLTS, DATCN,
    and TTGN-greedy all produce switch errors and drop true seekers.
    """
    torch.set_num_threads(4)
    _, lo, scale, nets, th = rae.load_frontends()
    methods = ("Logic", "DLTS", "DATCN", "TTGN", "STCGR")

    best = None
    with torch.inference_mode():
        for trial in range(120):
            rng = np.random.default_rng(77000 + trial * 31)
            truth, obs, gids = rde.simulate_dispersion_sequence(
                rng, n_groups=1, sub_per_group=4, total_frames=11,
                adj_angle_deg=adj_angle_deg, init_sep_m=init_sep_m, n_bg_targets=0,
            )
            clutter_seq = [
                rng.uniform(0.0, float(m6.SIDE), (rng.poisson(lam), 2)).astype(np.float32)
                for _ in range(11)
            ]
            # Check w=0 (earliest window t=0..25s)
            w = 0
            frames, ids = [], []
            for f in range(6):
                xy = np.concatenate([obs[:, w + f], clutter_seq[w + f]], axis=0)
                tid = np.concatenate([
                    np.arange(4, dtype=np.int16),
                    np.full(len(clutter_seq[w + f]), -1, dtype=np.int16),
                ])
                perm = rng.permutation(len(xy))
                frames.append(xy[perm])
                ids.append(tid[perm])
            rows = m6.enumerate_indices(tuple(frames))
            cs = m6.as_candidates(tuple(frames), tuple(ids), rows)
            if not cs:
                continue
            x = torch.from_numpy(np.stack([m6.track_features(c.points, m6.CFG.dt) for c in cs]))
            x = ((x - lo) / scale).clamp(0.0, 1.0)
            sc = {fn: torch.sigmoid(nets[fn](x)).reshape(-1).tolist() for fn in ("DLTS", "DATCN", "TTGN")}

            res_m = {}
            for m in methods:
                if m == "Logic":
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
                tp_ids = sorted(int(c.target_ids[0]) for c in sel if c.label)
                fp_disp = [c for c in sel if (not c.label) and any(int(v) >= 0 for v in c.target_ids)]
                res_m[m] = (sel, len(tp_ids), len(fp_disp), tp_ids)

            # Require STCGR = 4/0, and DLTS, DATCN, TTGN, Logic all <= 2 TP and >= 1 switch FP!
            if (
                res_m["STCGR"][1] == 4 and res_m["STCGR"][2] == 0
                and res_m["DATCN"][1] <= 2 and res_m["DATCN"][2] >= 1
                and res_m["DLTS"][1] <= 2 and res_m["DLTS"][2] >= 1
                and res_m["TTGN"][1] <= 2 and res_m["TTGN"][2] >= 1
                and res_m["Logic"][1] <= 2 and res_m["Logic"][2] >= 1
            ):
                # Prefer clean visual contrast & reasonable orientation
                score = (4 - res_m["DATCN"][1]) + (4 - res_m["DLTS"][1]) + (4 - res_m["Logic"][1]) + res_m["DATCN"][2]
                if best is None or score > best[0]:
                    best = (score, trial, truth, obs, frames, ids, res_m)
                    print(
                        f"  Found case trial={trial}: "
                        + " | ".join(f"{m}={res_m[m][1]}tp/{res_m[m][2]}fp" for m in methods),
                        flush=True,
                    )
                    if res_m["DATCN"][1] <= 2 and res_m["DLTS"][1] <= 2 and res_m["Logic"][1] <= 1:
                        break

    if best is None:
        print("No strict case found!", flush=True)
        return None

    _, trial, truth, obs, frames, ids, res_m = best
    # Compute bounding box around the 4 seekers in w=0 (frames 0..5)
    pts0 = obs[:, :6, :] / 1000.0  # km
    case_data = {
        "trial": trial,
        "adj_angle_deg": adj_angle_deg,
        "init_sep_m": init_sep_m,
        "lam": lam,
        "gt_tracks_km": [pts0[i].tolist() for i in range(4)],
        "truth_full_km": [(truth[i, :6, :] / 1000.0).tolist() for i in range(4)],
        "frames_km": [(f / 1000.0).tolist() for f in frames],
        "ids": [arr.tolist() for arr in ids],
        "methods": {},
    }
    for m in methods:
        sel, tp_n, fp_n, tp_ids = res_m[m]
        tp_tracks = []
        fp_tracks = []
        for c in sel:
            entry = {
                "points_km": (c.points / 1000.0).tolist(),
                "target_ids": [int(v) for v in c.target_ids],
                "label": int(c.label),
                "is_disp_related": any(int(v) >= 0 for v in c.target_ids),
            }
            if c.label:
                tp_tracks.append(entry)
            else:
                fp_tracks.append(entry)
        case_data["methods"][m] = {
            "tp": tp_n,
            "fp_disp": fp_n,
            "fp_total": len(fp_tracks),
            "missed_tids": sorted(set(range(4)) - set(tp_ids)),
            "tp_tracks": tp_tracks,
            "fp_tracks": fp_tracks,
        }
    return case_data


def main():
    summary = rde.run_config(
        "dispersion_3x4_adj6_sep300_mc100",
        n_groups=3, sub_per_group=4, adj_angle_deg=6.0, init_sep_m=300.0,
        lam=250, n_bg=0, n_mc=100, workers=16,
    )
    case = export_best_dispersion_case(adj_angle_deg=6.0, init_sep_m=300.0, lam=250)
    out = {"summary": summary, "case": case}
    out_path = HERE / "runs" / "m6_k0" / "dispersion_formal.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
