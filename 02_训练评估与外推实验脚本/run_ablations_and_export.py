"""Run m6_k0 ablations (TTGN-binary, w/o conflict loss, hard-edges-only, DATCN-GATv2)
and export the real lam=250 scene (scene_index=50049) for 4-panel plotting.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
import sys
import time
from time import perf_counter_ns

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as m6

ROOT = HERE.parent
DATA_DIR = HERE / "data" / "m6_k0"
RUN_DIR = HERE / "runs" / "m6_k0"
ABL_DIR = RUN_DIR / "ablations"
EXPORT_DIR = RUN_DIR / "scene_export_50049"


def load_frontends():
    stats = torch.load(DATA_DIR / "normalization.pt", map_location="cpu", weights_only=False)
    lo = stats["min"]
    scale = (stats["max"] - lo).clamp_min(1e-8)
    nets, th = {}, {}
    for name, cls in (("DLTS", m6.DLTS), ("DATCN", m6.DATCN), ("TTGN", m6.TTGN)):
        ck = torch.load(RUN_DIR / name / "best.pt", map_location="cpu", weights_only=False)
        net = cls(m6.CFG.feature_dim, m6.CFG.sequence_length, m6.CFG.hidden_dim, m6.CFG.dropout)
        net.load_state_dict(ck["model"])
        nets[name] = net.eval().requires_grad_(False)
        th[name] = float(m6.read_json(RUN_DIR / name / "threshold.json")["selected_threshold"])
    ck_g = torch.load(RUN_DIR / "GATv2" / "best.pt", map_location="cpu", weights_only=False)
    gat = m6.CandidateGATv2PostProcessor(
        ck_g["node_dim"], ck_g["edge_dim"], ck_g["hidden_dim"], ck_g["layers"], ck_g["dropout"]
    )
    gat.load_state_dict(ck_g["model"])
    nets["TTGN_GATv2"] = gat.eval().requires_grad_(False)
    th["GATv2"] = float(m6.read_json(RUN_DIR / "GATv2" / "threshold.json")["selected_threshold"])
    return stats, lo, scale, nets, th


def export_scene_50049(lo, scale, nets, th) -> None:
    """Export exact real scene_index=50049 at lam=250 in m6_k0 for 4-panel figure."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    scene_idx = 50049
    lam = 250
    base = m6.base_scene_m6("test", scene_idx)
    _, frames, ids = m6.replace_scene_m6("test", scene_idx, base, lam, 0)
    rows = m6.enumerate_indices(frames)
    cs = m6.as_candidates(frames, ids, rows)

    with torch.inference_mode():
        x = torch.from_numpy(np.stack([m6.track_features(c.points, m6.CFG.dt) for c in cs]))
        x = ((x - lo) / scale).clamp(0.0, 1.0)
        sel_map = {}
        sel_map["Logic"] = m6.logic_select_scene_tracks(cs, m6.CFG)
        for label, key in (("DATCN", "DATCN"), ("DLTS", "DLTS")):
            sc = torch.sigmoid(nets[key](x)).reshape(-1).tolist()
            keep = [c.with_score(z) for c, z in zip(cs, sc) if z >= th[key]]
            sel_map[label] = m6.greedy_select_scene_tracks(keep, 0.0)
        sc_t = torch.sigmoid(nets["TTGN"](x)).reshape(-1).tolist()
        keep_t = [c.with_score(z) for c, z in zip(cs, sc_t) if z >= th["TTGN"]]
        g = m6.build_candidate_graph(keep_t, m6.CFG.dt, max_soft_neighbors=6)
        logits = nets["TTGN_GATv2"](g.node_features, g.edge_index, g.edge_features)
        sel_map["STCGR"] = m6.select_gnn_scene_tracks(g.candidates, logits, th["GATv2"])

    # Verify exact TP/FP counts
    counts_check = {}
    for label, sel in sel_map.items():
        tp, fp, _, _ = m6.s.eval_scene_selection(sel, 25)
        counts_check[label] = {"tp": tp, "fp": fp}
    print("[export_scene_50049] verified counts:", counts_check, flush=True)

    # Write CSVs matching matlab_figures/plot_initiation_4panel.m schema
    with (EXPORT_DIR / "scene_meta.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for k, v in [
            ("condition", "m6_k0"),
            ("scene_index", scene_idx),
            ("scene_display_number", scene_idx - m6.TEST_FIRST_INDEX + 1),
            ("lambda", lam),
            ("frames", 6),
            ("dt_s", int(m6.CFG.dt)),
            ("square_side_km", int(m6.SIDE // 1000)),
            ("n_targets", 25),
            ("n_cross_pairs", int(base["n_cross"])),
            ("n_form_pairs", int(base["n_form"])),
            ("candidate_count", len(cs)),
        ]:
            w.writerow([k, v])

    with (EXPORT_DIR / "scene_points.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x_km", "y_km", "target_id"])
        for f_idx, (xy, tids) in enumerate(zip(frames, ids), start=1):
            for pt, tid in zip(xy, tids):
                w.writerow([f_idx, f"{float(pt[0])/1000.0:.6f}", f"{float(pt[1])/1000.0:.6f}", int(tid)])

    # Measured true tracks (for missed true tracks drawing, matching plot_initiation_4panel.m)
    obs = base["obs"]  # (25, 6, 2)
    with (EXPORT_DIR / "scene_truth_tracks.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target_id", "frame", "x_km", "y_km"])
        for tid in range(25):
            for f_idx in range(6):
                w.writerow([tid, f_idx + 1, f"{float(obs[tid, f_idx, 0])/1000.0:.6f}", f"{float(obs[tid, f_idx, 1])/1000.0:.6f}"])

    with (EXPORT_DIR / "scene_selected.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "track_uid", "is_true", "target_id", "frame", "x_km", "y_km"])
        uid = 0
        for label in ("Logic", "DATCN", "DLTS", "STCGR"):
            for cand in sel_map[label]:
                uid += 1
                is_true = int(cand.label)
                tid = int(cand.target_id) if is_true else -1
                for f_idx in range(6):
                    w.writerow([
                        label, uid, is_true, tid, f_idx + 1,
                        f"{float(cand.points[f_idx, 0])/1000.0:.6f}",
                        f"{float(cand.points[f_idx, 1])/1000.0:.6f}",
                    ])

    with (EXPORT_DIR / "scene_missed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "target_id", "frame", "x_km", "y_km"])
        for label in ("Logic", "DATCN", "DLTS", "STCGR"):
            found = {int(c.target_id) for c in sel_map[label] if int(c.label) == 1}
            for tid in range(25):
                if tid not in found:
                    for f_idx in range(6):
                        w.writerow([
                            label, tid, f_idx + 1,
                            f"{float(obs[tid, f_idx, 0])/1000.0:.6f}",
                            f"{float(obs[tid, f_idx, 1])/1000.0:.6f}",
                        ])

    m6.save_json(EXPORT_DIR / "counts.json", counts_check)


def build_graphs_for(front_net, front_th: float, stats: dict, max_soft_neighbors: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "graph_val.pt").exists():
        tr = torch.load(out_dir / "graph_train.pt", map_location="cpu", weights_only=False)["graphs"]
        va = torch.load(out_dir / "graph_val.pt", map_location="cpu", weights_only=False)["graphs"]
        return tr, va
    rows = [json.loads(x) for x in (DATA_DIR / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    pools = {}
    device = torch.device("cpu")
    for role in ("graph_train", "graph_val"):
        pool, pids = [], []
        for r in (x for x in rows if x["role"] == role):
            scored = m6.s.score_scene_candidates(front_net, stats, DATA_DIR / r["scene"], device)
            kept = [c for c in scored if c.score >= front_th]
            pool.append(m6.build_candidate_graph(kept, m6.CFG.dt, max_soft_neighbors=max_soft_neighbors))
            pids.append(r["parent_id"])
        info = m6._graph_dataset_stats(pool)
        m6._save_checkpoint(dict(graphs=pool, parent_ids=pids, threshold=front_th), out_dir / f"{role}.pt")
        print(f"[build_graphs {out_dir.name}] {role}: {info}", flush=True)
        pools[role] = pool
    return pools["graph_train"], pools["graph_val"]


def train_gat_variant(name: str, tr_g, va_g, conflict_weight: float, out_dir: Path) -> tuple[torch.nn.Module, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "training_summary.json").exists():
        print(f"[ablation] Training {name} (conflict_w={conflict_weight}) ...", flush=True)
        m6.set_seed(m6.CFG.seed + 4000001)
        m6.s.train_gatv2_scene_aware(
            tr_g, va_g, out_dir, torch.device("cpu"),
            epochs=120, patience=25, hidden_dim=64, layers=2, dropout=0.1,
            lr=1e-3, weight_decay=1e-4, conflict_loss_weight=conflict_weight, conflict_margin=0.5,
        )
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    net = m6.CandidateGATv2PostProcessor(ck["node_dim"], ck["edge_dim"], ck["hidden_dim"], ck["layers"], ck["dropout"])
    net.load_state_dict(ck["model"])
    th = float(m6.read_json(out_dir / "threshold.json")["selected_threshold"])
    return net.eval().requires_grad_(False), th


def eval_ablation_variant(mode: str, frames, ids, front_net, front_th, lo, scale, gat_net=None, gat_th=0.1, max_soft=6):
    start = perf_counter_ns()
    rows = m6.enumerate_indices(frames)
    cs = m6.as_candidates(frames, ids, rows)
    t1 = perf_counter_ns()
    feature = build = gat = 0
    if not cs:
        selected = []
    else:
        x = torch.from_numpy(np.stack([m6.track_features(c.points, m6.CFG.dt) for c in cs]))
        x = ((x - lo) / scale).clamp(0.0, 1.0)
        feature = perf_counter_ns() - t1
        scores = torch.sigmoid(front_net(x)).reshape(-1).tolist()
        keep = [c.with_score(z) for c, z in zip(cs, scores) if z >= front_th]
        if mode == "binary":
            selected = keep
        else:
            if keep:
                ts = perf_counter_ns()
                g = m6.build_candidate_graph(keep, m6.CFG.dt, max_soft_neighbors=max_soft)
                build = perf_counter_ns() - ts
                ts = perf_counter_ns()
                logits = gat_net(g.node_features, g.edge_index, g.edge_features)
                gat = perf_counter_ns() - ts
                selected = m6.select_gnn_scene_tracks(g.candidates, logits, gat_th)
            else:
                selected = []
    elapsed = perf_counter_ns() - start

    tp, fp, _, _ = m6.s.eval_scene_selection(selected, 25)
    false = [c for c in selected if not c.label]
    # Note: for binary mode, multiple true candidates cannot exist for same target (only 1 true candidate per target),
    # so tp == len(true candidates), fp == len(false).
    mixed = sum(bool((c.target_ids < 0).any() and (c.target_ids >= 0).any()) for c in false)
    switch = sum(bool((c.target_ids >= 0).all()) for c in false)
    return dict(
        tp=tp, fp=fp, mixed=mixed, switch=switch, clutter=fp - mixed - switch,
        candidates=len(cs), wall_ns=elapsed, candidate_ns=t1 - start,
        feature_ns=feature, build_graph_ns=build, gat_ns=gat,
    )


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    ABL_DIR.mkdir(parents=True, exist_ok=True)

    stats, lo, scale, nets, th = load_frontends()

    # 1. Export real scene 50049 at lam=250
    export_scene_50049(lo, scale, nets, th)

    # 2. Load existing TTGN graphs (max_soft=6) for w/o conflict loss ablation
    tr_ttgn_full = torch.load(RUN_DIR / "graphs" / "graph_train.pt", map_location="cpu", weights_only=False)["graphs"]
    va_ttgn_full = torch.load(RUN_DIR / "graphs" / "graph_val.pt", map_location="cpu", weights_only=False)["graphs"]

    # 3. Build hard-edges-only graphs for TTGN (max_soft=0) and full graphs for DATCN (max_soft=6)
    tr_ttgn_hard, va_ttgn_hard = build_graphs_for(nets["TTGN"], th["TTGN"], stats, 0, ABL_DIR / "graphs_ttgn_hard")
    tr_datcn_full, va_datcn_full = build_graphs_for(nets["DATCN"], th["DATCN"], stats, 6, ABL_DIR / "graphs_datcn_full")

    # 4. Train the 3 GATv2 ablations
    gat_noconf, th_noconf = train_gat_variant("TTGN_GATv2_no_conflict", tr_ttgn_full, va_ttgn_full, 0.0, ABL_DIR / "TTGN_GATv2_no_conflict")
    gat_hard, th_hard = train_gat_variant("TTGN_GATv2_hard_only", tr_ttgn_hard, va_ttgn_hard, 0.5, ABL_DIR / "TTGN_GATv2_hard_only")
    gat_datcn, th_datcn = train_gat_variant("DATCN_GATv2", tr_datcn_full, va_datcn_full, 0.5, ABL_DIR / "DATCN_GATv2")

    # 5. Evaluate all 4 new ablation variants on exact same 500 unseen m6_k0 test scenes with 2 CPU threads
    torch.set_num_threads(2)
    parents = [m6.TEST_FIRST_INDEX + i for i in range(m6.TEST_PARENTS)]
    base_cache = {idx: m6.base_scene_m6("test", idx) for idx in parents}
    items = [(idx, lam) for lam in m6.LAMBDAS for idx in parents]

    specs = [
        ("TTGN_binary",            "binary", nets["TTGN"],  th["TTGN"],  None,       0.0,       6),
        ("TTGN_GATv2_no_conflict", "gat",    nets["TTGN"],  th["TTGN"],  gat_noconf, th_noconf, 6),
        ("TTGN_GATv2_hard_only",   "gat",    nets["TTGN"],  th["TTGN"],  gat_hard,   th_hard,   0),
        ("DATCN_GATv2",            "gat",    nets["DATCN"], th["DATCN"], gat_datcn,  th_datcn,  6),
    ]
    by_name = {name: [] for name, *_ in specs}
    with torch.inference_mode():
        for idx, lam in items[:10]:
            _, frames, ids = m6.replace_scene_m6("test", idx, base_cache[idx], lam, 0)
            for name, mode, fnet, fth, gnet, gth, ms in specs:
                eval_ablation_variant(mode, frames, ids, fnet, fth, lo, scale, gnet, gth, ms)
        for j, (idx, lam) in enumerate(items):
            _, frames, ids = m6.replace_scene_m6("test", idx, base_cache[idx], lam, 0)
            for name, mode, fnet, fth, gnet, gth, ms in specs:
                r = eval_ablation_variant(mode, frames, ids, fnet, fth, lo, scale, gnet, gth, ms)
                by_name[name].append(dict(method=name, scene_index=idx, lam=int(lam), **r))
            if (j + 1) % 100 == 0:
                print(f"[ablation eval] {j + 1}/{len(items)} scenes", flush=True)

    # Combine with main m6_k0 results into one complete ablation summary
    main_sum = m6.read_json(RUN_DIR / "results" / "summary.json")
    out = {
        "condition": "m6_k0",
        "test_scenes": 500,
        "methods": {
            "DATCN_greedy": main_sum["methods"]["DATCN"],
            "TTGN_greedy": main_sum["methods"]["TTGN"],
            "TTGN_GATv2": main_sum["methods"]["TTGN_GATv2"],
        },
        "thresholds": {
            "TTGN": th["TTGN"],
            "DATCN": th["DATCN"],
            "TTGN_GATv2": th["GATv2"],
            "TTGN_GATv2_no_conflict": th_noconf,
            "TTGN_GATv2_hard_only": th_hard,
            "DATCN_GATv2": th_datcn,
        },
    }
    for name, rows in by_name.items():
        by_lam = {str(lam): m6.summarize_rows([x for x in rows if x["lam"] == lam]) for lam in m6.LAMBDAS}
        pooled = m6.summarize_rows(rows)
        eq = {key: mean(v[key] for v in by_lam.values()) for key in ("Pt", "Pf", "F1", "Ta_s")}
        out["methods"][name] = dict(by_lambda=by_lam, pooled=pooled, equal_lambda=eq)

    m6.save_json(ABL_DIR / "ablation_summary.json", out)
    print(f"[ablation] ALL DONE in {time.perf_counter() - t0:.1f}s", flush=True)
    for name in ("TTGN_binary", "TTGN_greedy", "TTGN_GATv2_no_conflict", "TTGN_GATv2_hard_only", "TTGN_GATv2", "DATCN_greedy", "DATCN_GATv2"):
        p = out["methods"][name]["pooled"]
        print(f"  {name:24s}: Pt={p['Pt']:6.2f}%  Pf={p['Pf']:5.2f}%  F1={p['F1']:6.2f}%  Ta={p['Ta_s']*1e3:6.2f}ms  (mixed={p['mixed']}, switch={p['switch']}, clutter={p['clutter']})", flush=True)


if __name__ == "__main__":
    main()
