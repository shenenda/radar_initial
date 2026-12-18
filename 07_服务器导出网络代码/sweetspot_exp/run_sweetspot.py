"""End-to-end sweetspot experiment: build -> DATCN -> TTGN -> graph_cache -> GATv2 -> unseen 500-scene test."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from binary_track_initiation_6f.DATCN.model import DATCN
from binary_track_initiation_6f.TTGN.model import TTGN
from binary_track_initiation_6f.common.features import minmax_normalize_splits, track_features
from binary_track_initiation_6f.common.metrics import binary_initiation_metrics
from binary_track_initiation_6f.common.scene_eval import greedy_select_scene_tracks
from binary_track_initiation_6f.common.training import _save_checkpoint, set_seed, train_model
from binary_track_initiation_6f.graph_postprocess.graph_builder import (
    EDGE_FEATURE_DIM, NODE_FEATURE_DIM, build_candidate_graph,
)
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor
from binary_track_initiation_6f.graph_postprocess.pipeline import (
    _conflict_ranking_loss, _graph_dataset_stats, _pos_weight,
)
from binary_track_initiation_6f.graph_postprocess.selection import select_gnn_scene_tracks
from dataset_scene_competition_v2.build import CAP, PURE_QUOTAS, SCHEDULE, quotas, schedule, write_scene
from dataset_scene_competition_v2.near import replace_scene
from dataset_scene_competition_v2.scenes import (
    CFG, KINDS, LAMBDAS, LAYOUTS, SEED, base_scene, enumerate_indices, label_rows, points_for, rng,
)
from dataset_scene_competition_v2.verify import as_candidates, load_scene


CONDITIONS = {
    "s1_q46_p5": {
        "desc": "6 frames x 1 near-track point, q=[4,6] sigma, PAIR_COUNT=5",
        "near_count": 1,
        "q_min": 4.0,
        "q_max": 6.0,
        "active_frames": (0, 1, 2, 3, 4, 5),
        "pair_count": 5,
    },
    "s2_f3_q35_p5": {
        "desc": "3 frames (1,3,5) x 1 near-track point, q=[3,5] sigma, PAIR_COUNT=5",
        "near_count": 1,
        "q_min": 3.0,
        "q_max": 5.0,
        "active_frames": (1, 3, 5),
        "pair_count": 5,
    },
    "s3_prop_01234": {
        "desc": "Density-proportional nested near-track (lam 50..250 -> 0,1,2,3,4 frames), q=[3.5,5.5] sigma, PAIR_COUNT=4",
        "near_count": 1,
        "q_min": 3.5,
        "q_max": 5.5,
        "active_frames_by_lambda": {
            50: (),
            100: (2,),
            150: (2, 4),
            200: (1, 2, 4),
            250: (1, 2, 4, 5),
        },
        "pair_count": 4,
        "paired_test": True,
    },
    "s4_prop_01246": {
        "desc": "Density-proportional nested near-track (lam 50..250 -> 0,1,2,4,6 frames), q=[3.5,5.5] sigma, PAIR_COUNT=4",
        "near_count": 1,
        "q_min": 3.5,
        "q_max": 5.5,
        "active_frames_by_lambda": {
            50: (),
            100: (2,),
            150: (2, 4),
            200: (1, 2, 4, 5),
            250: (0, 1, 2, 3, 4, 5),
        },
        "pair_count": 4,
        "paired_test": True,
    },
}


def save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_scene(role: str, index: int, layout: str, lam: int, cond: dict):
    base = base_scene(role, index, layout, pair_count=int(cond["pair_count"]))
    if "active_frames_by_lambda" in cond:
        af = tuple(cond["active_frames_by_lambda"][int(lam)])
    else:
        af = tuple(cond["active_frames"])
    base, frames, ids = replace_scene(
        role, index, base, lam, int(cond["near_count"]),
        q_min=float(cond["q_min"]), q_max=float(cond["q_max"]),
        active_frames=af,
    )
    rows = enumerate_indices(frames)
    targets, kinds = label_rows(ids, rows)
    return base, frames, ids, rows, targets, kinds


def build_dataset(cond_name: str, data_dir: Path) -> None:
    if (data_dir / "DONE.json").exists():
        print(f"[{cond_name}] Dataset already built at {data_dir}", flush=True)
        return
    cond = CONDITIONS[cond_name]
    data_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[{cond_name}] Building dataset: {cond['desc']}", flush=True)

    index_rows = []
    frontend_splits = {}
    for role, goal in (("frontend_train", 8000), ("frontend_val", 2000)):
        folder = data_dir / "scenes" / role
        folder.mkdir(parents=True, exist_ok=True)
        pool = defaultdict(list)
        for index, (layout, lam) in enumerate(schedule(role)):
            d = make_scene(role, index, layout, lam, cond)
            base, frames, _, rows, targets, kinds = d
            path = folder / f"{index:05d}.npz"
            write_scene(path, d)
            cnt = np.bincount(kinds, minlength=4).tolist()
            index_rows.append(dict(role=role, index=index, parent_id=f"{role}/{index}",
                                   layout=layout, lam=lam, scene=path.relative_to(data_dir).as_posix(), counts=cnt))
            g = rng(role, index, 99)
            for k in range(4):
                eligible = np.flatnonzero(kinds == k)
                if k and len(eligible) > CAP:
                    eligible = g.choice(eligible, CAP, replace=False)
                if len(eligible):
                    xy = points_for(frames, rows[eligible])
                    speed = np.full(len(eligible), -1, dtype=np.int16)
                    if k == 0:
                        speed[:] = base["speed_bin"][targets[eligible, 0]]
                    meta = np.column_stack((
                        np.full(len(eligible), index), np.full(len(eligible), lam),
                        np.full(len(eligible), LAYOUTS.index(layout)), np.full(len(eligible), k),
                        speed, rows[eligible],
                    ))
                    pool[lam, k].append((xy, meta))
            if (index + 1) % 500 == 0:
                print(f"[{cond_name}] {role}: {index+1} scenes ({time.perf_counter()-t0:.1f}s)", flush=True)

        features, metadata = [], []
        for lam in LAMBDAS:
            supply = {k: (np.concatenate([x for x, _ in pool[lam, k]]) if pool[lam, k] else np.empty((0, 6, 2), np.float32),
                          np.concatenate([m for _, m in pool[lam, k]]) if pool[lam, k] else np.empty((0, 11), np.int64))
                      for k in range(4)}
            want = quotas(role, lam, goal)
            # Graceful fallback if pure clutter pool is slightly under quota
            avail_pure = len(supply[3][0])
            if avail_pure < want[3]:
                short = want[3] - avail_pure
                want[3] = avail_pure
                want[1] += short // 2
                want[2] += short - short // 2
            g = rng(role, lam, 100)
            for k, n in enumerate(want):
                if n == 0:
                    continue
                xy, meta = supply[k]
                if len(xy) < n:
                    raise RuntimeError(f"Shortfall {role} lam={lam} kind={KINDS[k]}: {len(xy)} < {n}")
                pick = g.choice(len(xy), n, replace=False)
                features.append(np.stack([track_features(pts, CFG.dt) for pts in xy[pick]]))
                metadata.append(meta[pick])
        feat = np.concatenate(features).astype(np.float32)
        meta = np.concatenate(metadata).astype(np.int64)
        perm = rng(role, 0, 101).permutation(len(feat))
        feat, meta = feat[perm], meta[perm]
        labels = (meta[:, 3] == 0).astype(np.float32)
        frontend_splits[role] = (feat, labels, meta)

    # Fit min-max normalization strictly on frontend_train
    norm_dict, stats = minmax_normalize_splits({
        "train": torch.from_numpy(frontend_splits["frontend_train"][0]),
        "val": torch.from_numpy(frontend_splits["frontend_val"][0]),
    })
    torch.save(stats, data_dir / "normalization.pt")
    for split_name, role in (("train", "frontend_train"), ("val", "frontend_val")):
        _, y, meta = frontend_splits[role]
        torch.save({
            "features": norm_dict[split_name].float(),
            "labels": torch.from_numpy(y).float(),
            "parent_index": torch.from_numpy(meta[:, 0].copy()),
            "clutter_lambda": torch.from_numpy(meta[:, 1].copy()),
            "layout": torch.from_numpy(meta[:, 2].copy()),
            "kind": torch.from_numpy(meta[:, 3].copy()),
            "speed_bin": torch.from_numpy(meta[:, 4].copy()),
            "point_indices": torch.from_numpy(meta[:, 5:].copy()),
        }, data_dir / f"{split_name}.pt")

    # Build graph_train (750) and graph_val (150) scenes
    for role in ("graph_train", "graph_val"):
        folder = data_dir / "scenes" / role
        folder.mkdir(parents=True, exist_ok=True)
        for index, (layout, lam) in enumerate(schedule(role)):
            d = make_scene(role, index, layout, lam, cond)
            _, _, _, _, _, kinds = d
            path = folder / f"{index:05d}.npz"
            write_scene(path, d)
            cnt = np.bincount(kinds, minlength=4).tolist()
            index_rows.append(dict(role=role, index=index, parent_id=f"{role}/{index}",
                                   layout=layout, lam=lam, scene=path.relative_to(data_dir).as_posix(), counts=cnt))
        print(f"[{cond_name}] {role} built ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save scenes.jsonl & config (test scenes are NEVER written to training manifest)
    (data_dir / "scenes.jsonl").write_text("\n".join(json.dumps(r) for r in index_rows) + "\n", encoding="utf-8")
    save_json(data_dir / "run_config.json", CFG.to_dict())
    save_json(data_dir / "DONE.json", dict(condition=cond_name, config=cond, build_sec=round(time.perf_counter() - t0, 2)))
    print(f"[{cond_name}] Dataset build finished in {time.perf_counter()-t0:.1f}s", flush=True)


def score_scene_candidates(model: torch.nn.Module, stats: dict, scene_path: Path, device: torch.device):
    frames, ids, rows = load_scene(scene_path)
    candidates = as_candidates(frames, ids, rows)
    scale = (stats["max"] - stats["min"]).clamp_min(1e-8)
    scored = []
    with torch.inference_mode():
        for start in range(0, len(candidates), 256):
            blk = candidates[start:start + 256]
            raw = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in blk]))
            x = ((raw - stats["min"]) / scale).clamp(0, 1).to(device)
            sc = torch.sigmoid(model(x)).reshape(-1).cpu().tolist()
            scored.extend(c.with_score(s) for c, s in zip(blk, sc))
    return scored


def eval_scene_selection(selected, target_count=25):
    true_ids = {int(c.target_id) for c in selected if int(c.label) == 1 and int(c.target_id) >= 0}
    tp = len(true_ids)
    fp = len(selected) - tp
    return tp, fp, len(selected), target_count


def train_gatv2_scene_aware(
    train_graphs, val_graphs, output_dir: Path, device: torch.device,
    epochs: int = 120, patience: int = 20, hidden_dim: int = 64, layers: int = 2,
    dropout: float = 0.1, lr: float = 1e-3, weight_decay: float = 1e-4,
    conflict_loss_weight: float = 0.5, conflict_margin: float = 0.5,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    node_dim = int(train_graphs[0].node_features.shape[1])
    edge_dim = int(train_graphs[0].edge_features.shape[1])
    model = CandidateGATv2PostProcessor(node_dim, edge_dim, hidden_dim, layers, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_weight = _pos_weight(train_graphs).to(device)

    # Pre-move graph tensors to GPU for super fast training
    tr_gpu = [
        (g.node_features.to(device), g.edge_index.to(device), g.edge_features.to(device), g.node_labels.to(device))
        for g in train_graphs if g.node_labels.numel() > 0
    ]
    va_gpu = [
        (g.node_features.to(device), g.edge_index.to(device), g.edge_features.to(device), g.node_labels.to(device), g.candidates)
        for g in val_graphs
    ]

    thresholds = [round(0.10 + 0.025 * i, 4) for i in range(31)]  # 0.10 .. 0.85
    best_key = None
    best_info = None
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = tot_bce = tot_conf = 0.0
        for nf, ei, ef, lb in tr_gpu:
            optimizer.zero_grad(set_to_none=True)
            logits = model(nf, ei, ef)
            bce = F.binary_cross_entropy_with_logits(logits, lb, pos_weight=pos_weight)
            conf = _conflict_ranking_loss(logits, lb, ei, ef, margin=conflict_margin)
            loss = bce + conflict_loss_weight * conf
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item())
            tot_bce += float(bce.item())
            tot_conf += float(conf.item())

        model.eval()
        val_logits_list = []
        val_labels_list = []
        val_cands_list = []
        with torch.no_grad():
            for nf, ei, ef, lb, cands in va_gpu:
                if nf.numel() == 0:
                    logits = torch.empty((0,), dtype=torch.float32)
                else:
                    logits = model(nf, ei, ef).cpu()
                val_logits_list.append(logits)
                val_labels_list.append(lb.cpu())
                val_cands_list.append(cands)

        # Node metrics at 0.5
        all_probs = torch.sigmoid(torch.cat(val_logits_list))
        all_labels = torch.cat(val_labels_list)
        node_m = binary_initiation_metrics(all_probs, all_labels, 0.5)

        # Scene-level greedy selection sweep on graph_val
        best_ep_scene = None
        for th in thresholds:
            tp = fp = tot = tgt = 0
            for cands, logits in zip(val_cands_list, val_logits_list):
                sel = select_gnn_scene_tracks(cands, logits, th)
                ti, fi, t_all, t_gt = eval_scene_selection(sel, 25)
                tp += ti; fp += fi; tot += t_all; tgt += t_gt
            pt = tp / max(tgt, 1)
            pf = fp / max(tot, 1)
            prec = tp / max(tot, 1)
            f1 = 2 * prec * pt / max(prec + pt, 1e-12)
            # Prioritize high scene F1 (with mild tie-break for Pt >= 0.945)
            key = (round(f1, 6), round(pt, 6), -round(pf, 6))
            if best_ep_scene is None or key > best_ep_scene[0]:
                best_ep_scene = (key, dict(threshold=th, Pt=pt, Pf_paper=pf, F1=f1, TP=tp, FP=fp, total=tot, target=tgt))

        sc = best_ep_scene[1]
        row = dict(
            epoch=epoch,
            train_loss=tot_loss / len(tr_gpu),
            bce_loss=tot_bce / len(tr_gpu),
            conflict_loss=tot_conf / len(tr_gpu),
            val_node_f1=node_m["F1"],
            val_scene=sc,
        )
        history.append(row)

        if best_key is None or best_ep_scene[0] > best_key:
            best_key = best_ep_scene[0]
            best_info = dict(epoch=epoch, threshold=sc["threshold"], val_scene=sc, val_node=node_m)
            bad_epochs = 0
            _save_checkpoint(dict(
                model=model.state_dict(), epoch=epoch, threshold=sc["threshold"],
                node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
                layers=layers, dropout=dropout,
                conflict_loss_weight=conflict_loss_weight, conflict_margin=conflict_margin,
            ), output_dir / "best.pt")
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or bad_epochs == 0:
            print(f"  GATv2 ep={epoch:03d} loss={row['train_loss']:.4f} (bce={row['bce_loss']:.4f} conf={row['conflict_loss']:.4f}) "
                  f"val_scene@{sc['threshold']:.3f}: Pt={sc['Pt']*100:.2f}% Pf={sc['Pf_paper']*100:.2f}% F1={sc['F1']*100:.2f}% "
                  f"(best={best_info['val_scene']['F1']*100:.2f}%@{best_info['epoch']})", flush=True)

        if bad_epochs >= patience:
            print(f"  GATv2 early stop at epoch {epoch} (best={best_info['epoch']})", flush=True)
            break

    save_json(output_dir / "threshold.json", dict(
        selected_threshold=best_info["threshold"], best_epoch=best_info["epoch"],
        selection_split="graph_val", objective="scene_greedy_F1",
    ))
    save_json(output_dir / "training_summary.json", dict(
        best_epoch=best_info["epoch"], epochs_run=len(history),
        best_threshold=best_info["threshold"],
        val_scene_best=best_info["val_scene"],
        val_node_at_0p5=best_info["val_node"],
        conflict_loss_weight=conflict_loss_weight, conflict_margin=conflict_margin,
        node_dim=node_dim, edge_dim=edge_dim,
    ))
    save_json(output_dir / "history.json", history)
    return best_info


def evaluate_formal_test(cond_name: str, data_dir: Path, run_dir: Path, device: torch.device, n_per_lambda: int = 100):
    """Evaluate DA-TCN, TTGN-only, and TTGN-GATv2 on 500 completely unseen formal test scenes (parent_index >= 10000)."""
    cond = CONDITIONS[cond_name]
    stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
    scale = (stats["max"] - stats["min"]).clamp_min(1e-8)

    # Load all three best checkpoints
    datcn_ck = torch.load(run_dir / "DATCN/best.pt", map_location="cpu", weights_only=False)
    datcn = DATCN(11, 6, CFG.hidden_dim, CFG.dropout).to(device)
    datcn.load_state_dict(datcn_ck["model"]); datcn.eval()
    th_datcn = float(read_json(run_dir / "DATCN/threshold.json")["selected_threshold"])

    ttgn_ck = torch.load(run_dir / "TTGN/best.pt", map_location="cpu", weights_only=False)
    ttgn = TTGN(11, 6, CFG.hidden_dim, CFG.dropout).to(device)
    ttgn.load_state_dict(ttgn_ck["model"]); ttgn.eval()
    th_ttgn = float(read_json(run_dir / "TTGN/threshold.json")["selected_threshold"])

    gat_ck = torch.load(run_dir / "GATv2/best.pt", map_location="cpu", weights_only=False)
    gat = CandidateGATv2PostProcessor(
        int(gat_ck["node_dim"]), int(gat_ck["edge_dim"]),
        int(gat_ck["hidden_dim"]), int(gat_ck["layers"]), float(gat_ck["dropout"]),
    ).to(device)
    gat.load_state_dict(gat_ck["model"]); gat.eval()
    th_gat = float(read_json(run_dir / "GATv2/threshold.json")["selected_threshold"])

    # Deterministic unseen test schedule: 100 scenes per lambda (40 random, 30 cross, 30 formation)
    per_lam_layouts = ["random"] * 40 + ["cross30_60_90"] * 30 + ["formation"] * 30
    test_items = []
    if cond.get("paired_test", False):
        # Paired base target scenes (index 10000..10099) across all 5 nested clutter densities
        perm = np.random.default_rng(SEED + 99000).permutation(len(per_lam_layouts))
        base_items = [(10000 + i, per_lam_layouts[int(p)]) for i, p in enumerate(perm[:n_per_lambda])]
        for lam in LAMBDAS:
            for s_idx, lay in base_items:
                test_items.append((s_idx, lay, lam))
    else:
        idx_counter = 10000
        for lam in LAMBDAS:
            perm = np.random.default_rng(SEED + 99000 + lam).permutation(len(per_lam_layouts))
            for p in perm[:n_per_lambda]:
                test_items.append((idx_counter, per_lam_layouts[int(p)], lam))
                idx_counter += 1

    methods = ("DATCN", "TTGN", "TTGN_GATv2")
    agg = {m: dict(tp=0, fp=0, tot=0, tgt=0, sec=0.0) for m in methods}
    by_lam = {m: {lam: dict(tp=0, fp=0, tot=0, tgt=0, sec=0.0) for lam in LAMBDAS} for m in methods}
    by_lay = {m: {lay: dict(tp=0, fp=0, tot=0, tgt=0) for lay in LAYOUTS} for m in methods}
    fp_comp = {m: Counter() for m in methods}

    print(f"[{cond_name}] Running formal unseen test on {len(test_items)} scenes (12,500 targets)...", flush=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for k_i, (scene_idx, layout, lam) in enumerate(test_items):
            _, frames, ids, rows, _, _ = make_scene("test", scene_idx, layout, lam, cond)
            cands = as_candidates(frames, ids, rows)
            if cands:
                raw_f = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in cands]))
                x_all = ((raw_f - stats["min"]) / scale).clamp(0, 1)
            else:
                x_all = torch.empty((0, 6, 11), dtype=torch.float32)

            # 1) DA-TCN
            ts = time.perf_counter()
            if len(cands):
                sc_d = torch.sigmoid(datcn(x_all.to(device))).reshape(-1).cpu().tolist()
                kept_d = [c.with_score(s) for c, s in zip(cands, sc_d) if s >= th_datcn]
                sel_d = greedy_select_scene_tracks(kept_d, 0.0)
            else:
                sel_d = []
            dt_d = time.perf_counter() - ts

            # 2) TTGN-only
            ts = time.perf_counter()
            if len(cands):
                sc_t = torch.sigmoid(ttgn(x_all.to(device))).reshape(-1).cpu().tolist()
                kept_t = [c.with_score(s) for c, s in zip(cands, sc_t) if s >= th_ttgn]
                sel_t = greedy_select_scene_tracks(kept_t, 0.0)
            else:
                kept_t, sel_t = [], []
            dt_t = time.perf_counter() - ts

            # 3) TTGN-GATv2 (includes TTGN scoring time + graph build + GATv2 + greedy)
            ts_g = time.perf_counter()
            if kept_t:
                g = build_candidate_graph(kept_t, CFG.dt, max_soft_neighbors=6)
                logits_g = gat(g.node_features.to(device), g.edge_index.to(device), g.edge_features.to(device)).cpu()
                sel_g = select_gnn_scene_tracks(g.candidates, logits_g, th_gat)
            else:
                sel_g = []
            dt_g = dt_t + (time.perf_counter() - ts_g)

            for m_name, sel, dt_m in (("DATCN", sel_d, dt_d), ("TTGN", sel_t, dt_t), ("TTGN_GATv2", sel_g, dt_g)):
                tp, fp, tot, tgt = eval_scene_selection(sel, 25)
                agg[m_name]["tp"] += tp; agg[m_name]["fp"] += fp; agg[m_name]["tot"] += tot; agg[m_name]["tgt"] += tgt; agg[m_name]["sec"] += dt_m
                bl = by_lam[m_name][lam]
                bl["tp"] += tp; bl["fp"] += fp; bl["tot"] += tot; bl["tgt"] += tgt; bl["sec"] += dt_m
                bly = by_lay[m_name][layout]
                bly["tp"] += tp; bly["fp"] += fp; bly["tot"] += tot; bly["tgt"] += tgt
                for c in sel:
                    if c.label == 0:
                        tids = [int(z) for z in c.target_ids]
                        fp_comp[m_name][f"{sum(z>=0 for z in tids)}pts_{len({z for z in tids if z>=0})}tgt"] += 1

            if (k_i + 1) % 100 == 0:
                print(f"[{cond_name}] test {k_i+1}/{len(test_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    def summarize(d, n_scenes=None):
        pt = d["tp"] / max(d["tgt"], 1)
        pf = d["fp"] / max(d["tot"], 1)
        prec = d["tp"] / max(d["tot"], 1)
        f1 = 2 * prec * pt / max(prec + pt, 1e-12)
        out = dict(Pt=round(pt * 100, 3), Pf_paper=round(pf * 100, 3), F1=round(f1 * 100, 3),
                   TP=d["tp"], FP=d["fp"], total=d["tot"], target=d["tgt"])
        if n_scenes and "sec" in d:
            out["Ta_ms"] = round(d["sec"] / n_scenes * 1000, 3)
        return out

    report = dict(
        condition=cond_name,
        config=cond,
        test_scenes=len(test_items),
        thresholds=dict(DATCN=th_datcn, TTGN=th_ttgn, GATv2=th_gat),
        overall={m: summarize(agg[m], len(test_items)) for m in methods},
        by_lambda={m: {str(lam): summarize(by_lam[m][lam], n_per_lambda) for lam in LAMBDAS} for m in methods},
        by_layout={m: {lay: summarize(by_lay[m][lay]) for lay in LAYOUTS} for m in methods},
        fp_composition={m: dict(fp_comp[m].most_common(8)) for m in methods},
    )
    save_json(run_dir / "test_results.json", report)
    print(f"\n=== [{cond_name}] FORMAL TEST SUMMARY (500 unseen scenes, 5-clutter avg) ===", flush=True)
    for m in methods:
        r = report["overall"][m]
        print(f"  {m:12s}: Pt={r['Pt']:6.2f}%  Pf={r['Pf_paper']:5.2f}%  F1={r['F1']:6.2f}%  Ta={r['Ta_ms']:.2f}ms", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--gat-epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--conflict-weight", type=float, default=0.5)
    p.add_argument("--conflict-margin", type=float, default=0.5)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "data" / args.cond
    run_dir = ROOT / "runs" / args.cond
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"

    def set_stage(stage, **extra):
        st = dict(condition=args.cond, stage=stage, pid=os.getpid(),
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        save_json(status_path, st)
        print(f"[{args.cond}] STAGE {stage}", flush=True)

    # 1. Build dataset
    set_stage("build_dataset")
    build_dataset(args.cond, data_dir)

    cfg = replace(CFG, epochs=args.epochs, early_stop_patience=args.patience, radar_range_m=float(CFG.radar_range_m))

    # 2. Train DA-TCN
    set_stage("DATCN_training")
    set_seed(cfg.seed)
    train_model("DATCN", DATCN, cfg, data_dir, run_dir / "DATCN", str(device))
    best_d = torch.load(run_dir / "DATCN/best.pt", map_location="cpu", weights_only=False)
    hist_d = read_json(run_dir / "DATCN/history.json")
    row_d = hist_d[best_d["epoch"] - 1]
    save_json(run_dir / "DATCN/threshold.json", dict(selected_threshold=float(row_d["selected_threshold"]), best_epoch=best_d["epoch"]))
    save_json(run_dir / "DATCN/training_summary.json", dict(best_epoch=best_d["epoch"], epochs_run=len(hist_d), validation=row_d))

    # 3. Train TTGN
    set_stage("TTGN_training")
    set_seed(cfg.seed)
    train_model("TTGN", TTGN, cfg, data_dir, run_dir / "TTGN", str(device))
    best_t = torch.load(run_dir / "TTGN/best.pt", map_location="cpu", weights_only=False)
    hist_t = read_json(run_dir / "TTGN/history.json")
    row_t = hist_t[best_t["epoch"] - 1]
    th_ttgn = float(row_t["selected_threshold"])
    save_json(run_dir / "TTGN/threshold.json", dict(selected_threshold=th_ttgn, best_epoch=best_t["epoch"]))
    save_json(run_dir / "TTGN/training_summary.json", dict(best_epoch=best_t["epoch"], epochs_run=len(hist_t), validation=row_t))

    # 4. Freeze TTGN & build conflict graphs
    set_stage("graph_building")
    ttgn = TTGN(11, 6, cfg.hidden_dim, cfg.dropout).to(device)
    ttgn.load_state_dict(best_t["model"]); ttgn.eval().requires_grad_(False)
    stats = torch.load(data_dir / "normalization.pt", map_location="cpu", weights_only=False)
    rows = [json.loads(x) for x in (data_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    gdir = run_dir / "graphs"; gdir.mkdir(exist_ok=True)
    pools = {}
    info = {}
    for role in ("graph_train", "graph_val"):
        pool, pids = [], []
        for r in (x for x in rows if x["role"] == role):
            scored = score_scene_candidates(ttgn, stats, data_dir / r["scene"], device)
            kept = [c for c in scored if c.score >= th_ttgn]
            pool.append(build_candidate_graph(kept, CFG.dt, max_soft_neighbors=6))
            pids.append(r["parent_id"])
        pools[role] = pool
        info[role] = _graph_dataset_stats(pool)
        _save_checkpoint(dict(graphs=pool, parent_ids=pids, threshold=th_ttgn), gdir / f"{role}.pt")
        print(f"[{args.cond}] {role}: {info[role]}", flush=True)
    del ttgn
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Train GATv2 with conflict ranking loss & scene-level val calibration
    set_stage("GATv2_training", graph_stats=info)
    set_seed(cfg.seed + 4000001)
    gat_info = train_gatv2_scene_aware(
        pools["graph_train"], pools["graph_val"], run_dir / "GATv2", device,
        epochs=args.gat_epochs, patience=args.patience,
        hidden_dim=64, layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-4,
        conflict_loss_weight=args.conflict_weight, conflict_margin=args.conflict_margin,
    )

    # 6. Formal unseen 500-scene test evaluation
    set_stage("formal_test_eval")
    report = evaluate_formal_test(args.cond, data_dir, run_dir, device, n_per_lambda=100)
    set_stage("complete", val_gatv2=gat_info["val_scene"], test_overall=report["overall"])
    print(f"[{args.cond}] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
