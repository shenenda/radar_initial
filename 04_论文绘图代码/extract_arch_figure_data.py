"""为网络架构图提取真实数据：scene 54161（λ=250）的点迹、候选、TTGN 中间激活与 GATv2 重评分结果。

输出：03_训练权重与实验结果数据/results/arch_figure_data.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "01_核心网络与算法源码"
sys.path.insert(0, str(SRC))

from binary_track_initiation_6f.TTGN.model import TTGN  # noqa: E402
from binary_track_initiation_6f.common.features import track_features  # noqa: E402
from binary_track_initiation_6f.graph_postprocess.graph_builder import build_candidate_graph  # noqa: E402
from binary_track_initiation_6f.graph_postprocess.model import CandidateGATv2PostProcessor  # noqa: E402
from binary_track_initiation_6f.graph_postprocess.selection import select_gnn_scene_tracks  # noqa: E402
from dataset_scene_competition_v2.scenes import CFG, as_candidates, enumerate_indices  # noqa: E402

DATA = ROOT / "03_训练权重与实验结果数据"
CK = DATA / "checkpoints"
scene = json.loads((DATA / "results" / "scene_export_54161" / "scene_data.json").read_text(encoding="utf-8"))
frames = tuple(np.asarray(f, dtype=np.float32) for f in scene["frames"])
ids = tuple(np.asarray(i, dtype=np.int16) for i in scene["ids"])

rows = enumerate_indices(frames)
cs = as_candidates(frames, ids, rows)
print("candidates", len(cs))

stats = torch.load(DATA / "normalization.pt", map_location="cpu", weights_only=False)
lo, scale = stats["min"], (stats["max"] - stats["min"]).clamp_min(1e-8)
ck = torch.load(CK / "TTGN" / "best.pt", map_location="cpu", weights_only=False)
ttgn = TTGN(11, 6, 64, 0.2)
ttgn.load_state_dict(ck["model"])
ttgn.eval()
th1 = json.loads((CK / "TTGN" / "threshold.json").read_text())["selected_threshold"]

ckg = torch.load(CK / "GATv2" / "best.pt", map_location="cpu", weights_only=False)
gat = CandidateGATv2PostProcessor(ckg["node_dim"], ckg["edge_dim"], ckg["hidden_dim"], ckg["layers"], ckg["dropout"])
gat.load_state_dict(ckg["model"])
gat.eval()
th2 = json.loads((CK / "GATv2" / "threshold.json").read_text())["selected_threshold"]


def ttgn_trace(x: torch.Tensor) -> dict:
    """逐层复现 TTGN.forward 并记录中间量（与 TTGN/model.py 完全一致）。"""
    m = ttgn
    h = m.backbone(x)
    ch, w = m.channel_attention(h)
    z = h + m.position[:, : h.size(1), :]
    layer = m.temporal_transformer.layers[0]
    _, attn = layer.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
    t = m.temporal_transformer(z)
    g = torch.sigmoid(m.gate(torch.cat([ch, t], dim=-1)))
    f = g * ch + (1 - g) * t
    pooled = torch.cat([f.mean(1), f.max(1).values], -1)
    logit = m.classifier(pooled).squeeze(-1)
    return dict(H=h, Hc=ch, w=w, A=attn, Ht=t, G=g, F=f, z=pooled, s=torch.sigmoid(logit))


with torch.inference_mode():
    X = torch.from_numpy(np.stack([track_features(c.points, CFG.dt) for c in cs]))
    Xn = ((X - lo) / scale).clamp(0, 1)
    scores = torch.sigmoid(ttgn(Xn)).numpy()
    keep_idx = [i for i, s in enumerate(scores) if s >= th1]
    keep = [cs[i].with_score(float(scores[i])) for i in keep_idx]
    g = build_candidate_graph(keep, CFG.dt, max_soft_neighbors=6)
    logits = gat(g.node_features, g.edge_index, g.edge_features)
    shat = torch.sigmoid(logits).numpy()
    selected = select_gnn_scene_tracks(g.candidates, logits, th2)
print("kept", len(keep), "edges", g.edge_index.shape[1], "selected", len(selected),
      "TP", sum(c.label for c in selected))

# ---------------- 交叉目标冲突簇：目标 6 / 14 的真候选及与其共享点迹的保留候选
truth_ids = (6, 14)
node_of = {i: n for n, i in enumerate(keep_idx)}
true_nodes = [n for n, c in enumerate(keep) if c.label and c.target_id in truth_ids]
keys = {n: set(keep[n].point_keys) for n in range(len(keep))}
cluster = set(true_nodes)
for n in true_nodes:
    for m in range(len(keep)):
        if m != n and keys[n] & keys[m]:
            cluster.add(m)
cluster = sorted(cluster, key=lambda n: -shat[n])
sel_keys = {tuple(c.point_keys) for c in selected}
cluster_rows = []
for n in cluster:
    c = keep[n]
    cluster_rows.append(dict(
        node=int(n), label=int(c.label), target_id=int(c.target_id),
        target_ids=[int(v) for v in c.target_ids], points=np.asarray(c.points).tolist(),
        point_keys=[list(map(int, k)) for k in c.point_keys],
        s=float(c.score), shat=float(shat[n]), selected=tuple(c.point_keys) in sel_keys,
        node_features=g.node_features[n].tolist(),
    ))
    print(f"node {n:4d} label={c.label} tids={list(c.target_ids)} s={c.score:.3f} shat={shat[n]:.3f} sel={tuple(c.point_keys) in sel_keys}")

# 簇内及簇外邻接边（含 8 维边特征）
ei = g.edge_index.numpy()
cl_set = set(cluster)
cluster_edges = []
for e in range(ei.shape[1]):
    a, b = int(ei[0, e]), int(ei[1, e])
    if a in cl_set or b in cl_set:
        cluster_edges.append(dict(src=a, dst=b, features=g.edge_features[e].tolist()))

# ---------------- 代表性真候选（目标 6）的 TTGN 中间激活
rep = max((i for i in keep_idx if cs[i].label and cs[i].target_id == 6), key=lambda i: scores[i])
with torch.inference_mode():
    tr = ttgn_trace(Xn[rep:rep + 1])
act = {k: v[0].numpy().tolist() for k, v in tr.items()}
act["X"] = Xn[rep].numpy().tolist()
act["points"] = np.asarray(cs[rep].points).tolist()

# ---------------- 从目标 6 首帧点迹出发的候选扇形（波门枚举的真实结果）
first_key = cs[rep].point_keys[0]
fan = [i for i, c in enumerate(cs) if c.point_keys[0] == first_key]
fan_rows = [dict(points=np.asarray(cs[i].points).tolist(), label=int(cs[i].label), s=float(scores[i]),
                 target_ids=[int(v) for v in cs[i].target_ids]) for i in sorted(fan, key=lambda i: -scores[i])]
print("fan size", len(fan_rows), [round(r['s'], 3) for r in fan_rows][:12])
# 未通过 tau1 的低分候选示例（用于"高置信度候选筛选"一栏）
low = [i for i in np.argsort(scores) if scores[i] < th1][:: max(1, int((scores < th1).sum() // 6))][:6]
low_rows = [dict(points=np.asarray(cs[i].points).tolist(), label=int(cs[i].label), s=float(scores[i])) for i in low]

out = dict(
    fan=fan_rows, rejected=low_rows,
    scene_index=scene["scene_index"], lam=scene["lam"], dt=CFG.dt,
    n_candidates=len(cs), n_kept=len(keep), n_edges=int(g.edge_index.shape[1]),
    n_selected=len(selected), n_tp=int(sum(c.label for c in selected)), tau1=th1, tau2=th2,
    frames=scene["frames"], ids=scene["ids"], gt_tracks=scene["gt_tracks"],
    selected_tracks=[np.asarray(c.points).tolist() for c in selected],
    selected_labels=[int(c.label) for c in selected],
    cluster=cluster_rows, cluster_edges=cluster_edges, rep_activations=act, rep_score=float(scores[rep]),
)
path = DATA / "results" / "arch_figure_data.json"
path.write_text(json.dumps(out), encoding="utf-8")
print("saved", path)
