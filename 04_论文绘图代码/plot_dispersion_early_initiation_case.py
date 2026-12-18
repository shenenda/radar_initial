"""分离初期起批效果示意图（分方法对比）：代表案例 + 黑色原航迹持续跟踪。

数据来源：m6_mixed_k012_v1/runs/m6_k0/dispersion_formal.json 的 case 字段（服务器重跑所得，
     100 次 MC 中的代表案例：脚本按“STCGR 全对、其余方法均出现跨目标误联”自动选出）。
     每个方法的 tp_tracks / fp_tracks 都是该案例在起点窗口（分离后 0–25 s，6 帧）的真实输出，
     每条航迹的 target_ids 记录了它逐帧对应的量测归属（-1 为杂波）。

作图说明：
  * 起点窗口 = 分离后首个呈现 4 个可区分独立量测的扫描帧起 6 帧（本案例 τ=+5…+30 s）。
  * 黑色航迹为原航迹的理论预设（穿过分离点、沿导引头平均速度外推），用于表明这里只比较
    “新生分导航迹的起批能力”，原航迹本身由预测关联持续稳定跟踪、不参与重新起批。
  * 背景杂波按帧着色（T1…T6 对应窗口内 6 个扫描时刻），便于看出各帧量测的分布。
  * 图内不使用文字框，只保留无边框标注。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CASE_JSON = ROOT / "m6_mixed_k012_v1" / "runs" / "m6_k0" / "dispersion_formal.json"
OUT = Path(__file__).resolve().with_name("fig5c_dispersion_early_initiation_case")

SIG_R = 0.020            # km，距离量测噪声 20 m
SIG_T = np.deg2rad(0.1)  # rad，角度量测噪声 0.1 deg

INK = "#1A1A1A"
GUIDE = "#8A8A8A"
FIRST = "#D95319"
TP = "#D90000"
FP = "#0033CC"
MISS = "#5A5A5A"
GATE = "#B83B00"
PANEL_BG = "#F6F6F6"
GRID = "#E4E4E4"

# 逐帧杂波配色（沿用 MATLAB 默认色序，T1…T6 = 窗口内 6 个扫描时刻）
CLUTTER_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE"]

HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

METHODS = [
    ("Logic", "Logic"),
    ("DLTS", "DLTS-greedy"),
    ("DATCN", "DATCN-greedy"),
    ("TTGN", "TTGN-greedy"),
    ("STCGR", "STCGR-Net（本文）"),
]


def sigma_m(range_km):
    return np.hypot(SIG_R, np.asarray(range_km, dtype=float) * SIG_T)


def load_case():
    data = json.loads(CASE_JSON.read_text(encoding="utf-8"))["case"]
    frames = [np.asarray(f, dtype=float) for f in data["frames_km"]]
    ids = [np.asarray(i) for i in data["ids"]]
    gt = np.asarray(data["gt_tracks_km"], dtype=float)
    onset_pts = frames[0][ids[0] >= 0]
    return data, frames, ids, gt, onset_pts


def style_axes(ax, bg=PANEL_BG):
    ax.set_facecolor(bg)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.5, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#262626")
        spine.set_linewidth(0.7)
    ax.tick_params(which="both", direction="in", top=True, right=True, color="#262626",
                   labelsize=7.8, length=3.0, width=0.65)


def make_figure():
    data, frames, ids, gt, onset_pts = load_case()
    n_post = gt.shape[1]
    cen0 = onset_pts.mean(axis=0)
    rng0 = float(np.linalg.norm(onset_pts, axis=1).mean())
    sig0 = float(sigma_m(rng0))
    gate_r = 3.0 * sig0
    d0 = np.linalg.norm(onset_pts[:, None, :] - onset_pts[None, :, :], axis=-1)
    gap0 = float(d0[np.triu_indices(len(onset_pts), 1)].min())

    # 原航迹理论预设：穿过分离点、沿导引头平均速度外推
    v_frame = ((gt[:, -1, :] - gt[:, 0, :]) / (n_post - 1)).mean(axis=0)
    k_line = np.linspace(-2.0, 8.0, 160)
    preset_xy = cen0 + np.outer(k_line, v_frame)
    preset_marks = cen0 + np.outer(np.arange(-2, 9, dtype=float), v_frame)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10.0,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.8,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#262626",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.dpi": 600,
        "figure.dpi": 200,
    })

    fig = plt.figure(figsize=(12.8, 7.4), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.985, top=0.905, bottom=0.135,
                          hspace=0.34, wspace=0.16)

    x0, x1 = 26.5, 46.0
    y0, y1 = 34.5, 46.5

    for idx, (key, disp) in enumerate(METHODS):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        style_axes(ax)
        mdata = data["methods"][key]

        # 背景杂波：逐帧配色
        for fi, xy in enumerate(frames):
            m = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
            if np.any(m):
                ax.scatter(xy[m, 0], xy[m, 1], marker="+", s=17,
                           c=CLUTTER_COLORS[fi % len(CLUTTER_COLORS)],
                           linewidths=0.65, alpha=0.85, zorder=2)

        # 导引头参考轨迹（真值连线）
        for i in range(gt.shape[0]):
            ax.plot(gt[i, :, 0], gt[i, :, 1], color=GUIDE, lw=0.85,
                    linestyle=(0, (3.0, 2.4)), zorder=3)

        # 黑色原航迹：理论预设、持续稳定跟踪
        ax.plot(preset_xy[:, 0], preset_xy[:, 1], color=INK, lw=2.1, zorder=4,
                solid_capstyle="round")
        ax.scatter(preset_marks[:, 0], preset_marks[:, 1], facecolors="white",
                   edgecolors=INK, s=14, linewidths=0.9, zorder=5)

        # 漏批导引头
        for tid in mdata["missed_tids"]:
            ax.plot(gt[tid, :, 0], gt[tid, :, 1], color=MISS, lw=2.6,
                    linestyle=(0, (1.2, 1.6)), zorder=3.5)

        # 跨目标误联虚假航迹
        for track in mdata["fp_tracks"]:
            if not track["is_disp_related"]:
                continue
            pts = np.asarray(track["points_km"], dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], linestyle=(0, (4.2, 2.0)), color=FP, lw=1.4,
                    marker="s", markersize=3.6, markerfacecolor="white",
                    markeredgecolor=FP, markeredgewidth=0.85, zorder=6)

        # 正确起批航迹
        for track in mdata["tp_tracks"]:
            pts = np.asarray(track["points_km"], dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], color=TP, lw=1.8, marker="o", markersize=3.8,
                    markerfacecolor=TP, markeredgecolor="white", markeredgewidth=0.5, zorder=7)

        # 分离瞬间 + 起点帧量测
        ax.scatter([cen0[0]], [cen0[1]], marker="*", s=150, c=FIRST,
                   edgecolors=INK, linewidths=0.5, zorder=9)
        ax.scatter(onset_pts[:, 0], onset_pts[:, 1], c=FIRST, s=42,
                   edgecolors="white", linewidths=0.7, zorder=8)

        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
        ax.set_xticks((30, 35, 40, 45))
        ax.set_yticks((36, 39, 42, 45))
        tag = "abcde"[idx]
        ax.set_title(f"({tag}) {disp}：真起批 {mdata['tp']}/{gt.shape[0]}，"
                     f"跨目标误联 {mdata['fp_disp']} 条", fontsize=8.8, pad=5)
        if idx % 3 == 0:
            ax.set_ylabel("Y (km)", fontsize=8.8)
        if idx >= 3:
            ax.set_xlabel("X (km)", fontsize=8.8)

    # ---------------- (f) 起点帧放大 ----------------
    axz = fig.add_subplot(gs[1, 2])
    style_axes(axz, bg="white")
    zx0, zx1 = cen0[0] - 1.6, cen0[0] + 1.6
    zy0, zy1 = cen0[1] - 1.5, cen0[1] + 1.5
    for i in range(onset_pts.shape[0]):
        axz.add_patch(Circle((onset_pts[i, 0], onset_pts[i, 1]), gate_r, fill=False,
                             edgecolor=GATE, linewidth=0.7, linestyle=(0, (2.4, 1.8)), zorder=3))
    axz.plot(preset_xy[:, 0], preset_xy[:, 1], color=INK, lw=1.8, zorder=4)
    axz.scatter(preset_marks[:, 0], preset_marks[:, 1], facecolors="white", edgecolors=INK,
                s=10, linewidths=0.8, zorder=5)
    axz.scatter(onset_pts[:, 0], onset_pts[:, 1], c=FIRST, s=78, edgecolors="white",
                linewidths=0.9, zorder=8)
    for i in range(onset_pts.shape[0]):
        dy = -0.20 if onset_pts[i, 1] < cen0[1] else 0.17
        axz.text(onset_pts[i, 0] + 0.16, onset_pts[i, 1] + dy, f"$S_{i + 1}$", fontsize=7.2,
                 color="#8A2B00", ha="left", va="center", zorder=9, path_effects=HALO)
    axz.set(xlim=(zx0, zx1), ylim=(zy0, zy1), aspect="equal")
    axz.set_xticks((43.0, 44.0))
    axz.set_yticks((43.0, 44.0))
    axz.set_xlabel("X (km)", fontsize=8.8)
    axz.set_title("(f) 起点帧放大：可区分但互落关联门", fontsize=8.8, pad=5)
    axz.text(zx0 + 0.08, zy0 + 0.12,
             f"$\\Delta_{{min}}$ = {gap0:.2f} km，$3\\sigma_m$ = {gate_r:.2f} km",
             fontsize=7.0, color="#333333", ha="left", va="bottom", zorder=9,
             path_effects=HALO)

    fig.suptitle("分离初期起批效果对比：同一案例在起点窗口内的起批输出", y=0.968,
                 fontsize=13.2, color=INK)

    handles = [
        Line2D([], [], color=INK, lw=2.1, marker="o", markersize=4.4,
               markerfacecolor="white", markeredgecolor=INK,
               label="原航迹（理论预设，持续稳定跟踪）"),
        Line2D([], [], marker="*", color="none", markerfacecolor=FIRST,
               markeredgecolor=INK, markersize=9, label="分离瞬间"),
        Line2D([], [], marker="o", color="none", markerfacecolor=FIRST,
               markeredgecolor="white", markersize=5.8, label="起点帧量测"),
        Line2D([], [], color=TP, lw=1.8, marker="o", markersize=4.0, label="正确起批航迹"),
        Line2D([], [], color=FP, lw=1.4, linestyle=(0, (4.2, 2.0)), marker="s",
               markersize=3.6, markerfacecolor="white", markeredgecolor=FP,
               label="跨目标误联虚假航迹"),
        Line2D([], [], color=MISS, lw=2.6, linestyle=(0, (1.2, 1.6)), label="漏批导引头"),
        Line2D([], [], color=GUIDE, lw=0.85, linestyle=(0, (3.0, 2.4)), label="导引头参考轨迹"),
    ]
    handles += [
        Line2D([], [], marker="+", color="none", markeredgecolor=CLUTTER_COLORS[f],
               markersize=6.0, markeredgewidth=1.0,
               label=f"杂波 $T_{{{f + 1}}}$（τ=+{5 * (f + 1)} s）")
        for f in range(len(frames))
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
                     ncol=7, frameon=True, fancybox=False, edgecolor="#262626",
                     framealpha=1.0, facecolor="white", fontsize=7.4,
                     handlelength=1.9, columnspacing=1.15, handletextpad=0.45)
    leg.get_frame().set_linewidth(0.65)

    return fig, info_dict(data, cen0, gap0, sig0, gate_r, rng0)


def info_dict(data, cen0, gap0, sig0, gate_r, rng0):
    return {
        "trial": int(data["trial"]),
        "adj_angle_deg": data["adj_angle_deg"],
        "init_sep_m": data["init_sep_m"],
        "onset_center_km": cen0.tolist(),
        "gap_min_km": gap0,
        "sigma_m_km": sig0,
        "gate_radius_km": gate_r,
        "mean_range_km": rng0,
        "methods": {k: {"tp": v["tp"], "fp_disp": v["fp_disp"], "fp_total": v["fp_total"],
                        "missed": v["missed_tids"],
                        "tp_ids": [t["target_ids"] for t in v["tp_tracks"]],
                        "fp_ids": [t["target_ids"] for t in v["fp_tracks"] if t["is_disp_related"]]}
                    for k, v in data["methods"].items()},
    }


if __name__ == "__main__":
    figure, info = make_figure()
    for extension in ("pdf", "svg", "png"):
        figure.savefig(OUT.with_suffix(f".{extension}"), dpi=600, bbox_inches="tight",
                       pad_inches=0.08, facecolor="white")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    for extension in ("pdf", "svg", "png"):
        path = OUT.with_suffix(f".{extension}")
        print(f"{path}  {path.stat().st_size / 1024:.1f} KB")
    plt.close(figure)
