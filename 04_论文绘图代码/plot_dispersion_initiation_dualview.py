"""分离目标的可区分量测与航迹起批起点：三维视图 + XY 俯视图 + 起点帧放大。

作图约定（相对旧 fig5 的改动）：
  1. 起批起点由量测本身确定——分离前目标只有 1 个量测，由预测关联持续维持（不重新起批）；
     分离后首个呈现 4 个可区分独立量测的扫描帧即起批起点，其后 6 帧构成起批窗口。
     判据：4 个导引头量测两两间距 >= 1 个量测分辨单元
           sigma_m = sqrt(sigma_r^2 + (R*sigma_theta)^2)，
           参数取 m6_mixed_k012_v1/run.py：sigma_r = 20 m，sigma_theta = 0.1 deg，dt = 5 s。
  2. 黑色原航迹按理论预设持续给出：分离后它仍由预测关联稳定跟踪，因此三维视图里黑色抛物线
     贯穿全时间跨度，俯视图里以粗虚线外推到窗口末端；原航迹不参与重新起批。
  3. 图中不使用文字框，只保留无边框标注（白色描边保证可读）与“放大区”虚线框。

数据（真实导出，非示意）：
  m6_mixed_k012_v1/runs/m6_k0/dispersion_full_traj_case.json
      单枚导弹分离出 4 个导引头 + lambda=250 均匀杂波的全轨迹案例（6 帧分离前 + 11 帧分离后）。
  m6_mixed_k012_v1/runs/m6_k0/dispersion_formal.json
      100 次 MC 正式结果（服务器重跑所得），用于起批起点窗口的 Pt / Pf / 全簇净起批率。

说明：三维视图竖向 Z 轴是原航迹的理论预设弹道高度（示意抛物线，沿用参考示意图的三维设定）；
      水平 X/Y、全部量测点与杂波点均为导出数据。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "m6_mixed_k012_v1" / "runs" / "m6_k0"
OUT = Path(__file__).resolve().with_name("fig5b_dispersion_initiation_dualview")

DT = 5.0                 # s，雷达扫描间隔（m6_mixed_k012_v1/run.py: CFG.dt）
SIG_R = 0.020            # km，距离量测噪声 20 m
SIG_T = np.deg2rad(0.1)  # rad，角度量测噪声 0.1 deg

# 原航迹理论预设弹道（示意抛物线，顶点在分离点附近，随 X 下降）
PRESET_X_VERTEX = 28.0
PRESET_Z_PEAK = 4.2
PRESET_CURV = 0.0022

INK = "#1A1A1A"          # 原航迹 / 主轴
GUIDE = "#777777"        # 示意连线（参考轨迹）
CLUTTER = "#BEBEBE"      # 背景杂波
FIRST = "#D95319"        # 起批起点帧量测 / 分离瞬间
LATER = "#0072BD"        # 后续量测
GRID = "#DFDFDF"
GATE = "#B83B00"         # 关联门

HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def preset_z(x_km):
    """原航迹理论预设弹道高度（km，示意抛物线）。"""
    return PRESET_Z_PEAK - PRESET_CURV * (np.asarray(x_km, dtype=float) - PRESET_X_VERTEX) ** 2


def sigma_m(range_km):
    """量测标准差（km）：距离-角度锁定噪声在笛卡尔平面的等效尺度。"""
    return np.hypot(SIG_R, np.asarray(range_km, dtype=float) * SIG_T)


def load_case():
    fc = json.loads((RUN_DIR / "dispersion_full_traj_case.json").read_text(encoding="utf-8"))
    df = json.loads((RUN_DIR / "dispersion_formal.json").read_text(encoding="utf-8"))
    data = {
        "mother_true": np.asarray(fc["mother_true_km"], dtype=float),
        "mother_obs": np.asarray(fc["mother_obs_km"], dtype=float),
        "seekers_true": np.asarray(fc["seekers_true_km"], dtype=float),
        "seekers_obs": np.asarray(fc["seekers_obs_km"], dtype=float),
        "clutter_post": [np.asarray(c, dtype=float) for c in fc["clutter_post_km"]],
        "summary": df["summary"],
    }
    n_pre = data["mother_true"].shape[0]
    n_post = data["seekers_true"].shape[1]
    # 原航迹最后一帧对应分离时刻 tau = 0，其后每帧 +DT
    data["tau_pre"] = np.arange(-(n_pre - 1), 1, dtype=float) * DT
    data["tau_post"] = (np.arange(n_post, dtype=float) + 1.0) * DT
    return data


def pair_min_gap(points_km):
    """4 个量测的最小两两间距（km）。"""
    diff = points_km[:, None, :] - points_km[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    return float(dist[np.triu_indices(len(points_km), 1)].min())


def find_onset(d):
    """首个“4 个量测两两间距 >= 1 个分辨单元 sigma_m”的分离后扫描帧序号。"""
    units = sigma_m(np.linalg.norm(d["seekers_obs"], axis=-1).mean(axis=0))
    gaps = np.array([pair_min_gap(d["seekers_obs"][:, f, :])
                     for f in range(d["seekers_obs"].shape[1])])
    return int(np.argmax(gaps >= units)), gaps, units


def style_2d_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.55, linestyle="-")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#262626")
        spine.set_linewidth(0.75)
    ax.tick_params(which="both", direction="in", top=True, right=True, color="#262626")


def make_figure():
    d = load_case()
    mo, mt = d["mother_obs"], d["mother_true"]
    so, st = d["seekers_obs"], d["seekers_true"]
    tau_post = d["tau_post"]
    n_post = so.shape[1]
    onset, gaps, units = find_onset(d)
    tau_onset = tau_post[onset]
    win_len = 6
    tau_win_end = tau_post[onset + win_len - 1]

    # 起点帧几何量
    pts0 = so[:, onset, :]
    gap0_min = pair_min_gap(pts0)
    rng0 = float(np.linalg.norm(pts0, axis=1).mean())
    sig0 = float(sigma_m(rng0))
    gate_r = 3.0 * sig0
    cen0 = pts0.mean(axis=0)

    # 原航迹理论预设：分离后继续匀速外推（俯视图粗虚线 / 三维视图按预设高度）
    v_preset = (mt[-1] - mt[-2]) / DT
    tau_ext = np.linspace(0.0, tau_post[-1], 120)
    ext_xy = mt[-1] + np.outer(tau_ext, v_preset)
    preset_post = mt[-1] + np.outer(tau_post, v_preset)

    # 100 次 MC 统计（起点窗口）
    mc = d["summary"]["windows"][str(onset)]["methods"]
    order = [("Logic", "Logic"), ("DLTS", "DLTS-greedy"), ("DATCN", "DATCN-greedy"),
             ("TTGN", "TTGN-greedy"), ("STCGR", "STCGR-Net（本文）")]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10.5,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#262626",
        "axes.labelsize": 9.6,
        "axes.titlesize": 9.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#262626",
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.dpi": 600,
        "figure.dpi": 200,
    })

    fig = plt.figure(figsize=(12.4, 5.7), facecolor="white")
    ax3 = fig.add_axes((0.024, 0.165, 0.352, 0.655), projection="3d",
                       proj_type="ortho", computed_zorder=False)
    axp = fig.add_axes((0.474, 0.165, 0.286, 0.655))
    axz = fig.add_axes((0.778, 0.165, 0.214, 0.655))

    # ---------------- (a) 三维视图：X-Y-预设弹道高度 ----------------
    ax3.set_box_aspect((61.0, 29.0, 30.0), zoom=1.20)
    ax3.view_init(elev=22, azim=-58)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo["grid"].update(color=GRID, linewidth=0.55)
        axis.line.set_color("#262626")
        axis.line.set_linewidth(0.75)
        axis.labelpad = 1
    ax3.tick_params(labelsize=8.2, pad=0, colors="#262626", width=0.7, length=3.2)
    ax3.set(xlim=(9, 70), ylim=(41, 70), zlim=(0.3, 4.6),
            xticks=(10, 30, 50, 70), yticks=(45, 55, 65), zticks=(1, 2, 3, 4),
            xlabel="X (km)", ylabel="Y (km)", zlabel=r"预设弹道高度 $Z$ (km)")

    # 杂波：起点附近三帧，各自落在该帧的预设高度切片上
    for j in (onset, onset + 1, onset + 2):
        if j >= n_post:
            continue
        xy = d["clutter_post"][j]
        z_slice = float(preset_z(so[:, j, 0].mean()))
        ax3.scatter(xy[:, 0], xy[:, 1], np.full(len(xy), z_slice), marker="+",
                    s=5.0, c=CLUTTER, linewidths=0.4, alpha=0.40, depthshade=False, zorder=1)

    # 原航迹理论预设：实测段 + 预设外推段，连续贯穿全时间跨度（黑色抛物线）
    x_curve = np.r_[mo[:, 0], ext_xy[:, 0]]
    y_curve = np.r_[mo[:, 1], ext_xy[:, 1]]
    ax3.plot(x_curve, y_curve, preset_z(x_curve), color=INK, lw=2.0, zorder=4,
             solid_capstyle="round")
    # 分离前实测点（黑实心）；分离后预设点（黑空心小圈，表示持续稳定跟踪）
    ax3.scatter(mo[:, 0], mo[:, 1], preset_z(mo[:, 0]), c=INK, s=17, edgecolors="white",
                linewidths=0.45, depthshade=False, zorder=5)
    ax3.scatter(preset_post[:, 0], preset_post[:, 1], preset_z(preset_post[:, 0]),
                facecolors="white", edgecolors=INK, s=13, linewidths=0.9,
                depthshade=False, zorder=5)
    # 分离瞬间
    ax3.scatter([mt[-1, 0]], [mt[-1, 1]], [float(preset_z(mt[-1, 0]))], marker="*", s=150,
                c=FIRST, edgecolors=INK, linewidths=0.55, depthshade=False, zorder=8)
    # 导引头参考轨迹（示意连线，沿预设高度）
    for i in range(st.shape[0]):
        ax3.plot(np.r_[mt[-1, 0], st[i, :, 0]], np.r_[mt[-1, 1], st[i, :, 1]],
                 np.r_[preset_z(mt[-1, 0]), preset_z(so[i, :, 0])],
                 color=GUIDE, lw=0.95, linestyle=(0, (3.2, 2.4)), zorder=2)
    # 量测：起点帧实心，其后空心
    ax3.scatter(so[:, onset, 0], so[:, onset, 1], preset_z(so[:, onset, 0]),
                c=FIRST, s=42, edgecolors="white", linewidths=0.6, depthshade=False, zorder=7)
    later = [f for f in range(n_post) if f != onset]
    ax3.scatter(so[:, later, 0].ravel(), so[:, later, 1].ravel(),
                preset_z(so[:, later, 0]).ravel(),
                facecolors="none", edgecolors=LATER, s=20, linewidths=1.0,
                depthshade=False, zorder=6)

    # ---------------- (b) XY 俯视图 ----------------
    style_2d_axes(axp)
    bx0, bx1, by0, by1 = 16.5, 50.0, 41.5, 58.5
    for j in (onset, onset + 1, onset + 2):
        if j >= n_post:
            continue
        xy = d["clutter_post"][j]
        m = (xy[:, 0] >= bx0) & (xy[:, 0] <= bx1) & (xy[:, 1] >= by0) & (xy[:, 1] <= by1)
        axp.scatter(xy[m, 0], xy[m, 1], marker="+", s=17, c=CLUTTER, linewidths=0.55, zorder=1)
    # 原航迹：实测段 + 理论预设外推段（持续稳定跟踪，不参与起批）
    axp.plot(mt[:, 0], mt[:, 1], color=INK, lw=1.9, zorder=4)
    axp.plot(ext_xy[:, 0], ext_xy[:, 1], color=INK, lw=1.55, linestyle=(0, (5.0, 2.2)),
             zorder=4.5, alpha=0.92)
    axp.scatter(mo[:, 0], mo[:, 1], c=INK, s=19, edgecolors="white", linewidths=0.5, zorder=5)
    axp.scatter([mt[-1, 0]], [mt[-1, 1]], marker="*", s=160, c=FIRST,
                edgecolors=INK, linewidths=0.55, zorder=8)
    win_post = list(range(onset, min(onset + win_len, n_post)))
    for i in range(st.shape[0]):
        axp.plot(np.r_[mt[-1, 0], st[i, win_post, 0]], np.r_[mt[-1, 1], st[i, win_post, 1]],
                 color=GUIDE, lw=0.95, linestyle=(0, (3.2, 2.4)), zorder=2)
        axp.plot(so[i, win_post, 0], so[i, win_post, 1], color=LATER, lw=0.6,
                 linestyle=(0, (1.0, 1.6)), zorder=3)
    axp.scatter(so[:, onset, 0], so[:, onset, 1], c=FIRST, s=46, edgecolors="white",
                linewidths=0.7, zorder=7)
    axp.scatter(so[:, win_post[1:], 0].ravel(), so[:, win_post[1:], 1].ravel(),
                facecolors="none", edgecolors=LATER, s=23, linewidths=1.0, zorder=6)
    axp.set(xlim=(bx0, bx1), ylim=(by0, by1), aspect="equal",
            xlabel="X (km)", ylabel="Y (km)")
    axp.set_xticks((20, 30, 40, 50))
    axp.set_yticks((42, 46, 50, 54, 58))

    # 放大区域标记（仅标注位置，不做文字框）
    zx0, zx1, zy0, zy1 = cen0[0] - 1.25, cen0[0] + 1.25, cen0[1] - 1.3, cen0[1] + 1.3
    axp.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False,
                            edgecolor=FIRST, linewidth=0.85, linestyle=(0, (2.6, 1.8)), zorder=9))
    axp.annotate("放大区", xy=(zx0, zy1), xytext=(bx0 + 6.6, by1 - 7.9), fontsize=7.2,
                 color=FIRST, ha="left", va="bottom", zorder=10, path_effects=HALO,
                 arrowprops=dict(arrowstyle="-|>", color=FIRST, lw=0.65,
                                 shrinkA=1.0, shrinkB=1.0))

    # ---------------- (c) 起点帧放大 ----------------
    style_2d_axes(axz)
    for i in range(so.shape[0]):
        axz.add_patch(Circle((pts0[i, 0], pts0[i, 1]), gate_r, fill=False,
                             edgecolor=GATE, linewidth=0.7, linestyle=(0, (2.4, 1.8)), zorder=3))
    axz.scatter(pts0[:, 0], pts0[:, 1], c=FIRST, s=78, edgecolors="white",
                linewidths=0.9, zorder=6)
    for i in range(so.shape[0]):
        dy = -0.13 if pts0[i, 1] < cen0[1] else 0.11
        axz.text(pts0[i, 0] + 0.10, pts0[i, 1] + dy, f"$S_{i + 1}$", fontsize=7.6,
                 color="#8A2B00", ha="left", va="center", zorder=7, path_effects=HALO)
    axz.set(xlim=(zx0, zx1), ylim=(zy0, zy1), aspect="equal",
            xlabel="X (km)", ylabel="Y (km)")
    axz.set_xticks((30.0, 31.0, 32.0))
    axz.set_yticks((47.0, 48.0, 49.0))

    # ---------------- 版面文字 ----------------
    fig.suptitle("分离目标的可区分量测与航迹起批起点", y=0.976, fontsize=13.6, color=INK)
    for x, label in ((0.200, "(a) 三维视图"), (0.608, "(b) XY 俯视图"), (0.885, "(c) 起点帧放大")):
        fig.text(x, 0.845, label, ha="center", fontsize=9.6, color=INK)

    handles = [
        Line2D([], [], color=INK, lw=2.0, marker="o", markersize=4.6,
               markerfacecolor=INK, markeredgecolor="white", label="原航迹（理论预设，持续跟踪）"),
        Line2D([], [], marker="*", color="none", markerfacecolor=FIRST, markeredgecolor=INK,
               markersize=9.0, label="分离瞬间"),
        Line2D([], [], marker="o", color="none", markerfacecolor=FIRST,
               markeredgecolor="white", markersize=6.6, label="起批起点帧量测（首个可区分量测）"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=LATER, markersize=5.4, label="窗口内后续量测"),
        Line2D([], [], color=GUIDE, lw=0.95, linestyle=(0, (3.2, 2.4)), label="导引头参考轨迹"),
        Line2D([], [], marker="+", color="none", markeredgecolor=CLUTTER, markersize=6.0,
               markeredgewidth=0.8, label="背景杂波（起点帧起 3 帧）"),
    ]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.938),
                     ncol=6, frameon=True, fancybox=False, edgecolor="#262626",
                     framealpha=1.0, handlelength=1.9, columnspacing=1.25,
                     handletextpad=0.5, fontsize=7.8)
    leg.get_frame().set_linewidth(0.65)


    return fig, (ax3, axp, axz), {
        "onset_index": onset,
        "tau_onset_s": float(tau_onset),
        "gap_min_km": gap0_min,
        "sigma_m_km": sig0,
        "gate_radius_km": gate_r,
        "mean_range_km": rng0,
        "gap_per_frame_km": [float(g) for g in gaps],
        "resolution_unit_km": [float(u) for u in units],
        "stats_window": str(onset),
        "preset_vertex_x_km": PRESET_X_VERTEX,
        "preset_z_at_onset_km": float(preset_z(cen0[0])),
        "preset_tail_xy_km": ext_xy[-1].tolist(),
        "mc_pt_pf_onset": {k: [mc[k]["disp_Pt"], mc[k]["disp_Pf"]] for k, _ in order},
    }


if __name__ == "__main__":
    figure, axes, info = make_figure()
    for extension in ("pdf", "svg", "png"):
        figure.savefig(OUT.with_suffix(f".{extension}"), dpi=600, bbox_inches="tight",
                       pad_inches=0.08, facecolor="white")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    for extension in ("pdf", "svg", "png"):
        path = OUT.with_suffix(f".{extension}")
        print(f"{path}  {path.stat().st_size / 1024:.1f} KB")
    plt.close(figure)
