"""STCGR-Net 总体架构图（八栏流水线风格，中/英双版本）。

风格参照顶会 pipeline 图：8 个彩色圆角栏 + 底部阶段标尺 + 图例。
栏内的点迹、候选、特征矩阵、竞争图与分数均取自真实数据
（03_训练权重与实验结果数据/results/arch_figure_data.json，由 extract_arch_figure_data.py 生成）。

输出：05_报告最终配图/图1_STCGR-Net网络架构图/fig_arch_pipeline_{zh,en}.{png,pdf,svg}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "03_训练权重与实验结果数据" / "results" / "arch_figure_data.json").read_text(encoding="utf-8"))
OUT = ROOT / "05_报告最终配图" / "图1_STCGR-Net网络架构图"
OUT.mkdir(parents=True, exist_ok=True)
SHOW_TITLE = True

mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

FS_TITLE, FS_H, FS, FS_S, FS_T = 11.5, 6.5, 5.7, 5.1, 4.6
UNIT_PT = 7.2
LINE = "#333333"
ARROW = "#2F6DB5"
GREEN, RED = "#2E9B4F", "#D64541"
VCOL = ["#2F6DB5", "#E07B39", "#3C9A4B", "#7B4FA0", "#D9467A", "#1A9E8F"]   # 冲突簇 v1..v6
FCOL = ["#2F6DB5", "#D9467A", "#A0522D", "#8C8C2E", "#5B8FA8", "#9B6FB5"]   # 波门枚举示例
FRAME_COL = ["#2F6DB5", "#E07B39", "#3C9A4B", "#7B4FA0", "#D9467A", "#1A9E8F"]
LANG = "zh"


def L(zh, en):
    return zh if LANG == "zh" else en


# ============================================================ 基础元件
def shade(c, f):
    r, g, b = to_rgb(c)
    if f >= 0:
        return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)
    f = -f
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def norm01(a):
    a = np.asarray(a, dtype=float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-9)


def T(ax, x, y, s, fs=FS, ha="center", va="center", color="#1A1A1A", z=9, lsp=1.32, bold=False, **kw):
    lines = s.split("\n")
    lh = fs * lsp / UNIT_PT
    n = len(lines)
    y0 = {"center": y + (n - 1) / 2 * lh, "top": y - lh / 2, "bottom": y + (n - 1) * lh + lh / 2}[va]
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        extra = dict(kw)
        if "$" in line and any(ord(ch) >= 0x2E80 for ch in line):
            extra.setdefault("fontfamily", "SimSun")
        ax.text(x, y0 - k * lh, line, ha=ha, va="center", fontsize=fs, color=color, zorder=z,
                fontweight="bold" if bold else "normal", **extra)


def rbox(ax, x, y, w, h, fc, ec, lw=0.8, ls="-", r=0.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z))


def arrow(ax, pts, color=LINE, lw=0.7, ls="-", ms=5, z=4, style="-|>"):
    pts = [tuple(p) for p in pts]
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="projecting")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 ls=ls, shrinkA=0, shrinkB=0, zorder=z + 0.05))


def op(ax, xy, sym, r=0.5, fs=6.0, fc="white", ec=LINE, color="#1A1A1A", lw=0.7):
    ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=lw, zorder=7))
    ax.text(xy[0], xy[1] - 0.02, sym, ha="center", va="center", fontsize=fs, zorder=8, color=color)


def cells(ax, x, y, n, cw, ch, fc, ec, vals=None, cmap=None, z=6):
    for k in range(n):
        c = fc if vals is None else cmap(0.12 + 0.8 * vals[k])
        ax.add_patch(Rectangle((x + k * cw, y), cw, ch, fc=c, ec=ec, lw=0.35, zorder=z))


def mark(ax, x, y, ok, fs=6.2):
    ax.text(x, y, "✔" if ok else "✘", ha="center", va="center", fontsize=fs, zorder=9,
            color=GREEN if ok else RED, fontfamily="Segoe UI Symbol")


def glyph(ax, pts, x, yc, w, color, amp=3.0, hmax=0.75, ms=4.0, lw=0.8, z=6):
    """把真实 6 点候选航迹旋转至水平、横向偏差放大后绘制为小航迹图标。"""
    p = np.asarray(pts, dtype=float)
    d = p[-1] - p[0]
    a = math.atan2(d[1], d[0])
    rot = np.array([[math.cos(-a), -math.sin(-a)], [math.sin(-a), math.cos(-a)]])
    q = (p - p[0]) @ rot.T
    Ln = max(q[-1, 0], 1e-6)
    X = x + q[:, 0] / Ln * w
    Y = yc + np.clip(q[:, 1] / Ln * amp, -1, 1) * hmax
    ax.plot(X, Y, color=color, lw=lw, zorder=z)
    ax.scatter(X, Y, s=ms, facecolor="white", edgecolor=color, lw=0.6, zorder=z + 0.1)


def col_title(ax, cx, ytop, s, color="#1A1A1A"):
    T(ax, cx, ytop - 0.55, s, fs=FS_H if LANG == "zh" else 6.0, va="top", bold=True, color=color, lsp=1.22)


def vdots(ax, x, y, color="#555555"):
    for k in (-0.45, 0, 0.45):
        ax.add_patch(Circle((x, y + k), 0.09, fc=color, ec="none", zorder=6))


# ============================================================ 绘制
def draw(lang):
    global LANG
    LANG = lang
    W, H = 86.0, 48.0
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    if SHOW_TITLE:
        T(ax, W / 2, 46.2, L("STCGR-Net 总体架构", "Overall Architecture of STCGR-Net"), fs=FS_TITLE, bold=True)

    widths = [7.4, 7.8, 8.4, 27.0, 7.0, 9.0, 7.0, 6.2]
    gap = 0.72
    xs = [0.6]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    Y0, Y1 = 13.2, 43.4
    styles = [("#F2EDF9", "#9B7FC9", "-"), ("#EAF3FC", "#5B9BD5", "-"), ("#FFF8E6", "#E3B448", "-"),
              ("#FFFFFF", "#555555", (0, (4, 2.5))), ("#E8F6F8", "#4BA3B5", "-"), ("#F7F7F7", "#8A8A8A", "-"),
              ("#FCEEF2", "#D98AA5", "-"), ("#EAF6EA", "#6DB36D", "-")]
    for (x, w), (fc, ec, ls) in zip(zip(xs, widths), styles):
        rbox(ax, x, Y0, w, Y1 - Y0, fc, ec, lw=0.9, ls=ls, r=0.9, z=1)
    for k in range(7):
        ya = 28.0
        arrow(ax, [(xs[k] + widths[k] + 0.06, ya), (xs[k + 1] - 0.06, ya)], color=ARROW, lw=1.0, ms=6)

    cx = [x + w / 2 for x, w in zip(xs, widths)]
    frames = [np.asarray(f) for f in D["frames"]]
    ids = [np.asarray(i) for i in D["ids"]]
    cluster = D["cluster"]
    cen = np.concatenate([np.asarray(c["points"]) for c in cluster]).mean(0)

    # ------------------------------------------------ 1 六帧雷达量测
    x0 = xs[0]
    col_title(ax, cx[0], Y1, L("1. 六帧雷达量测", "1. Six-Frame\nRadar\nMeasurements"))
    Rx, Ry = 25_000.0, 12_000.0
    for k in range(6):
        yc = 37.4 - k * 3.25
        T(ax, x0 + 1.0, yc, f"$t_{k + 1}$", fs=7.6)
        P = frames[k]
        m = (np.abs(P[:, 0] - cen[0]) < Rx) & (np.abs(P[:, 1] - cen[1]) < Ry)
        u = x0 + 2.0 + (P[m, 0] - cen[0] + Rx) / (2 * Rx) * 4.8
        v = yc - 1.2 + (P[m, 1] - cen[1] + Ry) / (2 * Ry) * 2.4
        tgt = ids[k][m] >= 0
        ax.scatter(u[~tgt], v[~tgt], s=1.6, c=FRAME_COL[k], alpha=0.75, lw=0, zorder=5)
        ax.scatter(u[tgt], v[tgt], s=3.2, color=shade(FRAME_COL[k], -0.35), lw=0, zorder=5)
    rbox(ax, x0 + 0.6, 14.2, widths[0] - 1.2, 3.6, "#FFFFFF", "#9B7FC9", lw=0.6, r=0.4, z=3)
    T(ax, cx[0], 16.0, L("$\\lambda=250$ 泊松杂波\n25 个目标", "Poisson clutter\n$\\lambda=250$, 25 targets"), fs=FS_T)

    # ------------------------------------------------ 2 候选构建（真实波门枚举扇形）
    x0 = xs[1]
    col_title(ax, cx[1], Y1, L("2. 候选构建\n（波门枚举）", "2. Candidate\nConstruction\n(Enumeration)"))
    fan = D["fan"]
    picks = [fan[i] for i in (0, 1, 2, 3, 4, 6)]
    seed_y = 29.5
    for k, yy in enumerate(np.linspace(35.8, 21.4, 9)):
        ax.add_patch(Circle((x0 + 0.95, yy), 0.22, fc="#9AA3AE", ec="none", zorder=5))
    ax.add_patch(Circle((x0 + 0.95, seed_y), 0.32, fc=VCOL[0], ec="#123A6B", lw=0.5, zorder=6))
    ys_ = np.linspace(36.0, 22.6, 6)
    for k, (c, yy) in enumerate(zip(picks, ys_)):
        arrow(ax, [(x0 + 1.3, seed_y), (x0 + 2.75, yy)], color="#555555", lw=0.5, ms=3.5)
        glyph(ax, c["points"], x0 + 2.95, yy, 4.2, FCOL[k], ms=3.2, lw=0.75)
    vdots(ax, cx[1] + 1.0, 21.0)
    T(ax, cx[1], 19.6, L(f"单个种子点 → {len(fan)} 条", f"one seed → {len(fan)} cand."), fs=FS_T)
    rbox(ax, x0 + 0.5, 14.2, widths[1] - 1.0, 4.4, "#FFFFFF", "#5B9BD5", lw=0.6, r=0.4, z=3)
    T(ax, cx[1], 16.4, L("空间邻域 + 运动可行性\n$v_{\\max},\\,a_{\\max},\\,\\omega_{\\max}$\n全场景共 670 条",
                         "spatial neighborhood\n+ motion feasibility\n670 cand. / scene"), fs=FS_T)

    # ------------------------------------------------ 3 候选航迹表示（真实 6×11 特征矩阵）
    x0 = xs[2]
    col_title(ax, cx[2], Y1, L("3. 候选航迹表示", "3. Candidate\nTrajectory\nRepresentation"))
    T(ax, cx[2] + 0.3, 38.2, L("特征矩阵（6×11）", "Feature Matrix (6×11)"), fs=FS_S)
    Xm = norm01(np.asarray(D["rep_activations"]["X"]))
    cm = LinearSegmentedColormap.from_list("ylb", ["#FFFBEF", "#F6D58A", "#E3A23B"])
    gx, gy, cw, ch = x0 + 1.75, 30.6, 0.56, 1.05
    for r in range(6):
        T(ax, x0 + 1.05, gy + (5 - r) * ch + ch / 2, f"$t_{r + 1}$", fs=6.2)
        for c in range(11):
            ax.add_patch(Rectangle((gx + c * cw, gy + (5 - r) * ch), cw, ch, fc=cm(Xm[r, c]), ec="#8C7A4E",
                                   lw=0.3, zorder=5))
    for c in (0, 5, 10):
        T(ax, gx + c * cw + cw / 2, gy - 0.5, str(c + 1), fs=FS_T)
    rbox(ax, x0 + 0.5, 14.2, widths[2] - 1.0, 14.8, "#FFFFFF", "#E3B448", lw=0.6, r=0.4, z=3)
    feat = L("特征（11 维）：\n· 位置 $x,\\,y$\n· 时间 $t$\n· 速度 $v$\n· 加速度 $a$\n· 曲率 $\\kappa,\\,\\dot{\\kappa}$\n"
             "· 航向 $\\theta,\\,\\dot{\\theta}$\n· 转向角 $\\Delta\\theta$\n· 点间距 $\\Delta\\rho$\n全局最小-最大归一化",
             "Features (11 dims):\n• position $x,\\,y$\n• time $t$\n• speed $v$\n• acceleration $a$\n"
             "• curvature $\\kappa,\\,\\dot{\\kappa}$\n• heading $\\theta,\\,\\dot{\\theta}$\n• yaw $\\Delta\\theta$\n"
             "• spacing $\\Delta\\rho$\nglobal min-max norm.")
    T(ax, x0 + 1.0, 28.3, feat, fs=FS_S, ha="left", va="top", lsp=1.48)

    # ------------------------------------------------ 4 候选级时空判别（TTGN）
    x0 = xs[3]
    col_title(ax, cx[3], Y1, L("4. 候选级时空判别（TTGN）", "4. Candidate-level Spatiotemporal Discrimination (TTGN)"))
    # 4a 输入序列
    rbox(ax, x0 + 0.5, 21.4, 3.9, 11.6, "#F2EDF9", "#9B7FC9", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 2.45, 31.6, L("输入特征序列\n$X_i\\ (6\\times11)$", "Input Feature\nSequence $X_i$\n(6×11)"), fs=FS_T)
    for k in range(6):
        yy = 28.6 - k * 1.15
        T(ax, x0 + 1.0, yy + 0.3, f"$t_{k + 1}$", fs=5.2)
        cells(ax, x0 + 1.45, yy, 4, 0.55, 0.6, "#D9CCF0", "#7B5FB0")
    arrow(ax, [(x0 + 4.4, 27.2), (x0 + 5.0, 27.2)], lw=0.7)
    # 4b TCN 主干
    rbox(ax, x0 + 5.0, 20.4, 5.6, 12.6, "#EAF3FC", "#5B9BD5", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 7.8, 31.6, L("TCN 主干\n（残差因果卷积 ×3）", "TCN Backbone\n(Residual Causal\nConv ×3)"), fs=FS_T)
    for k in range(4):
        bx = x0 + 5.7 + k * 0.95
        col = shade("#3D7DD8", 0.15 * k)
        ax.add_patch(Polygon([(bx, 22.8), (bx + 0.5, 22.8), (bx + 1.1, 24.0), (bx + 1.1, 29.4), (bx + 0.6, 29.4),
                              (bx, 28.2)], closed=True, fc=col, ec=shade(col, -0.4), lw=0.5, zorder=5))
    T(ax, x0 + 9.75, 26.0, "…", fs=7)
    ax.add_patch(FancyArrowPatch((x0 + 5.8, 22.2), (x0 + 9.6, 22.2), arrowstyle="-|>", mutation_scale=4, lw=0.5,
                                 color="#3D5A80", connectionstyle="arc3,rad=0.35", zorder=6))
    T(ax, x0 + 7.8, 20.95, L("残差连接", "Residual Connection"), fs=4.4)
    # 分叉
    sx = x0 + 11.1
    ax.plot([x0 + 10.6, sx], [26.6, 26.6], color=ARROW, lw=0.8, zorder=4)
    ax.add_patch(Circle((sx, 26.6), 0.16, fc=ARROW, ec=ARROW, zorder=6))
    arrow(ax, [(sx, 26.6), (sx, 35.8), (x0 + 11.8, 35.8)], color=ARROW, lw=0.8)
    arrow(ax, [(sx, 26.6), (sx, 18.2), (x0 + 11.8, 18.2)], color=ARROW, lw=0.8)
    # 4c 通道注意力分支
    rbox(ax, x0 + 11.8, 32.6, 6.4, 7.0, "#FFF1E0", "#E39B4B", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 15.0, 38.7, L("通道注意力分支", "Channel Attention\nBranch"), fs=FS_T, bold=True)
    H = np.asarray(D["rep_activations"]["H"])
    cmo = LinearSegmentedColormap.from_list("o", ["#FFF4E5", "#F0A04B", "#B5651D"])
    cells(ax, x0 + 12.3, 35.6, 6, 0.55, 0.6, None, "#B5651D", norm01([b.mean() for b in np.array_split(H.mean(0), 6)]), cmo)
    cells(ax, x0 + 12.3, 34.0, 6, 0.55, 0.6, None, "#B5651D", norm01([b.mean() for b in np.array_split(H.max(0), 6)]), cmo)
    T(ax, x0 + 13.95, 33.3, "Avg / Max", fs=4.4)
    op(ax, (x0 + 17.1, 35.2), "$\\sigma$", r=0.5, fs=6)
    arrow(ax, [(x0 + 15.65, 35.9), (x0 + 16.6, 35.4)], lw=0.5, ms=3.5)
    arrow(ax, [(x0 + 15.65, 34.3), (x0 + 16.6, 35.0)], lw=0.5, ms=3.5)
    # 4d Transformer 分支
    rbox(ax, x0 + 11.8, 13.8, 6.4, 8.6, "#FCEAF1", "#D98AA5", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 15.0, 21.4, L("轻量跨帧\nTransformer 分支", "Cross-frame\nTransformer Branch"), fs=FS_T, bold=True)
    top_y, bot_y = 18.3, 15.6
    cells(ax, x0 + 12.35, top_y, 6, 0.88, 0.62, "#F4B6CC", "#C25B85")
    cells(ax, x0 + 12.35, bot_y, 6, 0.88, 0.62, "#F4B6CC", "#C25B85")
    A = np.asarray(D["rep_activations"]["A"])
    for i in range(6):
        for j in range(6):
            if A[i, j] > 0.1:
                ax.plot([x0 + 12.35 + 0.88 * j + 0.44, x0 + 12.35 + 0.88 * i + 0.44], [bot_y + 0.62, top_y],
                        color="#8C3A5E", lw=0.25 + 1.2 * A[i, j], alpha=0.55, zorder=5)
    T(ax, x0 + 15.0, 14.75, L("自注意力（Softmax，真实权重）", "Self-Attention (Softmax)"), fs=4.4)
    # 4e 门控融合
    rbox(ax, x0 + 19.0, 21.6, 3.3, 9.6, "#EAF6EA", "#6DB36D", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 20.65, 30.3, L("门控融合", "Gated\nFusion"), fs=FS_T, bold=True)
    op(ax, (x0 + 20.65, 27.6), "$\\sigma$", r=0.55, fs=6)
    op(ax, (x0 + 20.65, 24.4), "$\\otimes$", r=0.55, fs=6.5)
    arrow(ax, [(x0 + 20.65, 27.05), (x0 + 20.65, 24.95)], lw=0.55, ms=3.5)
    T(ax, x0 + 21.25, 26.0, "$G$", fs=4.8, ha="left")
    T(ax, x0 + 20.65, 22.75, "$G\\odot H_c$\n$+(1-G)\\odot H_t$", fs=4.0)
    arrow(ax, [(x0 + 17.6, 35.2), (x0 + 20.0, 35.2), (x0 + 20.0, 31.2)], color=ARROW, lw=0.8)
    arrow(ax, [(x0 + 18.2, 18.2), (x0 + 20.0, 18.2), (x0 + 20.0, 21.6)], color=ARROW, lw=0.8)
    T(ax, x0 + 18.9, 35.75, "$H_c$", fs=5.2)
    T(ax, x0 + 18.9, 18.75, "$H_t$", fs=5.2)
    # 4f 分类器
    arrow(ax, [(x0 + 22.3, 26.4), (x0 + 23.2, 26.4)], color=ARROW, lw=0.8)
    T(ax, x0 + 24.9, 22.95, L("Mean‖Max池化", "Mean‖Max"), fs=3.9)
    rbox(ax, x0 + 23.2, 22.4, 3.4, 8.2, "#F2EDF9", "#9B7FC9", lw=0.6, r=0.4, z=3)
    T(ax, x0 + 24.9, 29.6, L("分类器\n(MLP)", "Classifier\n(MLP)"), fs=FS_T, bold=True)
    layers = [np.linspace(24.2, 27.8, 4), np.linspace(24.7, 27.3, 3), [26.0]]
    lx = [x0 + 23.8, x0 + 24.9, x0 + 26.0]
    for a in range(2):
        for y1 in layers[a]:
            for y2 in layers[a + 1]:
                ax.plot([lx[a], lx[a + 1]], [y1, y2], color="#7B5FB0", lw=0.3, zorder=5)
    for a in range(3):
        for yy in layers[a]:
            ax.add_patch(Circle((lx[a], yy), 0.22, fc="white", ec="#7B5FB0", lw=0.5, zorder=6))
    arrow(ax, [(x0 + 24.9, 22.4), (x0 + 24.9, 20.3)], color=ARROW, lw=0.8)
    ax.add_patch(Circle((x0 + 24.9, 19.3), 1.0, fc="#DCE8F7", ec=ARROW, lw=0.9, zorder=6))
    T(ax, x0 + 24.9, 19.3, "$s_i$", fs=7.5, bold=True, color="#123A6B")
    T(ax, x0 + 24.9, 16.9, L("候选真实度\n得分 $s_i$", "Authenticity\nScore $s_i$"), fs=FS_T)

    # ------------------------------------------------ 5 高置信度候选筛选
    x0 = xs[4]
    col_title(ax, cx[4], Y1, L("5. 高置信度\n候选筛选", "5. High-\nconfidence\nSelection"))
    rows = [(c["points"], VCOL[k], c["s"], True) for k, c in enumerate(cluster)]
    rows += [(c["points"], "#B8BEC6", c["s"], False) for c in D["fan"][2:5]]
    for k, (pts, col, s, ok) in enumerate(rows):
        yy = 37.2 - k * 1.85 - (0.9 if k >= 6 else 0)
        glyph(ax, pts, x0 + 0.5, yy, 3.6, col, ms=3.0, lw=0.75)
        if ok:
            mark(ax, x0 + 4.75, yy, True, fs=5.6)
        T(ax, x0 + 5.85, yy, f"{s:.2f}", fs=4.4, color=("#1A1A1A" if ok else "#8C8C8C"))
    vdots(ax, cx[4] - 0.6, 26.7)
    rbox(ax, x0 + 0.5, 14.2, widths[4] - 1.0, 4.0, "#FFFFFF", "#4BA3B5", lw=0.6, r=0.4, z=3)
    T(ax, cx[4], 16.2, L(f"保留 $s_i\\geq\\tau_1$\n{D['n_candidates']} → {D['n_kept']} 条",
                         f"retain $s_i\\geq\\tau_1$\n{D['n_candidates']} → {D['n_kept']} cand."), fs=FS_T)

    # ------------------------------------------------ 6 GATv2 候选竞争图
    x0 = xs[5]
    col_title(ax, cx[5], Y1, L("6. GATv2\n候选竞争图", "6. GATv2 Candidate\nCompetition Graph"))
    rbox(ax, x0 + 0.5, 28.4, widths[5] - 1.0, 9.6, "#FFFFFF", "#8A8A8A", lw=0.6, r=0.4, z=3)
    T(ax, cx[5], 37.3, L("候选竞争图（真实）", "Competition Graph"), fs=FS_T, bold=True)
    npos = [(x0 + 2.0, 34.6), (x0 + 7.0, 34.6), (x0 + 1.7, 31.2), (x0 + 3.6, 29.4), (x0 + 5.6, 29.4), (x0 + 7.3, 31.2)]
    cl_nodes = [c["node"] for c in cluster]
    pairs = set()
    for e in D["cluster_edges"]:
        if e["src"] in cl_nodes and e["dst"] in cl_nodes:
            a, b = cl_nodes.index(e["src"]), cl_nodes.index(e["dst"])
            pairs.add((min(a, b), max(a, b), e["features"][0] > 0.5))
    for a, b, hard in sorted(pairs):
        (x1, y1), (x2, y2) = npos[a], npos[b]
        ax.plot([x1, x2], [y1, y2], color=(RED if hard else "#8C8C8C"), lw=0.55 if hard else 0.6,
                ls="-" if hard else (0, (2.5, 1.5)), alpha=0.8, zorder=5)
    # 簇外的软邻域
    ax.plot([x0 + 7.0, x0 + 8.0], [34.6, 36.2], color="#8C8C8C", lw=0.6, ls=(0, (2.5, 1.5)), zorder=5)
    ax.add_patch(Circle((x0 + 8.0, 36.2), 0.32, fc="#E6E6E6", ec="#8C8C8C", lw=0.5, zorder=6))
    for k, p in enumerate(npos):
        ax.add_patch(Circle(p, 0.55, fc=shade(VCOL[k], 0.55), ec=VCOL[k], lw=0.8, zorder=6))
        T(ax, p[0], p[1], f"$v_{k + 1}$", fs=4.6)
    arrow(ax, [(cx[5], 28.4), (cx[5], 27.1)], color=ARROW, lw=0.8)
    rbox(ax, x0 + 0.9, 23.2, widths[5] - 1.8, 3.9, "#3D7DD8", "#1F4E8C", lw=0.7, r=0.4, z=3)
    T(ax, cx[5], 25.15, L("边感知 GATv2\n上下文重评分（2 层）", "Edge-aware GATv2\nContext Re-scoring"), fs=FS_T,
      color="white", bold=True)
    for k, c in enumerate(cluster):
        px = x0 + 1.3 + k * 1.28
        arrow(ax, [(cx[5], 23.2), (px, 21.4)], lw=0.45, ms=3)
        ax.add_patch(Circle((px, 20.85), 0.5, fc=shade(VCOL[k], 0.55), ec=VCOL[k], lw=0.8, zorder=6))
        T(ax, px, 19.75, f"{c['shat']:.2f}", fs=4.2)
    T(ax, cx[5], 18.75, L("上下文感知得分 $\\hat{s}_i$", "Context-aware Score $\\hat{s}_i$"), fs=FS_T)
    rbox(ax, x0 + 0.5, 13.9, widths[5] - 1.0, 4.1, "#FFFFFF", "#8A8A8A", lw=0.6, r=0.4, z=3)
    ax.plot([x0 + 0.9, x0 + 2.1], [17.0, 17.0], color=RED, lw=0.8, zorder=5)
    T(ax, x0 + 2.3, 17.0, L("共享量测（硬冲突边）", "shared measurements"), fs=4.4, ha="left")
    ax.plot([x0 + 0.9, x0 + 2.1], [15.95, 15.95], color="#8C8C8C", lw=0.7, ls=(0, (2.5, 1.5)), zorder=5)
    T(ax, x0 + 2.3, 15.95, L("时空邻近（$k\\!=\\!6$）", "spatial proximity ($k$=6)"), fs=4.4, ha="left")
    T(ax, x0 + 0.9, 14.85, L("边特征 $e_{ij}\\in\\mathbb{R}^{8}$，节点 $h_i\\in\\mathbb{R}^{16}$",
                            "$e_{ij}\\in\\mathbb{R}^{8}$, $h_i\\in\\mathbb{R}^{16}$"), fs=4.2,
      ha="left", color="#555555")

    # ------------------------------------------------ 7 冲突消解与航迹选择
    x0 = xs[6]
    col_title(ax, cx[6], Y1, L("7. 冲突消解\n与航迹选择", "7. Conflict\nResolution &\nTrack Selection"))
    for k, c in enumerate(cluster):
        yy = 37.2 - k * 2.2
        glyph(ax, c["points"], x0 + 0.5, yy, 3.6, VCOL[k], ms=3.0, lw=0.75)
        mark(ax, x0 + 4.75, yy, c["selected"], fs=5.6)
        T(ax, x0 + 5.85, yy, f"{c['shat']:.2f}", fs=4.4)
    vdots(ax, cx[6] - 0.6, 23.0)
    rbox(ax, x0 + 0.5, 14.2, widths[6] - 1.0, 5.0, "#FFFFFF", "#D98AA5", lw=0.6, r=0.4, z=3)
    T(ax, cx[6], 16.7, L("量测不共享约束\n$Z_i\\cap Z_j=\\varnothing$\n$\\hat{s}_i\\geq\\tau_2$ 贪心读出",
                         "non-shared\nmeasurement\nconstraint, $\\hat{s}_i\\geq\\tau_2$"), fs=FS_T)

    # ------------------------------------------------ 8 起始航迹
    x0 = xs[7]
    col_title(ax, cx[7], Y1, L("8. 起始航迹", "8. Initialized\nTracks"))
    sel = [np.asarray(t) for t in D["selected_tracks"]]
    v1, v2 = np.asarray(cluster[0]["points"]), np.asarray(cluster[1]["points"])
    order = sorted(range(len(sel)), key=lambda i: (np.abs(sel[i] - v1).sum() > 1, np.abs(sel[i] - v2).sum() > 1))
    ocol = [VCOL[0], VCOL[1], "#5B6B7F", "#2E8B57", "#9B6FB5", "#A0522D"]
    for k, i in enumerate(order[:6]):
        glyph(ax, sel[i], x0 + 0.8, 37.0 - k * 2.4, 4.4, ocol[k], ms=3.0, lw=0.8)
    vdots(ax, cx[7], 22.0)
    rbox(ax, x0 + 0.5, 14.2, widths[7] - 1.0, 4.0, "#FFFFFF", "#6DB36D", lw=0.6, r=0.4, z=3)
    T(ax, cx[7], 16.2, L(f"{D['n_tp']} 条起始航迹\n0 条虚警", f"{D['n_tp']} tracks\n0 false"), fs=FS_T)

    # ------------------------------------------------ 阶段标尺
    groups = [((0,), L("输入\n（量测）", "Input\n(Measurements)")),
              ((1,), L("候选构建\n（枚举）", "Candidate Construction\n(Enumeration)")),
              ((2, 3), L("阶段Ⅰ：时空候选判别\n（逐候选打分）", "Stage I: Spatiotemporal Candidate Discrimination\n(Per-candidate Scoring)")),
              ((4,), L("筛选", "Filtering")),
              ((5,), L("阶段Ⅱ：基于图的上下文重评分\n（候选竞争）", "Stage II: Graph-based Context Re-scoring\n(Candidate Competition)")),
              ((6,), L("选择", "Selection")),
              ((7,), L("输出\n（航迹）", "Output\n(Tracks)"))]
    for cols, text in groups:
        a = xs[cols[0]] + 0.3
        b = xs[cols[-1]] + widths[cols[-1]] - 0.3
        ax.add_patch(FancyArrowPatch((a, 11.9), (b, 11.9), arrowstyle="<|-|>", mutation_scale=4.5, lw=0.8,
                                     color=ARROW, ls=(0, (2.0, 1.6)), shrinkA=0, shrinkB=0, zorder=4))
        T(ax, (a + b) / 2, 10.3, text, fs=FS_S, va="center")

    # ------------------------------------------------ 图例
    rbox(ax, 0.6, 0.8, W - 1.2, 6.6, "#F7F7F7", "#8A8A8A", lw=0.7, r=0.7, z=1)
    ly = 4.1
    items = [("$\\oplus$", L("逐元素相加", "Element-wise Sum"), L("（融合）", "(Fusion)")),
             ("$\\otimes$", L("逐元素相乘", "Element-wise Product"), L("（门控）", "(Gating)")),
             ("$\\sigma$", "Sigmoid", L("（门控）", "(Gate)")),
             ("S", "Softmax", L("（注意力权重）", "(Attention Weights)"))]
    x = 3.0
    for sym, t1, t2 in items:
        op(ax, (x, ly), sym, r=0.85, fs=8)
        T(ax, x + 1.3, ly + 0.55, t1, fs=FS, ha="left", bold=True)
        T(ax, x + 1.3, ly - 0.75, t2, fs=FS_S, ha="left")
        x += 13.0
    cells(ax, x - 1.0, ly - 0.45, 5, 0.75, 0.9, "#D9CCF0", "#7B5FB0")
    T(ax, x + 3.2, ly + 0.55, L("时序特征", "Temporal Feature"), fs=FS, ha="left", bold=True)
    T(ax, x + 3.2, ly - 0.75, L("（逐帧）", "(Per Frame)"), fs=FS_S, ha="left")
    bx = 66.4
    rbox(ax, bx, 1.6, 18.4, 5.0, "#FFFFFF", "#8A8A8A", lw=0.6, ls=(0, (3, 2)), r=0.5, z=2)
    for k in range(4):
        ax.add_patch(Circle((bx + 1.2 + k * 1.15, ly), 0.45, fc=shade(VCOL[k], 0.5), ec=VCOL[k], lw=0.7, zorder=4))
    T(ax, bx + 6.0, ly + 0.55, L("节点：候选航迹", "Node: Candidate Trajectory"), fs=FS_S, ha="left")
    T(ax, bx + 6.0, ly - 0.75, L("边：竞争关系", "Edge: Competition Relation"), fs=FS_S, ha="left")

    name = f"fig_arch_pipeline_{lang}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


if __name__ == "__main__":
    for lang in ("zh", "en"):
        draw(lang)
