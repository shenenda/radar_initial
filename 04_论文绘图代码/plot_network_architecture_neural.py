"""顶会风格 STCGR-Net 总体网络架构图（3D 张量 + 真实点迹/航迹 + 真实中间激活）。

数据来源：03_训练权重与实验结果数据/results/arch_figure_data.json（由 extract_arch_figure_data.py 生成）
  - 六帧点迹 / 起始航迹：scene 54161（λ=250）的真实量测与 STCGR-Net 输出
  - X_i、H_i、H_c、H_t、H_f、注意力矩阵 A、通道权重 q_c：目标 6 真候选在已训练 TTGN 上的真实前向激活
  - 冲突簇与 ŝ_i：目标 6/14 交叉处的真实候选、TTGN 分数 s_i 与 GATv2 重评分 ŝ_i
输出：05_报告最终配图/图1_STCGR-Net网络架构图/fig_arch_neural.{png,pdf,svg}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "03_训练权重与实验结果数据" / "results" / "arch_figure_data.json").read_text(encoding="utf-8"))
OUT = ROOT / "05_报告最终配图" / "图1_STCGR-Net网络架构图"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

FS, FS_S, FS_T = 7.0, 6.0, 5.4
UNIT_PT = 7.2
LINE = "#2B2B2B"
BLUE, TCN, GREEN, PURPLE, TEAL = "#2F6DB5", "#3D7DD8", "#2E8B57", "#6A4FB3", "#1A9E8F"
ORANGE, RED, GRAY, YEL = "#E07B39", "#D64541", "#8C8C8C", "#F6C445"
T6, T14 = "#1F5FA8", "#13A085"
DX, DY = 0.62, 0.48   # 3D 斜投影：每单位深度的 (dx, dy)


# ============================================================ 基础绘图元件
def shade(c, f):
    r, g, b = to_rgb(c)
    if f >= 0:
        return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)
    f = -f
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def cmap_of(name, lo=0.12, hi=0.92):
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(name + "_t", base(np.linspace(lo, hi, 256)))


def norm01(a):
    a = np.asarray(a, dtype=float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-9)


def has_cjk(s):
    return any(ord(ch) >= 0x2E80 for ch in s)


def T(ax, x, y, s, fs=FS, ha="center", va="center", color="#111111", z=8, lsp=1.3, bold=False, **kw):
    lines = s.split("\n")
    lh = fs * lsp / UNIT_PT
    n = len(lines)
    y0 = {"center": y + (n - 1) / 2 * lh, "top": y - lh / 2, "bottom": y + (n - 1) * lh + lh / 2}[va]
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        extra = dict(kw)
        if "$" in line and has_cjk(line):
            extra.setdefault("fontfamily", "SimSun")
        ax.text(x, y0 - k * lh, line, ha=ha, va="center", fontsize=fs, color=color, zorder=z,
                fontweight="bold" if bold else "normal", **extra)


def arrow(ax, pts, color=LINE, lw=0.8, ls="-", head=True, ms=6, z=2.6):
    pts = [tuple(p) for p in pts]
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="projecting", zorder=z)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=ms,
                                 lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=z + 0.05))


def curved(ax, p1, p2, rad=-0.6, color=LINE, lw=0.7, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=5, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def dot(ax, xy, color=LINE, r=0.18):
    ax.add_patch(Circle(xy, r, fc=color, ec=color, zorder=6))


def op(ax, xy, sym, r=0.62, fc="white", ec=LINE, fs=7.5, color="#111111"):
    ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=0.75, zorder=6))
    ax.text(xy[0], xy[1] - 0.03, sym, ha="center", va="center", fontsize=fs, zorder=7, color=color)


def rbox(ax, x, y, w, h, fc, ec, lw=0.8, ls="-", r=0.5, z=1, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z, alpha=alpha))


def kbox(ax, x, y, w, h, text, fc, tc="white", fs=FS_T, rot=0, ec=None, z=5, bold=False):
    """小功能块（Conv1D / Linear / Softmax 等），可旋转文字。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc=fc,
                                ec=ec or shade(fc, -0.35), lw=0.7, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, rotation=rot, color=tc,
            zorder=z + 1, fontweight="bold" if bold else "normal")


def cuboid(ax, x, y, w, h, d, color, img=None, cmap=None, ncol=0, nrow=0, z=4, lw=0.55):
    """3D 张量块：正面可贴真实激活热图；返回 (入口点, 出口点)。"""
    dx, dy = d * DX, d * DY
    ec = shade(color, -0.45)
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
                         closed=True, fc=shade(color, 0.35), ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=shade(color, -0.12), ec=ec, lw=lw, zorder=z))
    if img is not None:
        ax.imshow(img, extent=(x, x + w, y, y + h), cmap=cmap, vmin=0, vmax=1, aspect="auto",
                  interpolation="nearest", zorder=z + 0.1, origin="upper")
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=lw, zorder=z + 0.2))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=ec, lw=lw, zorder=z + 0.1))
    for k in range(1, ncol):
        xk = x + w * k / ncol
        ax.plot([xk, xk + dx], [y + h, y + h + dy], color=ec, lw=0.35, zorder=z + 0.3)
        if img is None:
            ax.plot([xk, xk], [y, y + h], color=shade(color, 0.5), lw=0.35, zorder=z + 0.3)
    for k in range(1, nrow):
        yk = y + h * k / nrow
        ax.plot([x + w, x + w + dx], [yk, yk + dy], color=ec, lw=0.3, zorder=z + 0.3)
        if img is None:
            ax.plot([x, x + w], [yk, yk], color=shade(color, 0.5), lw=0.35, zorder=z + 0.3)
    return (x, y + h / 2), (x + w + dx / 2, y + h / 2 + dy / 2)


def strip(ax, x, y, vals, cw, ch, cmap, vertical=False, z=5, ec="#555555"):
    """嵌入/权重向量条：(x, y) 为左下角。"""
    vals = norm01(vals)
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    for k, v in enumerate(vals):
        if vertical:
            rx, ry = x, y + (len(vals) - 1 - k) * ch
        else:
            rx, ry = x + k * cw, y
        ax.add_patch(Rectangle((rx, ry), cw, ch, fc=cm(0.15 + 0.8 * v), ec=ec, lw=0.35, zorder=z))
    return (len(vals) * (ch if vertical else cw))


def bins(v, n=8):
    v = np.asarray(v, dtype=float)
    return v.reshape(n, -1).mean(1)


def trapezoid(ax, x0, x1, yc, h0, h1, color, text="", z=5, rot=90, fs=FS_T):
    ax.add_patch(Polygon([(x0, yc - h0), (x1, yc - h1), (x1, yc + h1), (x0, yc + h0)], closed=True,
                         fc=color, ec=shade(color, -0.4), lw=0.7, zorder=z))
    if text:
        ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", rotation=rot, fontsize=fs,
                color="white", fontweight="bold", zorder=z + 1)


def plane(ax, o, e1, e2, fc="#F4F6FA", ec="#7A8699", lw=0.55, z=2, alpha=1.0):
    o, e1, e2 = map(np.asarray, (o, e1, e2))
    ax.add_patch(Polygon([o, o + e1, o + e1 + e2, o + e2], closed=True, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))
    return lambda u, v: o + np.asarray(u)[..., None] * e1 + np.asarray(v)[..., None] * e2


# ============================================================ 数据准备
frames = [np.asarray(f) for f in DATA["frames"]]
ids = [np.asarray(i) for i in DATA["ids"]]
act = DATA["rep_activations"]
rep_pts = np.asarray(act["points"])
cluster = DATA["cluster"]
cl_nodes = [c["node"] for c in cluster]

# 局部窗口：以交叉目标 6/14 的候选为中心
c_pts = np.concatenate([np.asarray(c["points"]) for c in cluster])
CEN = c_pts.mean(0)
R = 10_000.0
R_OUT = 24_000.0


def to_uv(p, r=None):
    r = R if r is None else r
    p = np.asarray(p, dtype=float)
    return (p[..., 0] - CEN[0]) / (2 * r) + 0.5, (p[..., 1] - CEN[1]) / (2 * r) + 0.5


def in_win(p, m=0.0, r=None):
    u, v = to_uv(p, r)
    return (u >= m) & (u <= 1 - m) & (v >= m) & (v <= 1 - m)


def draw_frame_stack(ax, x0, ytop, e1, e2, gap, tracks, labels=True, pt_s=1.2, tlabel_fs=FS_T, r=None, ms=7):
    """六帧点迹堆叠平面：tracks = [(points(6,2), color, ls, lw)]。"""
    maps = []
    for k in range(6):
        maps.append(plane(ax, (x0, ytop - k * gap), e1, e2, z=2 + 0.01 * k))
    for k in range(6):
        P = frames[k]
        m = in_win(P, 0.02, r)
        u, v = to_uv(P[m], r)
        xy = maps[k](u, v)
        clutter = ids[k][m] < 0
        ax.scatter(xy[clutter, 0], xy[clutter, 1], s=pt_s, c="#9AA3AE", lw=0, zorder=3)
        ax.scatter(xy[~clutter, 0], xy[~clutter, 1], s=pt_s * 1.6, c="#3E4A59", lw=0, zorder=3)
        if labels:
            T(ax, x0 - 0.55, ytop - k * gap + e2[1] / 2, f"$t_{k + 1}$", fs=tlabel_fs)
    for pts, color, ls, lw in tracks:
        pts = np.asarray(pts)
        u, v = to_uv(pts, r)
        xy = np.array([maps[k](u[k], v[k]) for k in range(6)])
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, ls=ls, zorder=4)
        ax.scatter(xy[:, 0], xy[:, 1], s=ms, facecolor="white", edgecolor=color, lw=0.7 if ms > 4 else 0.5, zorder=5)
    return maps


# ============================================================ 主图
W, H = 90, 66
fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def stage_title(x, y, s, color):
    ax.add_patch(Rectangle((x, y - 0.75), 0.55, 1.5, fc=color, ec="none", zorder=8))
    T(ax, x + 1.0, y, s, fs=7.6, ha="left", bold=True, color="#1B2A41")


# ---------------------------------------------------------------- 阶段一
rbox(ax, 0.5, 34.0, 89.0, 31.5, "#F7F9FC", "#B5BFCC", lw=0.8, ls=(0, (4, 2.5)), r=0.9, z=0)
stage_title(1.3, 64.5, "阶段Ⅰ：候选级时空特征判别网络（TTGN）", BLUE)

# 六帧点迹 + 运动波门枚举
draw_frame_stack(ax, 2.4, 58.4, (8.4, 0.0), (2.3, 1.6), 3.55,
                 [(rep_pts, T6, "-", 1.0)])
T(ax, 7.7, 38.3, "六帧点迹 · 运动波门枚举", fs=FS_S, bold=True)
T(ax, 7.7, 36.6, "$v_{\\max},\\ a_{\\max},\\ \\omega_{\\max}$ → 670 条候选", fs=FS_T)
arrow(ax, [(13.6, 49.0), (15.4, 49.0)])

# X_i
X = norm01(np.asarray(act["X"])).T            # (11, 6)
pin, pout = cuboid(ax, 15.6, 46.0, 2.2, 6.0, 1.2, "#F2A93B", img=X, cmap=cmap_of("YlOrBr"), ncol=6)
T(ax, 17.1, 53.6, "$X_i\\ (6\\times11)$", fs=FS_S, color="#B5651D", bold=True)
T(ax, 17.0, 44.6, "11 维通道", fs=FS_T, bold=True)
T(ax, 17.0, 42.6, "$x,y,t,v,a,$\n$\\kappa,\\dot{\\kappa},\\theta,\\dot{\\theta},$\n$\\Delta\\theta,\\Delta\\rho$", fs=FS_T, va="top")
arrow(ax, [pout, (19.6, pout[1])])

# FC
trapezoid(ax, 19.6, 22.2, 49.0, 2.0, 4.5, "#8E9AAB", "FC", rot=0, fs=FS_S)
T(ax, 20.9, 43.9, "11→64", fs=FS_T)
arrow(ax, [(22.2, 49.0), (23.2, 49.0)])

# Res-TCN ×3
xs = [23.2, 25.6, 28.0]
for k, xk in enumerate(xs):
    _, o = cuboid(ax, xk, 44.0, 1.3, 10.0, 1.3, TCN, nrow=8, ncol=0)
    curved(ax, (xk - 0.25, 54.9), (xk + 1.3 + 0.95, 54.9 + 0.5), rad=-0.75, lw=0.6)
    if k < 2:
        arrow(ax, [o, (xs[k + 1], o[1])], lw=0.7)
T(ax, 26.4, 57.6, "Res-TCN ×3", fs=FS_S, color=TCN, bold=True)

# H_i
Himg = norm01(np.asarray(act["H"])).T          # (64, 6)
arrow(ax, [(28.0 + 1.3 + 0.4, 49.3), (30.8, 49.3)])
hin, hout = cuboid(ax, 30.8, 43.0, 2.4, 12.0, 1.5, "#4A90D9", img=Himg, cmap=cmap_of("Blues"), ncol=6)
T(ax, 32.5, 56.6, "$H_i\\ (6\\times64)$", fs=FS_S, color=BLUE, bold=True)

# 残差 TCN 块结构插图
rbox(ax, 21.0, 34.6, 15.6, 7.6, "#FFFFFF", "#7A8699", lw=0.7, ls=(0, (3, 2)), r=0.5, z=1)
T(ax, 21.6, 41.5, "残差 TCN 块结构（$k\\!=\\!2$）", fs=FS_T, ha="left", bold=True, color="#33475B")
ax.plot([23.2, 21.0], [44.0, 42.2], color="#7A8699", lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.plot([29.3, 36.6], [44.0, 42.2], color="#7A8699", lw=0.5, ls=(0, (3, 2)), zorder=1)
yc = 37.9
arrow(ax, [(21.5, yc), (23.3, yc)], lw=0.6)
dot(ax, (22.4, yc), r=0.14)
kbox(ax, 23.3, 36.0, 1.5, 3.8, "Conv1D", TCN, rot=90)
kbox(ax, 25.6, 36.0, 1.5, 3.8, "GELU", YEL, tc="#3A2E00", rot=90)
kbox(ax, 27.9, 36.0, 1.5, 3.8, "Conv1D", TCN, rot=90)
op(ax, (30.6, yc), "+", r=0.5, fs=6.5)
kbox(ax, 31.8, 36.0, 1.5, 3.8, "LN", "#F0A04B", rot=90)
arrow(ax, [(24.8, yc), (25.6, yc)], lw=0.6)
arrow(ax, [(27.1, yc), (27.9, yc)], lw=0.6)
arrow(ax, [(29.4, yc), (30.1, yc)], lw=0.6)
arrow(ax, [(31.1, yc), (31.8, yc)], lw=0.6)
arrow(ax, [(33.3, yc), (34.4, yc)], lw=0.6)
arrow(ax, [(22.4, yc), (22.4, 35.2), (30.6, 35.2), (30.6, yc - 0.5)], lw=0.55)
T(ax, 35.3, 36.6, "×3", fs=FS_T, color=TCN, bold=True)

# 分叉
sx = 36.8
ax.plot([hout[0], sx], [hout[1], hout[1]], color=LINE, lw=0.8, zorder=2.6)
dot(ax, (sx, hout[1]))
ax.plot([sx, sx], [40.3, 58.3], color=LINE, lw=0.8, zorder=2.6)

# 通道注意力分支
rbox(ax, 38.0, 52.2, 19.6, 12.0, "#EAF6EE", GREEN, lw=0.8, r=0.6, z=1)
T(ax, 38.6, 63.5, "双池化通道注意力分支", fs=FS_S, ha="left", bold=True, color=GREEN)
arrow(ax, [(sx, 58.3), (39.4, 58.3)], head=False)
dot(ax, (39.4, 58.3), r=0.14)
Hraw = np.asarray(act["H"])
arrow(ax, [(39.4, 58.3), (39.4, 60.3), (40.2, 60.3)], lw=0.7)
arrow(ax, [(39.4, 58.3), (39.4, 55.9), (40.2, 55.9)], lw=0.7)
strip(ax, 40.2, 59.85, bins(Hraw.mean(0)), 0.6, 0.9, cmap_of("Greens"))
strip(ax, 40.2, 55.45, bins(Hraw.max(0)), 0.6, 0.9, cmap_of("Blues"))
T(ax, 42.6, 61.4, "AvgPool$_t$", fs=FS_T)
T(ax, 42.6, 57.0, "MaxPool$_t$", fs=FS_T)
trapezoid(ax, 46.3, 48.8, 58.1, 2.6, 0.9, "#A9B6C3")
trapezoid(ax, 48.8, 51.3, 58.1, 0.9, 2.6, "#A9B6C3")
T(ax, 48.8, 61.4, "MLP", fs=FS_T, bold=True)
T(ax, 48.8, 54.8, "64→16→64", fs=FS_T)
arrow(ax, [(45.0, 60.3), (46.3, 60.3)], lw=0.7)
arrow(ax, [(45.0, 55.9), (46.3, 55.9)], lw=0.7)
op(ax, (52.6, 58.1), "+", r=0.55, fs=7)
op(ax, (54.3, 58.1), "$\\sigma$", r=0.55, fc=YEL, fs=7)
arrow(ax, [(51.3, 58.1), (52.05, 58.1)], lw=0.7)
arrow(ax, [(53.15, 58.1), (53.75, 58.1)], lw=0.7)
strip(ax, 55.3, 56.1, bins(act["w"]), 0.6, 0.5, cmap_of("Greens"), vertical=True)
arrow(ax, [(54.85, 58.1), (55.3, 58.1)], lw=0.7)
T(ax, 56.5, 60.7, "$q_c$", fs=FS_S)
op(ax, (55.6, 54.0), "$\\times$", r=0.55, fs=7)
arrow(ax, [(55.6, 56.1), (55.6, 54.55)], lw=0.7)
arrow(ax, [(sx, 54.0), (55.05, 54.0)], lw=0.7)
dot(ax, (sx, 54.0))

Hc = norm01(np.asarray(act["Hc"])).T
cin, cout = cuboid(ax, 59.0, 52.8, 2.2, 9.0, 1.3, "#3FA66A", img=Hc, cmap=cmap_of("Greens"), ncol=6)
arrow(ax, [(56.15, 54.0), (58.2, 54.0), (58.2, 57.3), (59.0, 57.3)], lw=0.7)
T(ax, 60.4, 63.0, "$H_c$", fs=FS_S, color=GREEN, bold=True)

# Transformer 分支
rbox(ax, 38.0, 34.6, 19.6, 12.6, "#F0ECF8", PURPLE, lw=0.8, r=0.6, z=1)
T(ax, 38.6, 46.5, "轻量级跨帧 Transformer 分支", fs=FS_S, ha="left", bold=True, color=PURPLE)
arrow(ax, [(sx, 40.3), (40.0, 40.3)], lw=0.8)
op(ax, (40.6, 40.3), "+", r=0.55, fs=7)
strip(ax, 39.2, 43.0, np.linspace(0.1, 1, 6), 0.47, 0.75, cmap_of("Purples"))
T(ax, 38.75, 43.4, "$P$", fs=FS_S)
arrow(ax, [(40.6, 43.0), (40.6, 40.85)], lw=0.7)
jx = 42.0
ax.plot([41.15, jx], [40.3, 40.3], color=LINE, lw=0.7, zorder=2.6)
dot(ax, (jx, 40.3), r=0.14)
kbox(ax, 42.8, 42.6, 1.8, 1.6, "$Q$", "#F4B860", tc="#3A2E00", fs=FS_S)
kbox(ax, 42.8, 39.5, 1.8, 1.6, "$K$", "#7CC6A4", tc="#0D3B2A", fs=FS_S)
kbox(ax, 42.8, 36.0, 1.8, 1.6, "$V$", "#8FB8E8", tc="#0D2A4A", fs=FS_S)
arrow(ax, [(jx, 40.3), (jx, 43.4), (42.8, 43.4)], lw=0.7)
arrow(ax, [(jx, 40.3), (42.8, 40.3)], lw=0.7)
arrow(ax, [(jx, 40.3), (jx, 36.8), (42.8, 36.8)], lw=0.7)
op(ax, (46.3, 41.9), "$\\times$", r=0.5, fs=6.5)
arrow(ax, [(44.6, 43.4), (46.3, 43.4), (46.3, 42.4)], lw=0.7)
arrow(ax, [(44.6, 40.3), (46.3, 40.3), (46.3, 41.4)], lw=0.7)
A = np.asarray(act["A"])
ax.imshow(norm01(A), extent=(47.6, 51.4, 40.0, 43.8), cmap=cmap_of("Blues", 0.05, 0.95), vmin=0, vmax=1,
          interpolation="nearest", zorder=5, origin="upper")
ax.add_patch(Rectangle((47.6, 40.0), 3.8, 3.8, fc="none", ec="#33475B", lw=0.6, zorder=5.2))
for k in range(1, 6):
    ax.plot([47.6 + 3.8 * k / 6] * 2, [40.0, 43.8], color="white", lw=0.3, zorder=5.1)
    ax.plot([47.6, 51.4], [40.0 + 3.8 * k / 6] * 2, color="white", lw=0.3, zorder=5.1)
arrow(ax, [(46.8, 41.9), (47.6, 41.9)], lw=0.7)
T(ax, 49.5, 44.4, "$A\\ (6\\times6)$", fs=FS_T, bold=True)
op(ax, (53.0, 36.8), "$\\times$", r=0.5, fs=6.5)
arrow(ax, [(51.4, 41.9), (53.0, 41.9), (53.0, 37.3)], lw=0.7)
arrow(ax, [(44.6, 36.8), (52.5, 36.8)], lw=0.7)
kbox(ax, 54.3, 35.6, 1.6, 9.0, "FFN + LN", PURPLE, rot=90, fs=FS_T)
arrow(ax, [(53.5, 36.8), (54.3, 36.8)], lw=0.7)
arrow(ax, [(jx, 40.3), (jx, 35.15), (55.1, 35.15), (55.1, 35.6)], lw=0.55, ls=(0, (3, 1.6)), color=PURPLE)

Ht = norm01(np.asarray(act["Ht"])).T
tin, tout = cuboid(ax, 59.0, 35.4, 2.2, 9.0, 1.3, "#8A6FD1", img=Ht, cmap=cmap_of("Purples"), ncol=6)
arrow(ax, [(55.9, 40.1), (59.0, 40.1)], lw=0.7)
T(ax, 60.4, 45.6, "$H_t$", fs=FS_S, color=PURPLE, bold=True)

# 门控融合电路
T(ax, 63.0, 63.0, "门控融合电路", fs=FS_S, ha="left", bold=True, color=TEAL)
yc_c, yc_t = cout[1], tout[1]
gx = 76.0
op(ax, (gx, yc_c), "$\\times$", r=0.6, fs=7)
op(ax, (gx, yc_t), "$\\times$", r=0.6, fs=7)
arrow(ax, [cout, (gx - 0.6, yc_c)], lw=0.8)
arrow(ax, [tout, (gx - 0.6, yc_t)], lw=0.8)
cx_ = 64.8
dot(ax, (cx_, yc_c), r=0.15); dot(ax, (cx_, yc_t), r=0.15)
op(ax, (cx_, 49.0), "c", r=0.6, fs=7)
arrow(ax, [(cx_, yc_c), (cx_, 49.6)], lw=0.6, ls=(0, (3, 1.6)))
arrow(ax, [(cx_, yc_t), (cx_, 48.4)], lw=0.6, ls=(0, (3, 1.6)))
kbox(ax, 66.3, 46.6, 1.6, 4.8, "Linear", TEAL, rot=90)
arrow(ax, [(65.4, 49.0), (66.3, 49.0)], lw=0.7)
op(ax, (69.6, 49.0), "$\\sigma$", r=0.6, fc=YEL, fs=7)
arrow(ax, [(67.9, 49.0), (69.0, 49.0)], lw=0.7)
T(ax, 69.6, 50.6, "$G$", fs=FS_S, color=ORANGE, bold=True)
ax.plot([70.2, gx], [49.0, 49.0], color=LINE, lw=0.8, zorder=2.6)
dot(ax, (gx, 49.0))
arrow(ax, [(gx, 49.0), (gx, yc_c - 0.6)], color=ORANGE, lw=0.8)
op(ax, (gx, 44.6), "1−", r=0.75, fs=5.6, ec=TEAL, color=TEAL)
arrow(ax, [(gx, 49.0), (gx, 45.35)], color=TEAL, lw=0.8)
arrow(ax, [(gx, 43.85), (gx, yc_t + 0.6)], color=TEAL, lw=0.8)
fx = 79.6
op(ax, (fx, 49.0), "+", r=0.6, fs=7.5)
arrow(ax, [(gx + 0.6, yc_c), (fx, yc_c), (fx, 49.6)], lw=0.8)
arrow(ax, [(gx + 0.6, yc_t), (fx, yc_t), (fx, 48.4)], lw=0.8)
T(ax, 72.8, 55.3, "$G\\odot H_c$", fs=FS_T, color=ORANGE)
T(ax, 72.8, 42.6, "$(1-G)\\odot H_t$", fs=FS_T, color=TEAL)

Fimg = norm01(np.asarray(act["F"])).T
arrow(ax, [(80.2, 49.0), (81.0, 49.0)], lw=0.8)
fin, fout = cuboid(ax, 81.0, 44.0, 2.2, 10.0, 1.3, "#35A7C2", img=Fimg, cmap=cmap_of("GnBu"), ncol=6)
T(ax, 82.6, 55.4, "$H_f\\ (6\\times64)$", fs=FS_S, color="#1F7F96", bold=True)
trapezoid(ax, 84.6, 86.7, 49.0, 3.0, 1.2, "#7D8A99", "MLP")
arrow(ax, [fout, (84.6, fout[1])], lw=0.8)
arrow(ax, [(86.7, 49.0), (87.9, 49.0), (87.9, 44.6)], lw=0.8)
op(ax, (87.9, 44.0), "$\\sigma$", r=0.6, fc=YEL, fs=7)
arrow(ax, [(87.9, 43.4), (87.9, 41.2)], lw=0.8)
ax.add_patch(Circle((87.9, 40.1), 1.1, fc="#DCE8F7", ec=BLUE, lw=0.9, zorder=6))
T(ax, 87.9, 40.1, "$s_i$", fs=7.5, color=BLUE, bold=True)
T(ax, 86.5, 40.1, "先验\n得分", fs=FS_T, ha="right", bold=True, color=BLUE)
T(ax, 87.9, 38.2, f"{DATA['rep_score']:.3f}", fs=FS_T, color=BLUE)

# ---------------------------------------------------------------- 阶段间：门限筛选
arrow(ax, [(87.9, 37.5), (87.9, 32.4), (62.0, 32.4)], color=BLUE, lw=0.9, head=False)
rbox(ax, 28.0, 31.4, 34.0, 2.0, "#FFF4E3", ORANGE, lw=0.9, r=1.0, z=6)
T(ax, 45.0, 32.4, f"置信度门限筛选 $s_i\\geq\\tau_1={DATA['tau1']:.2f}$（{DATA['n_candidates']} → {DATA['n_kept']} 条候选）",
  fs=FS_S, bold=True, color="#7A3E0D", z=7)
arrow(ax, [(28.0, 32.4), (7.2, 32.4), (7.2, 27.4)], color=BLUE, lw=0.9)

# ---------------------------------------------------------------- 阶段二
rbox(ax, 0.5, 6.0, 89.0, 25.0, "#F7F9FC", "#B5BFCC", lw=0.8, ls=(0, (4, 2.5)), r=0.9, z=0)
stage_title(8.6, 29.9, "阶段Ⅱ：候选竞争图构建与边感知 GATv2 重评分网络", ORANGE)

# (a) 冲突簇（真实俯视图）
rbox(ax, 1.5, 11.2, 11.6, 16.2, "#FFFFFF", "#9AA3AE", lw=0.7, r=0.5, z=1)
bx0, by0, bw, bh = 2.1, 12.0, 10.4, 13.6
pts_all = np.concatenate([np.asarray(c["points"]) for c in cluster])
lo_, hi_ = pts_all.min(0), pts_all.max(0)
span = max(hi_ - lo_) * 1.25
mid = (lo_ + hi_) / 2


def to_box(p):
    p = np.asarray(p, dtype=float)
    s = min(bw, bh) / span
    return np.stack([bx0 + bw / 2 + (p[..., 0] - mid[0]) * s, by0 + bh / 2 + (p[..., 1] - mid[1]) * s], -1)


for k in range(6):
    P = frames[k]
    q = to_box(P)
    m = (q[:, 0] > bx0) & (q[:, 0] < bx0 + bw) & (q[:, 1] > by0) & (q[:, 1] < by0 + bh)
    ax.scatter(q[m, 0], q[m, 1], s=1.2, c="#B0B7C0", lw=0, zorder=2)
true_keys = set()
for c in cluster:
    if c["label"]:
        true_keys |= {tuple(k) for k in c["point_keys"]}
shared = set()
for c in cluster:
    if not c["label"]:
        shared |= ({tuple(k) for k in c["point_keys"]} & true_keys)
for c in cluster[2:4]:          # 两条误关联（航迹切换）候选
    q = to_box(c["points"])
    ax.plot(q[:, 0], q[:, 1], color=RED, lw=0.8, ls=(0, (2.5, 1.5)), zorder=3)
for c in cluster[:2]:
    q = to_box(c["points"])
    col = T6 if c["target_id"] == 6 else T14
    ax.plot(q[:, 0], q[:, 1], color=col, lw=1.1, zorder=4)
    ax.scatter(q[:, 0], q[:, 1], s=6, facecolor="white", edgecolor=col, lw=0.7, zorder=5)
    for k, key in enumerate(c["point_keys"]):
        if tuple(key) in shared:
            ax.add_patch(Circle(q[k], 0.42, fc="none", ec=RED, lw=0.8, zorder=6))
T(ax, 7.3, 10.3, "共享量测冲突簇", fs=FS_S, bold=True)
T(ax, 7.3, 8.9, "目标 6/14 交叉，$\\lambda=250$", fs=FS_T)
T(ax, 2.4, 26.6, "T6", fs=FS_T, ha="left", color=T6, bold=True)
T(ax, 4.4, 26.6, "T14", fs=FS_T, ha="left", color=T14, bold=True)
T(ax, 7.0, 26.6, "误关联", fs=FS_T, ha="left", color=RED, bold=True)
arrow(ax, [(13.1, 19.0), (14.6, 19.0)])

# (b) 候选竞争图 G=(V,E)
rbox(ax, 14.6, 11.2, 12.8, 16.2, "#FFFFFF", "#9AA3AE", lw=0.7, r=0.5, z=1)
T(ax, 21.0, 26.4, "$\\mathcal{G}=(V,E)$", fs=FS_S, bold=True)
npos = [(18.2, 22.6), (24.4, 22.6), (16.9, 17.2), (19.6, 13.9), (22.6, 13.9), (25.4, 17.2)]
ncol_ = []
for c in cluster:
    ncol_.append((T6 if c["target_id"] == 6 else T14) if c["label"] else RED)
hard_pairs = set()
for e in DATA["cluster_edges"]:
    if e["src"] in cl_nodes and e["dst"] in cl_nodes:
        a, b = cl_nodes.index(e["src"]), cl_nodes.index(e["dst"])
        hard_pairs.add((min(a, b), max(a, b), e["features"][0] > 0.5))
for a, b, hard in sorted(hard_pairs):
    (x1, y1), (x2, y2) = npos[a], npos[b]
    if hard:
        ax.plot([x1, x2], [y1, y2], color=RED, lw=0.75, alpha=0.75, zorder=3)
    else:
        ax.plot([x1, x2], [y1, y2], color=GRAY, lw=0.7, ls=(0, (2.5, 1.5)), zorder=3)
for k, (p, col) in enumerate(zip(npos, ncol_)):
    ax.add_patch(Circle(p, 0.8, fc=shade(col, 0.75), ec=col, lw=0.9, zorder=5))
    T(ax, p[0], p[1], f"$v_{k + 1}$", fs=FS_T, z=6)
strip(ax, 15.2, 20.6, cluster[0]["node_features"], 0.42, 0.25, cmap_of("Blues"), vertical=True)
T(ax, 15.45, 25.2, "$h_1$", fs=FS_T)
strip(ax, 26.4, 20.6, cluster[1]["node_features"], 0.42, 0.25, cmap_of("BuGn"), vertical=True)
T(ax, 26.6, 25.2, "$h_2$", fs=FS_T)
e14 = next(e for e in DATA["cluster_edges"] if e["src"] == cl_nodes[3] and e["dst"] == cl_nodes[0])
strip(ax, 17.1, 18.6, e14["features"], 0.3, 0.42, cmap_of("Reds"))
T(ax, 18.3, 19.6, "$e_{41}$", fs=FS_T, color=RED)
T(ax, 21.0, 10.3, "节点 $h_i\\in\\mathbb{R}^{16}$ · 边 $e_{ij}\\in\\mathbb{R}^{8}$", fs=FS_T, bold=False)
T(ax, 21.0, 8.9, f"{DATA['n_kept']} 个节点 / {DATA['n_edges']} 条有向边", fs=FS_T)

# (c) GATv2 ×2 层（斜置平面）
for k, x0 in enumerate((29.0, 33.0)):
    o = np.array([x0, 12.6])
    e1, e2 = np.array([2.6, 1.9]), np.array([0.0, 11.4])
    plane(ax, o, e1, e2, fc="#DCE8F7", ec=BLUE, lw=0.8, z=3 + k)
    gp = [o + 0.3 * e1 + 0.75 * e2, o + 0.75 * e1 + 0.62 * e2, o + 0.5 * e1 + 0.32 * e2]
    for (i, j), col in zip(((0, 1), (0, 2), (1, 2)), (GRAY, RED, RED)):
        ax.plot([gp[i][0], gp[j][0]], [gp[i][1], gp[j][1]], color=col, lw=0.7,
                ls="-" if col == RED else (0, (2, 1.4)), zorder=4 + k)
    for p, col in zip(gp, (T6, T14, RED)):
        ax.add_patch(Circle(p, 0.42, fc="white", ec=col, lw=0.8, zorder=4.5 + k))
    curved(ax, (x0 + 0.3, 24.6 + 0.4), (x0 + 3.9, 24.6 + 0.4), rad=-0.7, lw=0.6)
arrow(ax, [(27.4, 19.0), (29.0, 19.0)])
arrow(ax, [(31.6, 19.6), (33.0, 19.6)], lw=0.7)
T(ax, 33.2, 10.3, "边感知 GATv2 ×2", fs=FS_S, bold=True, color=BLUE)
T(ax, 33.2, 8.9, "$d=64$, Res + LN", fs=FS_T)
ax.plot([35.6, 38.6], [25.9, 28.6], color="#7A8699", lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.plot([35.6, 38.6], [14.5, 8.0], color="#7A8699", lw=0.5, ls=(0, (3, 2)), zorder=1)

# (d) GATv2 层内注意力电路
rbox(ax, 38.6, 8.0, 26.4, 20.6, "#F3F6FB", BLUE, lw=0.8, ls=(0, (4, 2.5)), r=0.6, z=1)
T(ax, 39.2, 27.9, "边感知 GATv2 层内注意力电路", fs=FS_S, ha="left", bold=True, color=BLUE)
yi, ye, yj = 23.6, 18.2, 12.0
nf = np.asarray(cluster[0]["node_features"])
strip(ax, 40.6, yi - 0.45, nf[:5], 0.5, 0.9, cmap_of("Blues"))
strip(ax, 40.6, ye - 0.45, np.asarray(e14["features"])[:5], 0.5, 0.9, cmap_of("Reds"))
strip(ax, 40.6, yj - 0.45, np.asarray(cluster[3]["node_features"])[:5], 0.5, 0.9, cmap_of("Oranges"))
T(ax, 39.9, yi, "$h_i$", fs=FS_S)
T(ax, 39.9, ye, "$e_{ij}$", fs=FS_S, color=RED)
T(ax, 39.9, yj, "$h_j$", fs=FS_S)
kbox(ax, 44.2, yi - 0.9, 2.2, 1.8, "$W_d$", "#8FB8E8", tc="#0D2A4A", fs=FS_S)
kbox(ax, 44.2, ye - 0.9, 2.2, 1.8, "$W_e$", "#F08A80", tc="#4A0D0D", fs=FS_S)
kbox(ax, 44.2, yj - 0.9, 2.2, 1.8, "$W_s$", "#7CC6A4", tc="#0D3B2A", fs=FS_S)
for y in (yi, ye, yj):
    arrow(ax, [(43.1, y), (44.2, y)], lw=0.7)
ys = 15.1
op(ax, (48.4, ys), "+", r=0.55, fs=7)
arrow(ax, [(46.4, ye), (48.4, ye), (48.4, ys + 0.55)], lw=0.7)
arrow(ax, [(46.4, yj), (48.4, yj), (48.4, ys - 0.55)], lw=0.7)
jx2 = 50.2
ax.plot([48.95, jx2], [ys, ys], color=LINE, lw=0.7, zorder=2.6)
dot(ax, (jx2, ys), r=0.14)
op(ax, (jx2, 21.0), "+", r=0.55, fs=7)
arrow(ax, [(jx2, ys), (jx2, 20.45)], lw=0.7)
arrow(ax, [(46.4, yi), (jx2, yi), (jx2, 21.55)], lw=0.7)
kbox(ax, 51.6, 19.6, 3.0, 2.8, "", "#FFFFFF", ec="#5B6B7F")
xx = np.linspace(-1, 1, 30)
yy = np.where(xx > 0, xx, 0.2 * xx)
ax.plot(53.1 + 1.2 * xx, 20.6 + 1.1 * yy, color="#333333", lw=0.8, zorder=7)
ax.plot([51.9, 54.3], [20.6, 20.6], color="#BBBBBB", lw=0.4, zorder=6.5)
T(ax, 53.1, 22.85, "LReLU", fs=FS_T, bold=True)
arrow(ax, [(50.75, 21.0), (51.6, 21.0)], lw=0.7)
kbox(ax, 55.4, 20.1, 1.6, 1.8, "$a^{\\top}$", "#C9D6E8", tc="#0D2A4A", fs=FS_S)
arrow(ax, [(54.6, 21.0), (55.4, 21.0)], lw=0.7)
kbox(ax, 57.8, 18.6, 1.4, 4.8, "Softmax", YEL, tc="#3A2E00", rot=90)
arrow(ax, [(57.0, 21.0), (57.8, 21.0)], lw=0.7)
T(ax, 56.6, 18.2, "$\\ell_{ij}$", fs=FS_T)
op(ax, (58.5, ys), "$\\times$", r=0.55, fs=7)
arrow(ax, [(58.5, 18.6), (58.5, ys + 0.55)], lw=0.7)
T(ax, 59.4, 17.0, "$\\alpha_{ij}$", fs=FS_T, ha="left")
kbox(ax, 51.6, ys - 0.9, 3.0, 1.8, "$W_m$", "#B7A6E0", tc="#24124A", fs=FS_S)
arrow(ax, [(jx2, ys), (51.6, ys)], lw=0.7)
arrow(ax, [(54.6, ys), (57.95, ys)], lw=0.7)
T(ax, 56.3, 14.2, "消息 $m_{ij}$", fs=FS_T)
op(ax, (60.9, ys), "$\\Sigma$", r=0.6, fs=7)
arrow(ax, [(59.05, ys), (60.3, ys)], lw=0.7)
strip(ax, 62.3, ys - 2.0, np.asarray(cluster[0]["node_features"])[5:10], 0.6, 0.8, cmap_of("Blues"), vertical=True)
arrow(ax, [(61.5, ys), (62.3, ys)], lw=0.7)
T(ax, 62.6, 17.6, "$h_i^{\\prime}$", fs=FS_S)
T(ax, 51.8, 9.4, "$\\ell_{ij}=a^{\\top}\\mathrm{LReLU}(W_s h_j+W_d h_i+W_e e_{ij}),\\ \\ "
  "h_i^{\\prime}=\\Sigma_{j}\\,\\alpha_{ij}W_m(W_s h_j+W_e e_{ij})$", fs=FS_T, color="#33475B")

# 主路径（绕到电路下方）→ MLP
arrow(ax, [(35.6, 17.0), (37.4, 17.0), (37.4, 7.0), (65.8, 7.0), (65.8, 18.0), (66.8, 18.0)], lw=0.8)

# (e) MLP → σ → 重评分柱状图
trapezoid(ax, 66.8, 69.0, 18.0, 2.6, 1.0, "#7D8A99", "MLP")
op(ax, (70.4, 18.0), "$\\sigma$", r=0.6, fc=YEL, fs=7)
arrow(ax, [(69.0, 18.0), (69.8, 18.0)], lw=0.8)
arrow(ax, [(71.0, 18.0), (72.0, 18.0)], lw=0.8)
bx, by, bhh = 72.6, 12.6, 10.6
ax.plot([bx - 0.2, bx + 7.9], [by, by], color=LINE, lw=0.6, zorder=4)
ax.plot([bx - 0.2, bx - 0.2], [by, by + bhh + 0.3], color=LINE, lw=0.6, zorder=4)
tau2 = DATA["tau2"]
ax.plot([bx - 0.2, bx + 7.9], [by + bhh * tau2] * 2, color=ORANGE, lw=0.6, ls=(0, (3, 1.5)), zorder=4)
T(ax, bx + 8.0, by + bhh * tau2 + 0.05, "$\\tau_2$", fs=FS_T, ha="left", color=ORANGE)
for k, c in enumerate(cluster):
    x = bx + 0.25 + k * 1.3
    ax.add_patch(Rectangle((x, by), 0.5, bhh * c["s"], fc="#D5DAE1", ec="#9AA3AE", lw=0.4, zorder=4))
    ax.add_patch(Rectangle((x + 0.5, by), 0.5, max(bhh * c["shat"], 0.08), fc=ncol_[k], ec=shade(ncol_[k], -0.3),
                           lw=0.4, zorder=4))
    T(ax, x + 0.5, by - 0.6, f"$v_{k + 1}$", fs=FS_T)
    T(ax, x + 0.5, by + bhh + 0.9, "✔" if c["selected"] else "✘", fs=7, color=(GREEN if c["selected"] else RED),
      fontfamily="Segoe UI Symbol")
ax.add_patch(Rectangle((bx + 0.1, 26.2), 0.6, 0.5, fc="#D5DAE1", ec="#9AA3AE", lw=0.4, zorder=4))
T(ax, bx + 0.9, 26.45, "$s_i$", fs=FS_T, ha="left")
ax.add_patch(Rectangle((bx + 3.0, 26.2), 0.6, 0.5, fc=T6, ec=shade(T6, -0.3), lw=0.4, zorder=4))
T(ax, bx + 3.8, 26.45, "$\\hat{s}_i$（重评分）", fs=FS_T, ha="left")
T(ax, 76.4, 10.3, "互斥读出", fs=FS_S, bold=True)
T(ax, 76.4, 8.9, "$Z_i\\cap Z_j=\\varnothing$", fs=FS_T)
arrow(ax, [(80.9, 18.0), (81.8, 18.0)], lw=0.8)

# (f) 起始航迹输出（真实输出航迹）
sel = [np.asarray(t) for t, lab in zip(DATA["selected_tracks"], DATA["selected_labels"])]
show = [t for t in sel if in_win(t, 0.0, R_OUT).sum() >= 5]
palette = [T6, T14, "#7B4FA0", "#3D7DD8", "#2E8B57", "#5B6B9F", "#1A9E8F"]
tracks = []
for t in show:
    d6 = np.linalg.norm(t - np.asarray(cluster[0]["points"])).sum()
    d14 = np.linalg.norm(t - np.asarray(cluster[1]["points"])).sum()
    col = T6 if d6 < 1 else (T14 if d14 < 1 else palette[2 + len(tracks) % 5])
    tracks.append((t, col, "-", 0.8))
draw_frame_stack(ax, 82.4, 24.4, (5.2, 0.0), (1.5, 1.1), 2.45, tracks, labels=False, pt_s=0.5, r=R_OUT, ms=3)
T(ax, 85.5, 10.3, "起始航迹 $T_{\\mathrm{init}}$", fs=FS_S, bold=True)
T(ax, 85.5, 8.9, f"{DATA['n_tp']} TP / {DATA['n_selected'] - DATA['n_tp']} FP", fs=FS_T)

# ---------------------------------------------------------------- 图例
rbox(ax, 0.5, 0.5, 89.0, 4.6, "#FFFFFF", "#B5BFCC", lw=0.7, r=0.6, z=0)
ly = 2.8
cuboid(ax, 1.6, 1.8, 0.9, 2.0, 0.8, "#4A90D9", img=norm01(np.asarray(act["H"])[:, :12]).T,
       cmap=cmap_of("Blues"), ncol=3)
T(ax, 3.4, ly, "特征张量（真实激活）", fs=FS_T, ha="left")
strip(ax, 13.4, ly - 0.3, np.linspace(0, 1, 5), 0.45, 0.6, cmap_of("Blues"))
T(ax, 16.0, ly, "嵌入/权重向量", fs=FS_T, ha="left")
items = [("+", "逐元素相加", "white"), ("$\\times$", "逐元素/矩阵乘", "white"), ("$\\sigma$", "Sigmoid", YEL),
         ("c", "通道拼接", "white")]
x = 23.4
for sym, txt, fc in items:
    op(ax, (x, ly), sym, r=0.55, fc=fc, fs=6.5)
    T(ax, x + 0.9, ly, txt, fs=FS_T, ha="left")
    x += 2.4 + 0.78 * len(txt) * (0.55 if txt.isascii() else 1.0)
x += 0.4
ax.plot([x, x + 2.0], [ly, ly], color=RED, lw=1.0)
T(ax, x + 2.3, ly, "共享量测冲突边", fs=FS_T, ha="left")
x += 8.6
ax.plot([x, x + 2.0], [ly, ly], color=GRAY, lw=0.8, ls=(0, (2.5, 1.5)))
T(ax, x + 2.3, ly, "时空软邻域边", fs=FS_T, ha="left")
x += 8.0
ax.plot([x, x + 2.0], [ly, ly], color=T6, lw=1.0)
ax.scatter([x + 0.3, x + 1.0, x + 1.7], [ly] * 3, s=6, facecolor="white", edgecolor=T6, lw=0.7, zorder=5)
T(ax, x + 2.3, ly, "真实目标航迹", fs=FS_T, ha="left")
x += 8.0
ax.plot([x, x + 2.0], [ly, ly], color=RED, lw=0.8, ls=(0, (2.5, 1.5)))
T(ax, x + 2.3, ly, "误关联候选", fs=FS_T, ha="left")
x += 6.8
ax.scatter([x + 0.3], [ly], s=3, c="#9AA3AE", lw=0)
ax.scatter([x + 0.9], [ly], s=4, c="#3E4A59", lw=0)
T(ax, x + 1.5, ly, "杂波/目标点迹", fs=FS_T, ha="left")

ax.set_xlim(0, W)
ax.set_ylim(0, H)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_arch_neural.{ext}", dpi=600, facecolor="white")
print("saved", OUT / "fig_arch_neural.png")
