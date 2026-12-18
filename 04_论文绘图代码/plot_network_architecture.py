"""根据 01_核心网络与算法源码 中的实际网络代码绘制 STCGR-Net 网络架构图（600 DPI PNG + PDF + SVG）。

  fig_arch_overall : STCGR-Net 两阶段总体框架（候选生成 -> TTGN 判别 -> 竞争图 GATv2 重评分 -> 互斥选择）
  fig_arch_ttgn    : TTGN 时空判别前端（TCN + 双池化通道注意力 + 轻量 Transformer + 门控融合）
  fig_arch_gatv2   : 边感知 GATv2 图重评分网络及单层注意力计算细节

结构与超参数均取自源码：
  binary_track_initiation_6f/TTGN/model.py, common/blocks.py, common/features.py,
  graph_postprocess/graph_builder.py, graph_postprocess/model.py, graph_postprocess/selection.py,
  02_训练评估与外推实验脚本/run.py（hidden=64, GATv2 layers=2, dropout=0.1,
  conflict_loss_weight=0.5, conflict_margin=0.5, max_soft_neighbors=6）
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "05_报告最终配图" / "图1_STCGR-Net网络架构图"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],   # 西文 Times New Roman，中文自动回退宋体
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

# ---------------------------------------------------------------- 配色 (填充, 描边)
C = dict(
    gen=("#EEF1F5", "#5B6B7F"),
    s1=("#E4EEFA", "#2F6DB5"),
    s1d=("#CFE0F5", "#2F6DB5"),
    att=("#EFE6F6", "#7B4FA0"),
    trf=("#E3F2F1", "#2A8C82"),
    s2=("#FDEDE0", "#D2752B"),
    s2d=("#FAD9BF", "#D2752B"),
    out=("#E6F3E3", "#3C8D40"),
    op=("#FFFFFF", "#333333"),
    note=("#FAFAFA", "#8C8C8C"),
)
LINE = "#333333"
FS = 8.0      # 正文字号 (pt)
FS_S = 6.6    # 注释字号 (pt)
UNIT_PT = 7.2  # 1 个坐标单位 = 0.1 inch = 7.2 pt


class Box:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    l = property(lambda s: (s.x, s.y + s.h / 2))
    r = property(lambda s: (s.x + s.w, s.y + s.h / 2))
    t = property(lambda s: (s.x + s.w / 2, s.y + s.h))
    b = property(lambda s: (s.x + s.w / 2, s.y))
    c = property(lambda s: (s.x + s.w / 2, s.y + s.h / 2))


def _has_cjk(s):
    return any(ord(ch) >= 0x2E80 for ch in s)


def mtext(ax, x, y, s, fs=FS, ha="center", va="center", color="#111111", z=6, lsp=1.38, bold=False, **kw):
    """逐行绘制多行文字：不含公式的行享受 TNR→宋体 逐字回退；含公式又含中文的行整体用宋体（公式仍为 STIX）。"""
    lines = s.split("\n")
    lh = fs * lsp / UNIT_PT
    n = len(lines)
    if va == "center":
        y0 = y + (n - 1) / 2 * lh
    elif va == "top":
        y0 = y - lh / 2
    else:
        y0 = y + (n - 1) * lh + lh / 2
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        extra = dict(kw)
        if "$" in line and _has_cjk(line):
            extra.setdefault("fontfamily", "SimSun")
        ax.text(x, y0 - k * lh, line, ha=ha, va="center", fontsize=fs, color=color, zorder=z,
                fontweight="bold" if bold else "normal", **extra)


def box(ax, x, y, w, h, text="", style="s1", fs=FS, lw=0.9, ls="-", r=0.6, bold=False, z=3):
    fc, ec = C[style]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        mtext(ax, x + w / 2, y + h / 2, text, fs=fs, z=z + 1, bold=bold)
    return Box(x, y, w, h)


def frame(ax, x, y, w, h, title, style, fs=FS):
    fc, ec = C[style]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=fc, ec="none", alpha=0.55, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="none", ec=ec, lw=0.9, ls=(0, (4, 2.5)), zorder=1.1))
    if title:
        mtext(ax, x + 0.8, y + h - 0.6, title, fs=fs, ha="left", va="top", color=ec, bold=True, z=2)
    return Box(x, y, w, h)


def op(ax, xy, sym, rad=0.85, fs=8.5):
    ax.add_patch(Circle(xy, rad, fc="white", ec=LINE, lw=0.85, zorder=4))
    ax.text(xy[0], xy[1] - 0.04, sym, ha="center", va="center", fontsize=fs, zorder=5)
    return Box(xy[0] - rad, xy[1] - rad, 2 * rad, 2 * rad)


def dot(ax, xy):
    ax.add_patch(Circle(xy, 0.25, fc=LINE, ec=LINE, zorder=4))


def arrow(ax, pts, color=LINE, lw=0.85, ls="-", head=True, ms=7):
    pts = [tuple(p) for p in pts]
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="projecting", zorder=2.5)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=ms,
                                 lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=2.6))


def label(ax, x, y, s, fs=FS_S, ha="center", va="bottom", color="#222222", **kw):
    mtext(ax, x, y, s, fs=fs, ha=ha, va=va, color=color, **kw)


def new_fig(w, h):
    fig = plt.figure(figsize=(w / 10, h / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


# =====================================================================
# 图A：总体框架
# =====================================================================
def fig_overall():
    W, H = 70, 37
    fig, ax = new_fig(W, H)

    # ---------- 上排：候选生成 + 阶段一
    fa = frame(ax, 0.5, 19.5, 30.5, 17, "候选航迹生成", "gen")
    fb = frame(ax, 32.0, 19.5, 37.5, 17, "阶段Ⅰ：时空候选判别（TTGN）", "s1")
    yb, hb = 24.2, 8.2
    b1 = box(ax, 1.5, yb, 8.4, hb, "雷达点迹\n连续 6 帧\n$Z_{k-5},\\cdots,Z_k$", "gen")
    b2 = box(ax, 11.4, yb, 9.2, hb, "运动波门枚举\n速度/加速度/转角\n距离自适应门限", "gen")
    b3 = box(ax, 22.1, yb, 8.0, hb, "候选航迹集\n$\\mathcal{C}=\\{c_i\\}$\n$c_i\\in\\mathbb{R}^{6\\times2}$", "gen")
    b4 = box(ax, 33.2, yb, 9.4, hb, "特征提取\n$X_i\\in\\mathbb{R}^{6\\times11}$\n最小-最大归一化", "s1")
    b5 = box(ax, 45.0, yb, 11.0, hb, "TTGN\nTCN + 通道注意力\n+ Transformer\n门控融合", "s1d")
    b6 = box(ax, 59.6, yb, 8.9, hb, "阈值筛选\n$s_i\\geq\\tau_1$", "s1")
    for a, b in ((b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b6)):
        arrow(ax, [a.r, b.l])
    label(ax, (b5.r[0] + b6.l[0]) / 2, b5.r[1] + 0.3, "$s_i$", fs=FS)
    label(ax, fa.x + 0.8, fa.y + 0.6, "全量枚举物理可行候选，不做截断", ha="left", color=C["gen"][1])
    label(ax, fb.x + 0.8, fb.y + 0.6,
          "训练：$\\mathrm{BCE}\\,$损失，$\\mathrm{Adam}+$余弦退火，验证集$\\,\\mathrm{F1}\\,$标定$\\,\\tau_1$",
          ha="left", color=C["s1"][1])

    # ---------- 下排：阶段二 + 输出（右 -> 左）
    fc = frame(ax, 14.0, 0.5, 55.5, 17.5, "阶段Ⅱ：候选竞争图重评分（边感知 GATv2）", "s2")
    yb2, hb2 = 4.4, 9.4
    g1 = box(ax, 50.0, yb2, 18.5, hb2, "", "s2")
    g2 = box(ax, 35.4, yb2, 11.4, hb2, "边感知 GATv2\n2 层 · 隐层 64\n残差 + LayerNorm\n重评分 $\\hat{s}_i$", "s2d")
    g3 = box(ax, 22.2, yb2, 10.4, hb2, "阈值 + 量测\n互斥贪心选择\n$\\hat{s}_i\\geq\\tau_2$\n点迹不复用", "s2")
    g4 = box(ax, 2.0, yb2, 9.0, hb2, "起批航迹\n输出", "out", bold=True)
    arrow(ax, [b6.b, (b6.b[0], g1.t[1])])
    label(ax, b6.b[0] - 0.6, 15.6, "保留候选$\\,\\mathcal{C}'$及$\\,s_i$", ha="right", va="center")
    arrow(ax, [g1.l, g2.r])
    arrow(ax, [g2.l, g3.r])
    arrow(ax, [g3.l, g4.r])
    label(ax, (g1.l[0] + g2.r[0]) / 2, g1.l[1] + 0.3, "$\\mathcal{G}$", fs=FS)

    # 竞争图构建框内：文字 + 示意小图 + 图例
    mtext(ax, g1.x + 4.6, g1.y + 5.6, "竞争图构建\n节点：16 维\n边：8 维", z=5)
    cx, cy = g1.x + 13.4, g1.y + 5.6
    pts = np.array([[-3.2, 1.6], [-1.2, 2.4], [1.0, 1.9], [3.1, 2.3], [-2.6, -0.9],
                    [-0.4, -0.2], [1.8, -0.6], [3.5, -0.3], [0.2, -2.4], [-2.0, -2.6]]) * np.array([1.0, 0.9])
    pts = pts + np.array([cx, cy])
    hard = [(0, 1), (1, 5), (2, 6), (6, 7), (5, 8)]
    soft = [(0, 4), (1, 2), (2, 3), (4, 5), (5, 6), (3, 7), (8, 9), (4, 9), (6, 8)]
    for i, j in soft:
        ax.plot(*zip(pts[i], pts[j]), color="#8C8C8C", lw=0.6, ls=(0, (2, 1.4)), zorder=4)
    for i, j in hard:
        ax.plot(*zip(pts[i], pts[j]), color="#C0392B", lw=1.1, zorder=4)
    for p in pts:
        ax.add_patch(Circle(p, 0.48, fc="#F5A25D", ec="#8A4B12", lw=0.7, zorder=5))
    lx, ly = g1.x + 1.0, g1.y + 1.1
    ax.plot([lx, lx + 1.5], [ly, ly], color="#C0392B", lw=1.1, zorder=5)
    label(ax, lx + 1.8, ly, "硬冲突边（共享点迹）", va="center", ha="left", fs=5.8)
    ax.plot([lx + 10.2, lx + 11.4], [ly, ly], color="#8C8C8C", lw=0.6, ls=(0, (2, 1.4)), zorder=5)
    label(ax, lx + 11.6, ly, "软邻域边$\\,(k=6)$", va="center", ha="left", fs=5.8)

    label(ax, fc.x + 0.8, fc.y + 0.6,
          "训练：$\\mathcal{L}=\\mathcal{L}_{\\mathrm{wBCE}}+0.5\\,\\mathcal{L}_{\\mathrm{rank}}$"
          "（硬冲突候选对排序损失，$\\mathrm{margin}=0.5$）", ha="left", color=C["s2"][1])
    save(fig, "fig_arch_overall")


# =====================================================================
# 图B：TTGN
# =====================================================================
def fig_ttgn():
    W, H = 70, 56
    fig, ax = new_fig(W, H)
    frame(ax, 0.5, 18.0, 69.0, 37.5, "TTGN 时空判别前端", "s1")

    # ---------------- 主干
    ym_c, hm = 41.0, 7.6
    ym = ym_c - hm / 2
    i0 = box(ax, 1.5, ym, 8.6, hm, "输入候选\n$X\\in\\mathbb{R}^{6\\times11}$", "s1")
    label(ax, i0.c[0], ym - 0.5, "$[x,y,t,v,a,\\kappa,\\dot{\\kappa},$\n$\\theta,\\dot{\\theta},\\Delta\\theta,\\Delta\\rho]$",
          va="top", fs=6.4)
    i1 = box(ax, 12.0, ym, 7.6, hm, "线性投影\n11→64", "s1")
    i2 = box(ax, 21.5, ym, 9.0, hm, "残差因果\nTCN 块 ×3\n（见图 a）", "s1d")
    i3 = box(ax, 32.4, ym, 7.6, hm, "LayerNorm", "s1")
    arrow(ax, [i0.r, i1.l]); arrow(ax, [i1.r, i2.l]); arrow(ax, [i2.r, i3.l])

    sx = 42.4
    ax.plot([i3.r[0], sx], [ym_c] * 2, color=LINE, lw=0.85, zorder=2.5)
    dot(ax, (sx, ym_c))
    label(ax, sx + 0.5, ym_c + 0.25, "$H\\in\\mathbb{R}^{6\\times64}$", fs=6.6, ha="left")

    # 上支路：双池化通道注意力
    yu = 49.0
    ca = box(ax, 44.8, yu - 3.2, 11.4, 6.4, "双池化\n通道注意力\n（见图 b）", "att")
    arrow(ax, [(sx, ym_c), (sx, yu), ca.l])
    # 下支路：位置编码 + Transformer
    yl = 32.5
    pe = op(ax, (45.6, yl), "+")
    label(ax, pe.c[0], pe.y - 0.3, "可学习\n位置编码 $P$", va="top", fs=6.3, lsp=1.25)
    arrow(ax, [(sx, ym_c), (sx, yl), pe.l])
    tr = box(ax, 48.4, yl - 3.7, 9.2, 7.4, "Transformer\n编码器\n1 层 · 2 头\nFFN 128 · GELU", "trf", fs=7.2)
    arrow(ax, [pe.r, tr.l])

    # 门控融合
    gf = box(ax, 59.4, 35.4, 9.4, 11.2,
             "门控融合\n$g=\\sigma(W_g[H_c;H_t])$\n$F=g\\odot H_c$\n$+(1-g)\\odot H_t$", "s1d", fs=7.2)
    x_in, x_out = 61.6, 66.8
    arrow(ax, [ca.r, (gf.c[0], ca.r[1]), (gf.c[0], gf.y + gf.h)])
    label(ax, 57.6, ca.r[1] + 0.25, "$H_c$", fs=FS)
    arrow(ax, [tr.r, (x_in, tr.r[1]), (x_in, gf.y)])
    label(ax, 59.4, tr.r[1] + 0.25, "$H_t$", fs=FS)

    # ---------------- 输出（右 -> 左）
    yo, ho = 20.2, 6.0
    p1 = box(ax, 50.4, yo, 12.0, ho, "时间维池化\nMean ‖ Max", "s1")
    p2 = box(ax, 33.2, yo, 13.6, ho, "MLP 分类器\n128→64 · GELU · 64→1\n（含 Dropout）", "s1", fs=7.2)
    p3 = op(ax, (29.8, yo + ho / 2), "$\\sigma$", rad=1.0, fs=9)
    p4 = box(ax, 16.8, yo, 9.6, ho, "候选真实度\n$s_i\\in(0,1)$", "out")
    arrow(ax, [(x_out, gf.y), (x_out, p1.r[1]), p1.r])
    label(ax, x_out - 0.4, 29.6, "$F\\in\\mathbb{R}^{6\\times64}$", fs=6.6, ha="right", va="center")
    arrow(ax, [p1.l, p2.r]); arrow(ax, [p2.l, p3.r]); arrow(ax, [p3.l, p4.r])
    label(ax, (p1.l[0] + p2.r[0]) / 2, p1.l[1] + 0.25, "$z\\in\\mathbb{R}^{128}$", fs=6.4)

    # ---------------- (a) 残差因果 TCN 块
    fa = frame(ax, 0.5, 0.5, 36.5, 16.5, "(a) 残差因果 TCN 块（kernel = 2，共 3 个）", "s1", fs=7.4)
    ya, ha_ = 4.4, 5.6
    yc = ya + ha_ / 2
    label(ax, 1.5, yc + 0.4, "$h$", fs=FS, ha="left")
    a1 = box(ax, 3.8, ya, 5.2, ha_, "Conv1d\n$k$ = 2\n因果填充", "s1", fs=6.8)
    a2 = box(ax, 10.0, ya, 4.4, ha_, "GELU\nDropout", "s1", fs=6.8)
    a3 = box(ax, 15.4, ya, 5.2, ha_, "Conv1d\n$k$ = 2\n因果填充", "s1", fs=6.8)
    a4 = box(ax, 21.6, ya, 4.4, ha_, "GELU\nDropout", "s1", fs=6.8)
    a5 = op(ax, (28.2, yc), "+")
    a6 = box(ax, 30.4, ya, 5.0, ha_, "Layer\nNorm", "s1", fs=6.8)
    arrow(ax, [(1.4, yc), a1.l]); arrow(ax, [a1.r, a2.l]); arrow(ax, [a2.r, a3.l]); arrow(ax, [a3.r, a4.l])
    arrow(ax, [a4.r, a5.l]); arrow(ax, [a5.r, a6.l])
    dot(ax, (2.7, yc))
    yr = ya + ha_ + 2.2
    arrow(ax, [(2.7, yc), (2.7, yr), (a5.c[0], yr), a5.t], lw=0.75)
    label(ax, 15.4, yr + 0.2, "恒等残差（卷积输出裁剪至前$\\,T\\,$步后相加）", fs=6.3)
    label(ax, fa.x + 0.8, fa.y + 0.5, "因果填充$\\,k-1\\,$后只保留前$\\,T=6\\,$步，$t\\,$时刻输出仅依赖$\\,\\leq t\\,$的点迹",
          ha="left", fs=6.3, color=C["s1"][1])

    # ---------------- (b) 双池化通道注意力
    fbx = frame(ax, 38.0, 0.5, 31.5, 16.5, "(b) 双池化通道注意力", "att", fs=7.4)
    yb_c = 9.0
    label(ax, 39.0, yb_c + 0.4, "$H$", fs=FS, ha="left")
    q1 = box(ax, 43.4, 10.4, 5.8, 3.2, "AvgPool$_t$", "att", fs=6.8)
    q2 = box(ax, 43.4, 4.4, 5.8, 3.2, "MaxPool$_t$", "att", fs=6.8)
    xr, xs_ = 40.6, 42.0
    ax.plot([38.9, xs_], [yb_c, yb_c], color=LINE, lw=0.85, zorder=2.5)
    dot(ax, (xr, yb_c)); dot(ax, (xs_, yb_c))
    arrow(ax, [(xs_, yb_c), (xs_, q1.l[1]), q1.l])
    arrow(ax, [(xs_, yb_c), (xs_, q2.l[1]), q2.l])
    m1 = box(ax, 50.6, 4.4, 6.0, 9.2, "共享 MLP\n64→16\nGELU\n16→64", "att", fs=6.8)
    arrow(ax, [q1.r, (m1.x, q1.r[1])]); arrow(ax, [q2.r, (m1.x, q2.r[1])])
    s1 = op(ax, (58.6, yb_c), "+", rad=0.8)
    arrow(ax, [(m1.x + m1.w, yb_c), s1.l])
    s2 = op(ax, (61.4, yb_c), "$\\sigma$", rad=0.8, fs=8)
    arrow(ax, [s1.r, s2.l])
    s3 = op(ax, (64.8, yb_c), "$\\times$", rad=0.8, fs=8)
    arrow(ax, [s2.r, s3.l])
    label(ax, 63.1, yb_c + 0.3, "$w$", fs=6.6)
    arrow(ax, [(xr, yb_c), (xr, 14.9), (s3.c[0], 14.9), s3.t], lw=0.75)
    arrow(ax, [s3.r, (68.9, yb_c)])
    label(ax, 68.8, yb_c + 0.4, "$H_c$", fs=FS, ha="right")
    label(ax, fbx.x + 0.8, fbx.y + 0.5,
          "$w=\\sigma(\\mathrm{MLP}(\\mathrm{avg}_t H)+\\mathrm{MLP}(\\mathrm{max}_t H))$，$H_c=H\\odot w$",
          ha="left", fs=6.3, color=C["att"][1])
    save(fig, "fig_arch_ttgn")


# =====================================================================
# 图C：边感知 GATv2
# =====================================================================
def fig_gatv2():
    W, H = 70, 56
    fig, ax = new_fig(W, H)

    # ---------------- 主干
    frame(ax, 0.5, 29.5, 69.0, 26.0, "边感知 GATv2 图重评分网络", "s2")
    yN = 44.6
    n1 = box(ax, 1.5, yN - 2.3, 10.6, 4.6, "节点特征\n$X\\in\\mathbb{R}^{N\\times16}$", "s2", fs=7.2)
    n2 = box(ax, 1.5, 37.4, 10.6, 4.6, "边特征\n$E\\in\\mathbb{R}^{|\\mathcal{E}|\\times8}$", "s2", fs=7.2)
    n3 = box(ax, 1.5, 31.6, 10.6, 4.6, "边集合 $\\mathcal{E}$\n硬冲突 ∪ 软邻域", "s2", fs=7.2)
    e1 = box(ax, 14.2, yN - 2.6, 8.4, 5.2, "节点编码\nLinear 16→64\nReLU", "s2", fs=6.8)
    arrow(ax, [n1.r, e1.l])

    fl = frame(ax, 24.6, 36.0, 30.6, 16.4, "", "s2d")
    label(ax, fl.x + fl.w - 0.6, fl.y + fl.h - 0.5, "× 2 层", fs=FS, ha="right", va="top", color=C["s2"][1], bold=True)
    l1 = box(ax, 28.0, yN - 3.6, 10.0, 7.2, "边感知\nGATv2 层\n（见下图）", "s2d")
    arrow(ax, [e1.r, l1.l])
    label(ax, 23.6, yN + 0.25, "$h^{(0)}$", fs=6.6)
    ad = op(ax, (40.6, yN), "+")
    arrow(ax, [l1.r, ad.l])
    ln = box(ax, 43.0, yN - 2.6, 5.2, 5.2, "Layer\nNorm", "s2", fs=6.8)
    rl = box(ax, 49.4, yN - 2.6, 4.6, 5.2, "ReLU", "s2", fs=6.8)
    arrow(ax, [ad.r, ln.l]); arrow(ax, [ln.r, rl.l])
    yr = 49.8
    dot(ax, (26.2, yN))
    arrow(ax, [(26.2, yN), (26.2, yr), (ad.c[0], yr), ad.t], lw=0.75)
    label(ax, 33.4, yr + 0.15, "残差", fs=6.3)
    # 边信息送入每一层
    arrow(ax, [n2.r, (31.4, n2.r[1]), (31.4, l1.y)])
    arrow(ax, [n3.r, (34.6, n3.r[1]), (34.6, l1.y)])
    label(ax, 18.4, n2.r[1] + 0.25, "$e_{ij}$", fs=6.8)
    label(ax, 18.4, n3.r[1] + 0.25, "$j\\rightarrow i$", fs=6.8)

    hd = box(ax, 57.2, yN - 4.0, 11.4, 8.0, "MLP 输出头\n64→64 · ReLU\nDropout · 64→1", "s2", fs=7.0)
    arrow(ax, [rl.r, hd.l])
    label(ax, (rl.r[0] + hd.l[0]) / 2, yN + 0.25, "$h^{(2)}$", fs=6.6)
    o1 = box(ax, 57.2, 32.2, 11.4, 5.2, "重评分$\\,\\hat{s}_i=\\sigma(\\cdot)$\n→ 互斥选择", "out", fs=7.0)
    arrow(ax, [hd.b, o1.t])
    label(ax, 1.5, 29.85,
          "训练：$\\mathcal{L}=\\mathcal{L}_{\\mathrm{wBCE}}+0.5\\,\\mathcal{L}_{\\mathrm{rank}}$，"
          "$\\mathcal{L}_{\\mathrm{rank}}=\\mathrm{mean}\\,[\\,0.5-(z_{+}-z_{-})\\,]_{+}$"
          "（$z_{\\pm}$为硬冲突边两端真/假候选的$\\,\\mathrm{logit}$）",
          ha="left", fs=6.3, color=C["s2"][1])

    # ---------------- 单层细节
    fd = frame(ax, 0.5, 0.5, 46.0, 28.0,
               "单层计算细节（目标节点$\\,i$，邻居$\\,j\\in\\mathcal{N}(i)$）", "s2", fs=7.4)
    yj, ye, yi = 23.6, 17.0, 10.0
    bh = 3.6
    hj = box(ax, 1.6, yj - bh / 2, 4.6, bh, "$h_j$", "op", fs=9)
    ee = box(ax, 1.6, ye - bh / 2, 4.6, bh, "$e_{ij}$", "op", fs=9)
    hi = box(ax, 1.6, yi - bh / 2, 4.6, bh, "$h_i$", "op", fs=9)
    ws = box(ax, 8.0, yj - bh / 2, 4.6, bh, "$W_s$", "s2", fs=8.5)
    we = box(ax, 8.0, ye - bh / 2, 4.6, bh, "$W_e$", "s2", fs=8.5)
    wd = box(ax, 8.0, yi - bh / 2, 4.6, bh, "$W_d$", "s2", fs=8.5)
    for a, b in ((hj, ws), (ee, we), (hi, wd)):
        arrow(ax, [a.r, b.l])
    # S = W_s h_j + W_e e_ij
    sp = op(ax, (16.0, (yj + ye) / 2), "+")
    arrow(ax, [ws.r, (sp.c[0], yj), sp.t])
    arrow(ax, [we.r, (sp.c[0], ye), sp.b])
    xj = 19.6
    ax.plot([sp.r[0], xj], [sp.c[1]] * 2, color=LINE, lw=0.85, zorder=2.5)
    dot(ax, (xj, sp.c[1]))
    # 消息分支
    wm = box(ax, 22.0, yj - bh / 2, 6.6, bh, "$W_m$ (Linear)", "s2", fs=6.8)
    arrow(ax, [(xj, sp.c[1]), (xj, yj), wm.l])
    # 注意力分支
    ap = op(ax, (xj, yi), "+")
    arrow(ax, [(xj, sp.c[1]), ap.t])
    arrow(ax, [wd.r, ap.l])
    lr = box(ax, 22.0, yi - bh / 2, 6.6, bh, "LeakyReLU\n(0.2)", "s2", fs=6.8)
    arrow(ax, [ap.r, lr.l])
    at = box(ax, 29.8, yi - bh / 2, 3.8, bh, "$a^{\\top}$", "s2", fs=8.5)
    arrow(ax, [lr.r, at.l])
    sm = box(ax, 34.8, yi - bh / 2, 6.4, bh, "按 $i$ 分段\nSoftmax", "s2", fs=6.8)
    arrow(ax, [at.r, sm.l])
    label(ax, (at.r[0] + sm.l[0]) / 2, yi + 0.25, "$\\ell_{ij}$", fs=6.4)
    mul = op(ax, (sm.c[0], ye), "$\\times$", fs=8)
    arrow(ax, [wm.r, (mul.c[0], yj), mul.t])
    label(ax, 33.0, yj + 0.25, "$m_{ij}$", fs=6.8)
    arrow(ax, [sm.t, mul.b])
    label(ax, sm.c[0] + 0.4, (sm.t[1] + mul.b[1]) / 2, "$\\alpha_{ij}$", fs=6.8, ha="left", va="center")
    agg = box(ax, 40.0, ye - 2.8, 5.8, 5.6, "$\\Sigma_{j\\in\\mathcal{N}(i)}$\n→ $\\tilde{h}_i$", "s2d", fs=7.4)
    arrow(ax, [mul.r, agg.l])
    label(ax, 1.6, 4.4,
          "$\\ell_{ij}=a^{\\top}\\mathrm{LeakyReLU}(W_s h_j+W_d h_i+W_e e_{ij})$，"
          "$\\alpha_{ij}=\\mathrm{softmax}_{j\\in\\mathcal{N}(i)}(\\ell_{ij})$\n"
          "$\\tilde{h}_i=\\Sigma_{j}\\,\\alpha_{ij}\\,W_m(W_s h_j+W_e e_{ij})$，"
          "$h_i\\leftarrow\\mathrm{ReLU}(\\mathrm{LN}(h_i+\\tilde{h}_i))$",
          ha="left", va="center", fs=6.5, color="#333333", lsp=1.6)

    # ---------------- 特征说明
    frame(ax, 47.5, 0.5, 22.0, 28.0, "图特征定义", "note", fs=7.2)
    node_txt = ("节点特征（16 维）\n"
                "· TTGN 判别分数\n"
                "· 速度均值 / 标准差\n"
                "· 加速度均值 / 最大值\n"
                "· 路径长度、首末位移\n"
                "· 航向 sin / cos\n"
                "· 转角均值 / 最大值\n"
                "· 平均径向距离、最大 jerk\n"
                "· 二次拟合残差 max / mean\n"
                "· 硬冲突度")
    edge_txt = ("边特征（8 维）\n"
                "· 硬冲突标志、共享点迹比\n"
                "· 逐帧平均距离、近距帧比\n"
                "· 首末方向余弦、分数差\n"
                "· 拟合残差差、加速度差")
    mtext(ax, 48.5, 25.6, node_txt, fs=6.5, ha="left", va="top", lsp=1.45, z=5)
    mtext(ax, 48.5, 10.0, edge_txt, fs=6.5, ha="left", va="top", lsp=1.45, z=5)
    save(fig, "fig_arch_gatv2")


if __name__ == "__main__":
    fig_overall()
    fig_ttgn()
    fig_gatv2()
