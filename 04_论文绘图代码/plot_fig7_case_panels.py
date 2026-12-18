"""抛物线母弹分离场景的单案例起批效果：四个方法各出一张单图 + 一张共用图例。

数据：m6_mixed_k012_v1/runs/m6_k0/dispersion_parabolic_formal.json 的 case 字段
      （第 1–10 帧母弹抛物线飞行，第 10 帧分离；主弹体继续被预测关联跟踪；4 枚新增子导引头）。
      每个方法在起点窗口（第 16 帧确认，窗口 [11-16]，6 帧）的 tp/fp 航迹均为真实输出。

输出（png 供 Word 插入，pdf 便于放大核对）：
  fig7a_logic / fig7b_dlts / fig7c_datcn / fig7d_stcgr / fig7_legend
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CASE_JSON = ROOT / "m6_mixed_k012_v1" / "runs" / "m6_k0" / "dispersion_parabolic_formal.json"
OUT_DIR = Path(__file__).resolve().parent

INK = "#1A1A1A"
GUIDE = "#9A9A9A"
FIRST = "#D95319"
TP = "#D90000"
FP = "#0033CC"
MISS = "#5A5A5A"
GRID = "#E4E4E4"
BG = "#F7F7F7"
CLUTTER_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE"]

METHODS = [("Logic", "fig7a_logic"), ("DLTS", "fig7b_dlts"),
           ("DATCN", "fig7c_datcn"), ("STCGR", "fig7d_stcgr")]


def rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "font.size": 9.0,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#262626",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#262626",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 200,
    })


def load():
    c = json.loads(CASE_JSON.read_text(encoding="utf-8"))["case"]
    return {
        "mother": np.asarray(c["mother_obs_km"], float),
        "main": np.asarray(c["main_cont_obs_km"], float),
        "seekers": np.asarray(c["seekers_obs_km"], float),
        "clutter": [np.asarray(x, float) for x in c["clutter_post_km"]],
        "windows": c["windows"],
    }


def style(ax):
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.5)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#262626")
        s.set_linewidth(0.7)
    ax.tick_params(which="both", direction="in", top=True, right=True,
                   color="#262626", length=3.0, width=0.6)


def panel(key, d, n_win=6):
    w0 = d["windows"]["0"][key]
    mother, main, seekers, clutter = d["mother"], d["main"], d["seekers"], d["clutter"]

    fig = plt.figure(figsize=(4.5, 5.0), facecolor="white")
    ax = fig.add_axes((0.145, 0.115, 0.835, 0.865))
    style(ax)

    # 背景杂波：窗口内 6 帧逐帧配色
    for fi in range(min(n_win, len(clutter))):
        xy = clutter[fi]
        ax.scatter(xy[:, 0], xy[:, 1], marker="+", s=12,
                   c=CLUTTER_COLORS[fi % len(CLUTTER_COLORS)],
                   linewidths=0.55, alpha=0.85, zorder=2)

    # 子导引头参考轨迹（窗口 6 帧）
    for i in range(seekers.shape[0]):
        ax.plot(seekers[i, :n_win, 0], seekers[i, :n_win, 1], color=GUIDE, lw=0.8,
                linestyle=(0, (3.0, 2.4)), zorder=3)
        ax.scatter(seekers[i, :n_win, 0], seekers[i, :n_win, 1], marker="o", s=7,
                   facecolors="none", edgecolors="#666666", linewidths=0.55, zorder=3.4)

    # 原航迹：母弹（1–10 帧）+ 主弹体持续跟踪（11–21 帧）
    traj = np.vstack([mother, main])
    ax.plot(mother[:, 0], mother[:, 1], color=INK, lw=2.0, zorder=6)
    ax.scatter(mother[:, 0], mother[:, 1], c=INK, s=16, edgecolors="white",
               linewidths=0.5, zorder=7)
    ax.plot(main[:, 0], main[:, 1], color=INK, lw=2.0, zorder=6)
    ax.scatter(main[:, 0], main[:, 1], facecolors="white", edgecolors=INK, s=13,
               linewidths=0.9, zorder=7)

    # 分离瞬间
    ax.scatter([mother[-1, 0]], [mother[-1, 1]], marker="*", s=150, c=FIRST,
               edgecolors=INK, linewidths=0.5, zorder=9)

    # 漏批子导引头
    for tid in w0["missed"]:
        ax.plot(seekers[tid, :n_win, 0], seekers[tid, :n_win, 1], color=MISS, lw=2.6,
                linestyle=(0, (1.2, 1.6)), zorder=4.5)

    # 虚假起批航迹（含跨目标误联）
    for pts in w0["fp_tracks_km"]:
        p = np.asarray(pts, float)
        ax.plot(p[:, 0], p[:, 1], linestyle=(0, (4.2, 2.0)), color=FP, lw=1.35,
                marker="s", markersize=3.5, markerfacecolor="white",
                markeredgecolor=FP, markeredgewidth=0.85, zorder=8)

    # 真实起批航迹
    for pts in w0["tp_tracks_km"]:
        p = np.asarray(pts, float)
        ax.plot(p[:, 0], p[:, 1], color=TP, lw=1.8, marker="o", markersize=3.8,
                markerfacecolor=TP, markeredgecolor="white", markeredgewidth=0.5, zorder=8.5)

    ax.set(xlim=(14, 66), ylim=(23, 83), aspect="equal",
           xlabel="X (km)", ylabel="Y (km)")
    ax.set_xticks((20, 30, 40, 50, 60))
    ax.set_yticks((30, 40, 50, 60, 70, 80))
    return fig, w0


def legend_figure():
    fig = plt.figure(figsize=(7.2, 1.15), facecolor="white")
    handles = [
        Line2D([], [], color=TP, lw=1.8, marker="o", markersize=4.6,
               markerfacecolor=TP, markeredgecolor="white", label="真实起批航迹"),
        Line2D([], [], color=FP, lw=1.35, linestyle=(0, (4.2, 2.0)), marker="s",
               markersize=4.0, markerfacecolor="white", markeredgecolor=FP,
               label="虚假起批航迹"),
        Line2D([], [], color=MISS, lw=2.6, linestyle=(0, (1.2, 1.6)), label="漏批起批真实航迹"),
        Line2D([], [], color=INK, lw=2.0, marker="o", markersize=4.4,
               markerfacecolor=INK, markeredgecolor="white",
               label="原航迹（母弹＋主弹体，持续跟踪）"),
        Line2D([], [], marker="o", color="none", markerfacecolor="none",
               markeredgecolor="#666666", markersize=5.0, label="导引头量测点"),
    ]
    handles += [
        Line2D([], [], marker="+", color="none", markeredgecolor=CLUTTER_COLORS[f],
               markersize=6.5, markeredgewidth=1.0, label=f"杂波 $T_{{{f + 1}}}$")
        for f in range(6)
    ]
    leg = fig.legend(handles=handles, loc="center", ncol=6, frameon=True, fancybox=False,
                     edgecolor="#262626", framealpha=1.0, facecolor="white",
                     fontsize=8.2, handlelength=2.0, columnspacing=1.3,
                     handletextpad=0.5, borderpad=0.5)
    leg.get_frame().set_linewidth(0.7)
    return fig


if __name__ == "__main__":
    rc()
    d = load()
    summary = {}
    for key, stem in METHODS:
        fig, w0 = panel(key, d)
        for ext in ("png", "pdf"):
            fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=600, bbox_inches="tight",
                        pad_inches=0.05, facecolor="white")
        plt.close(fig)
        summary[key] = {"tp": w0["tp"], "fp_disp": w0["fp_disp"],
                        "fp_all": w0["fp_all"], "missed": w0["missed"]}
        print(f"{stem}: tp={w0['tp']} fp_disp={w0['fp_disp']} fp_all={w0['fp_all']} "
              f"missed={w0['missed']}")
    fig = legend_figure()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig7_legend.{ext}", dpi=600, bbox_inches="tight",
                    pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False))
