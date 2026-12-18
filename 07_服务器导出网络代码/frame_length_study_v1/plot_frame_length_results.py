"""Plot publication-ready figures (600 DPI PNG + vector PDF) for the M = 3..8 frame-length ablation study.

Reads `results/frame_length_summary.json` produced by `run_frame_length_study.py summarize`
and outputs:
  - figures/fig_frame_pt.png/.pdf          (正确起批率 Pt vs 起始帧数 M)
  - figures/fig_frame_pf.png/.pdf          (误起批率 Pf vs 起始帧数 M)
  - figures/fig_frame_cand_ta.png/.pdf     (平均候选数与平均单场景耗时 Ta vs 起始帧数 M)
  - figures/fig_frame_overview_2x2.png/.pdf (四联总览图，方便快速审阅)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SUMMARY_PATH = HERE / "results" / "frame_length_summary.json"
OUT_DIR = HERE / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimSun", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#262626",
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "#262626",
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "figure.dpi": 200,
})


def style_axes(ax):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#262626")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(which="both", direction="in", top=True, right=True, color="#262626")
    ax.grid(True, linestyle="-", color="#DFDFDF", linewidth=0.55)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / (stem + '.png')}")


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing {SUMMARY_PATH}; run `run_frame_length_study.py summarize` first.")
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    frames = sorted(int(k) for k in data.keys())
    x = np.array(frames, dtype=int)

    styles = [
        ("STCGR_Net", "STCGR-Net", "#0D4D93", "o", "-"),
        ("TTGN",      "TTGN-greedy", "#7D9B76", "s", "--"),
        ("Logic",     "Logic", "#D95319", "*", ":"),
    ]

    # 1. Pt vs M
    fig, ax = plt.subplots(figsize=(4.4, 3.2), facecolor="white")
    style_axes(ax)
    if 6 in frames:
        ax.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
    for key, label, color, marker, ls in styles:
        if all(key in data[str(m)]["methods"] for m in frames):
            y = [data[str(m)]["methods"][key]["pooled"]["Pt"] for m in frames]
            ax.plot(x, y, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=1.5, markersize=5.5, markerfacecolor="white", markeredgewidth=1.2)
    ax.set_xlabel("起始帧数 $M$")
    ax.set_ylabel("正确起批率 $P_t$ (%)")
    ax.set_xticks(x)
    ax.legend(loc="lower right")
    save_fig(fig, "fig_frame_pt")

    # 2. Pf vs M
    fig, ax = plt.subplots(figsize=(4.4, 3.2), facecolor="white")
    style_axes(ax)
    if 6 in frames:
        ax.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
    for key, label, color, marker, ls in styles:
        if all(key in data[str(m)]["methods"] for m in frames):
            y = [data[str(m)]["methods"][key]["pooled"]["Pf"] for m in frames]
            ax.plot(x, y, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=1.5, markersize=5.5, markerfacecolor="white", markeredgewidth=1.2)
    ax.set_xlabel("起始帧数 $M$")
    ax.set_ylabel("误起批率 $P_f$ (%)")
    ax.set_xticks(x)
    ax.legend(loc="upper right")
    save_fig(fig, "fig_frame_pf")

    # 3. Candidate count & Ta vs M (dual axis)
    fig, ax1 = plt.subplots(figsize=(4.8, 3.2), facecolor="white")
    style_axes(ax1)
    cands = [data[str(m)]["methods"]["STCGR_Net"]["pooled"]["candidates_mean"] for m in frames]
    tas = [data[str(m)]["methods"]["STCGR_Net"]["pooled"]["Ta_s"] * 1e3 for m in frames]
    if 6 in frames:
        ax1.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
    bars = ax1.bar(x, cands, width=0.45, color="#8FAADC", edgecolor="#0D4D93", linewidth=0.8, alpha=0.75, label="平均候选数")
    ax1.set_xlabel("起始帧数 $M$")
    ax1.set_ylabel("单场景平均候选数量", color="#0D4D93")
    ax1.set_xticks(x)
    ax2 = ax1.twinx()
    line = ax2.plot(x, tas, color="#C0392B", marker="D", linewidth=1.6, markersize=5.5,
                    markerfacecolor="white", markeredgewidth=1.2, label="STCGR-Net 平均耗时 $T_a$")
    ax2.set_ylabel("平均计算耗时 $T_a$ (ms)", color="#C0392B")
    ax2.tick_params(direction="in", color="#262626")
    handles = [bars, line[0]]
    labels = ["单场景平均候选数", "STCGR-Net 平均耗时 $T_a$"]
    ax1.legend(handles, labels, loc="upper left")
    save_fig(fig, "fig_frame_cand_ta")

    # 4. 2x2 overview
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), facecolor="white")
    for ax in axes.flat:
        style_axes(ax)
        if 6 in frames:
            ax.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
        ax.set_xticks(x)
        ax.set_xlabel("起始帧数 $M$")

    for key, label, color, marker, ls in styles:
        if all(key in data[str(m)]["methods"] for m in frames):
            pts = [data[str(m)]["methods"][key]["pooled"]["Pt"] for m in frames]
            pfs = [data[str(m)]["methods"][key]["pooled"]["Pf"] for m in frames]
            axes[0, 0].plot(x, pts, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.5, markersize=5.2, markerfacecolor="white")
            axes[0, 1].plot(x, pfs, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.5, markersize=5.2, markerfacecolor="white")
    axes[0, 0].set_ylabel("正确起批率 $P_t$ (%)")
    axes[0, 0].legend(loc="lower right")
    axes[0, 1].set_ylabel("误起批率 $P_f$ (%)")
    axes[0, 1].legend(loc="upper right")

    axes[1, 0].bar(x, cands, width=0.5, color="#8FAADC", edgecolor="#0D4D93", linewidth=0.8)
    axes[1, 0].set_ylabel("单场景平均候选数量")
    for xi, ci in zip(x, cands):
        axes[1, 0].text(xi, ci, f"{ci:.0f}", ha="center", va="bottom", fontsize=8.2)

    axes[1, 1].plot(x, tas, color="#C0392B", marker="D", linewidth=1.6, markersize=5.5, markerfacecolor="white")
    axes[1, 1].set_ylabel("STCGR-Net 平均耗时 $T_a$ (ms)")
    for xi, ti in zip(x, tas):
        axes[1, 1].text(xi, ti, f"{ti:.1f}", ha="center", va="bottom", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig_frame_overview_2x2")


if __name__ == "__main__":
    main()
