"""Plot publication-ready figures (600 DPI PNG + vector PDF) for the M = 3..8 frame-length ablation study.

Reads:
  - `results/frame_length_summary.json`
  - `results/frontend_ttgn_only.json` (optional, enables frontend-specific mechanism figures)

Outputs (600 DPI PNG + vector PDF in `figures/`):
  - fig_frame_pt.*               (正确起批率 Pt vs 起始帧数 M)
  - fig_frame_pf.*               (误起批率 Pf vs 起始帧数 M)
  - fig_frame_cand_ta.*          (单场景平均候选数与平均耗时 Ta 双轴图)
  - fig_frame_overview_2x2.*     (四联总览图)
  - fig_frontend_cand_vs_scene.* (纯前端 TTGN 单候选判别 vs 场景起批对比机理图)
  - fig_frame_fp_breakdown.*     (虚假起批构成：纯杂波 / 目标-杂波混合 / 跨目标误联)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SUMMARY_PATH = HERE / "results" / "frame_length_summary.json"
FRONTEND_PATH = HERE / "results" / "frontend_ttgn_only.json"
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
    "legend.fontsize": 8.6,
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


def export_frontend_csv(front_rows: list[dict]) -> None:
    out_csv = HERE / "results" / "frontend_ttgn_only.csv"
    csv_rows = []
    for r in front_rows:
        v = r["val_balanced"]
        c = r["test_candidate_pool"]
        b = r["test_ttgn_binary"]
        g = r["test_ttgn_greedy"]
        csv_rows.append(dict(
            num_frames=r["M"],
            observation_span_s=r["span_s"],
            best_epoch=r["best_epoch"],
            threshold=round(r["threshold"], 4),
            val_loss=round(v["val_loss"], 4),
            val_Pt_pct=round(v["Pt"], 2),
            val_Pf_pct=round(v["Pf"], 2),
            val_F1_pct=round(v["F1"], 2),
            test_cands_mean=round(c["cands_mean"], 2),
            test_pos_ratio_pct=round(c["pos_ratio_pct"], 2),
            test_roc_auc=round(c["roc_auc"], 4),
            test_neg_reject_pct=round(c["neg_reject_rate_pct"], 2),
            test_kept_mean=round(c["kept_mean"], 2),
            binary_Pt_pct=round(b["Pt"], 2),
            binary_Pf_pct=round(b["Pf"], 2),
            binary_F1_pct=round(b["F1"], 2),
            binary_switch=b["switch"],
            binary_mixed=b["mixed"],
            binary_clutter=b["clutter"],
            greedy_Pt_pct=round(g["Pt"], 2),
            greedy_Pf_pct=round(g["Pf"], 2),
            greedy_F1_pct=round(g["F1"], 2),
            greedy_Ta_ms=round(g["Ta_ms"], 2),
            greedy_switch=g["switch"],
            greedy_mixed=g["mixed"],
            greedy_clutter=g["clutter"],
        ))
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Saved {out_csv}")


def plot_frontend_mechanism(data: dict, front_rows: list[dict]) -> None:
    """Two-panel mechanism plot:
      (a) Single-candidate F1 (balanced val) vs Scene-level F1 (TTGN-greedy & STCGR-Net)
      (b) Test candidate pool growth & post-threshold false candidates (kept switch+mixed vs clutter)
    """
    x = np.array([r["M"] for r in front_rows], dtype=int)
    val_f1 = [r["val_balanced"]["F1"] for r in front_rows]
    tg_f1 = [r["test_ttgn_greedy"]["F1"] for r in front_rows]
    st_f1 = [data[str(m)]["methods"]["STCGR_Net"]["pooled"]["F1"] for m in x]

    kept_mean = [r["test_candidate_pool"]["kept_mean"] for r in front_rows]
    pos_ratio = [r["test_candidate_pool"]["pos_ratio_pct"] for r in front_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), facecolor="white")

    # Panel (a): Candidate-level vs Scene-level F1
    style_axes(ax1)
    ax1.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
    ax1.plot(x, val_f1, label="TTGN 单候选分类（均衡验证集 $F_1$）", color="#8E44AD", marker="^",
             linestyle="-.", linewidth=1.5, markersize=5.6, markerfacecolor="white", markeredgewidth=1.2)
    ax1.plot(x, st_f1, label="STCGR-Net（场景级起批 $F_1$）", color="#0D4D93", marker="o",
             linestyle="-", linewidth=1.6, markersize=5.6, markerfacecolor="white", markeredgewidth=1.2)
    ax1.plot(x, tg_f1, label="TTGN-greedy（纯前端场景起批 $F_1$）", color="#5F8D57", marker="s",
             linestyle="--", linewidth=1.5, markersize=5.4, markerfacecolor="white", markeredgewidth=1.2)
    ax1.set_xlabel("起始帧数 $M$")
    ax1.set_ylabel("$F_1$ 指标 (%)")
    ax1.set_xticks(x)
    ax1.set_ylim(70, 100.5)
    ax1.set_title("(a) 单候选判别力与真实场景起批性能对比", fontsize=10.2, pad=7)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel (b): Post-threshold kept candidates & positive ratio dilution
    style_axes(ax2)
    ax2.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.35)
    bars = ax2.bar(x, kept_mean, width=0.46, color="#F0B27A", edgecolor="#B9770E", linewidth=0.85,
                   alpha=0.85, label="通过 TTGN 阈值平均候选数")
    ax2.set_xlabel("起始帧数 $M$")
    ax2.set_ylabel("单场景过阈值候选数（条）", color="#9C640C")
    ax2.set_xticks(x)
    ax2.set_ylim(0, 82.0)
    for xi, ki in zip(x, kept_mean):
        ax2.annotate(f"{ki:.1f}", (xi, ki), xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.0, color="#7E5109")

    ax2r = ax2.twinx()
    line = ax2r.plot(x, pos_ratio, color="#1F618D", marker="D", linewidth=1.6, markersize=5.2,
                     markerfacecolor="white", markeredgewidth=1.2, label="候选池真航迹占比 (%)")
    ax2r.set_ylabel("候选池正样本占比 (%)", color="#1F618D")
    ax2r.set_ylim(0, 10.5)
    ax2r.tick_params(direction="in", color="#262626")
    ax2.set_title("(b) 候选池正样本稀释与前端过阈值竞争压力", fontsize=10.2, pad=7)
    ax2.legend([bars, line[0]], ["通过 TTGN 阈值平均候选数", "候选池正样本占比 (%)"],
               loc="upper right", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_frontend_cand_vs_scene")


def plot_fp_breakdown(data: dict) -> None:
    """Stacked bar chart of false initiation breakdown (switch / mixed / clutter) for TTGN-greedy vs STCGR-Net."""
    frames = sorted(int(k) for k in data.keys())
    x = np.array(frames, dtype=int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), facecolor="white")
    specs = [
        (ax1, "TTGN", "(a) 纯前端 TTGN-greedy 虚假起批构成（500 场景累计）"),
        (ax2, "STCGR_Net", "(b) 完整 STCGR-Net 虚假起批构成（500 场景累计）"),
    ]
    c_sw, c_mx, c_cl = "#2E6B9E", "#E67E22", "#95A5A6"

    for ax, key, title in specs:
        style_axes(ax)
        sw = np.array([data[str(m)]["methods"][key]["pooled"]["switch"] for m in frames])
        mx = np.array([data[str(m)]["methods"][key]["pooled"]["mixed"] for m in frames])
        cl = np.array([data[str(m)]["methods"][key]["pooled"]["clutter"] for m in frames])
        tot = sw + mx + cl

        ax.bar(x, sw, width=0.52, color=c_sw, edgecolor="#1B4F72", linewidth=0.6, label="跨目标误联 (Switch)")
        ax.bar(x, mx, width=0.52, bottom=sw, color=c_mx, edgecolor="#A04000", linewidth=0.6, label="目标-杂波混合 (Mixed)")
        ax.bar(x, cl, width=0.52, bottom=sw + mx, color=c_cl, edgecolor="#5D6D7E", linewidth=0.6, label="纯杂波串接 (Clutter)")
        if 6 in frames:
            ax.axvline(6, color="#0D4D93", linestyle="--", linewidth=0.9, alpha=0.4)
        ax.set_xlabel("起始帧数 $M$")
        ax.set_ylabel("累计虚假起批数（条）")
        ax.set_xticks(x)
        ax.set_title(title, fontsize=9.8, pad=7)
        ax.set_ylim(0, tot.max() * 1.15)
        for xi, ti in zip(x, tot):
            ax.annotate(f"{ti}", (xi, ti), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.2)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig_frame_fp_breakdown")


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing {SUMMARY_PATH}; run `run_frame_length_study.py summarize` first.")
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    frames = sorted(int(k) for k in data.keys())
    x = np.array(frames, dtype=int)

    styles = [
        ("STCGR_Net", "STCGR-Net", "#0D4D93", "o", "-"),
        ("TTGN",      "TTGN-greedy", "#5F8D57", "s", "--"),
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
    ax1.legend([bars, line[0]], ["单场景平均候选数", "STCGR-Net 平均耗时 $T_a$"], loc="upper left")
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
    axes[1, 0].set_ylim(0, max(cands) * 1.15)
    for xi, ci in zip(x, cands):
        axes[1, 0].annotate(f"{ci:.0f}", (xi, ci), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.4)

    axes[1, 1].plot(x, tas, color="#C0392B", marker="D", linewidth=1.6, markersize=5.5, markerfacecolor="white", markeredgewidth=1.2)
    axes[1, 1].set_ylabel("STCGR-Net 平均耗时 $T_a$ (ms)")
    axes[1, 1].set_ylim(45, max(tas) * 1.15)
    for xi, ti in zip(x, tas):
        axes[1, 1].annotate(f"{ti:.1f}", (xi, ti), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "fig_frame_overview_2x2")

    # 5. FP breakdown
    plot_fp_breakdown(data)

    # 6. Frontend single-candidate vs scene-level mechanism
    if FRONTEND_PATH.exists():
        front_rows = json.loads(FRONTEND_PATH.read_text(encoding="utf-8"))
        export_frontend_csv(front_rows)
        plot_frontend_mechanism(data, front_rows)


if __name__ == "__main__":
    main()
