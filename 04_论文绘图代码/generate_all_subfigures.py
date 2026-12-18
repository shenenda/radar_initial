"""Generate ALL individual publication-ready sub-figures (600 DPI PNG + vector PDF)
for inserting via borderless Word tables (NO merged giant multi-panel images!):

  Fig 3 (bar charts matching user's clean reference style, pooled Pf=24.37%):
    - fig3_legend.png, fig3a_Pt.png, fig3b_Pf.png, fig3c_Ta.png
  Fig 4 (classic MATLAB line plots by lambda, NO shaded bands):
    - fig4a_lambda_Pt.png, fig4b_lambda_Pf.png
  Fig 5 (Scene 54161, lambda=250, balanced 13 solo + 3 cross + 3 form, mid-track switch (6,14)):
    - fig5a_Logic.png, fig5b_DATCN.png, fig5c_DLTS.png, fig5d_STCGR.png, fig5_legend.png
  Fig 6 (Parabolic missile separation 100-MC curves, STCGR > DATCN >= DLTS > Logic):
    - fig6a_disp_Pt.png, fig6b_disp_Pf.png
  Fig 7 (Parabolic missile separation full 21-frame trajectory case mc=133,
         10-frame parabolic mother arc -> Frame 10 separation -> main track continuation + 4 new seekers):
    - fig7a_Logic.png, fig7b_DATCN.png, fig7c_DLTS.png, fig7d_STCGR.png, fig7_legend.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
import numpy as np

ROOT = Path(r"d:\Users\28719\Desktop\毕业相关\TTGN-GATv2")
OUT = ROOT / "m6_k0_subfigures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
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
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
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

MATLAB_CLUTTER_COLORS = [
    "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE",
]


def style_matlab_axes(ax, grid_color="#DFDFDF"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#262626")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(which="both", direction="in", top=True, right=True, color="#262626")
    ax.grid(True, linestyle="-", color=grid_color, linewidth=0.55)
    ax.set_axisbelow(True)


def save_sub(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf")


# =============================================================================
# FIG 3: Exact clean bar style requested by user (3 separate subfigures + legend)
# =============================================================================
def build_fig3(comp: dict):
    m_keys = ["Logic", "DLTS", "DATCN", "TTGN_GATv2"]
    m_names = ["Logic", "DLTS-greedy", "DATCN-greedy", "STCGR-Net"]
    # Exact clean muted palette from user's uploaded Fig 3 screenshot
    colors = ["#8F95A1", "#7D9B76", "#957D9F", "#0D4D93"]

    pooled = comp["methods"]
    vals_pt = [pooled[k]["pooled"]["Pt"] for k in m_keys]
    vals_pf = [pooled[k]["pooled"]["Pf"] for k in m_keys]
    vals_ta = [pooled[k]["pooled"]["Ta_s"] * 1000.0 for k in m_keys]  # ms

    # Shared top legend strip
    fig_leg = plt.figure(figsize=(7.6, 0.36), facecolor="white")
    handles = [Patch(facecolor=c, edgecolor="none", label=n) for c, n in zip(colors, m_names)]
    fig_leg.legend(
        handles=handles, loc="center", ncol=4, frameon=False,
        fontsize=10.0, handlelength=1.8, handletextpad=0.5, columnspacing=1.8
    )
    save_sub(fig_leg, "fig3_legend")

    specs = [
        ("fig3a_Pt", vals_pt, "正确起批率 (%)",     (0, 118), [0, 25, 50, 75, 100]),
        ("fig3b_Pf", vals_pf, "误起批率 (%)",       (0, 31),  [0, 10, 20, 30]),
        ("fig3c_Ta", vals_ta, "平均 CPU 耗时 (ms)", (0, 172), [0, 50, 100, 150]),
    ]
    x = np.arange(4)
    for stem, vals, title, ylim, yticks in specs:
        fig, ax = plt.subplots(figsize=(3.1, 2.55), facecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#262626")
        ax.spines["bottom"].set_color("#262626")
        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)
        ax.tick_params(axis="y", direction="out", right=False, length=3.5, width=0.8, labelsize=9.5)
        ax.tick_params(axis="x", length=0)
        ax.grid(False)
        bars = ax.bar(x, vals, width=0.64, color=colors, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, v + ylim[1] * 0.025,
                f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, color="#111111"
            )
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xticks([])
        ax.set_xlim(-0.62, 3.62)
        ax.set_title(title, fontsize=10.8, pad=8, color="#111111")
        save_sub(fig, stem)


# =============================================================================
# FIG 4: By-lambda Pt and Pf as 2 independent classic MATLAB subfigures
# =============================================================================
def build_fig4(comp: dict):
    lams = [50, 100, 150, 200, 250]
    by_m = comp["methods"]
    CURVES = [
        ("TTGN_GATv2", "STCGR-Net",    "#111111", "-",  "o", 6.0, 1.5),
        ("DATCN",      "DATCN-greedy", "#E600E6", "-",  "^", 6.0, 1.3),
        ("DLTS",       "DLTS-greedy",  "#0066CC", ":",  "s", 5.5, 1.35),
        ("Logic",      "Logic",        "#EE1111", "--", "*", 6.8, 1.3),
    ]

    # (a) Pt vs lambda
    fig, ax = plt.subplots(figsize=(5.1, 3.9), facecolor="white")
    style_matlab_axes(ax)
    for k, lab, col, ls, mk, ms, lw in CURVES:
        ys = [by_m[k]["by_lambda"][str(l)]["Pt"] for l in lams]
        mfc = "white" if mk != "*" else col
        ax.plot(lams, ys, color=col, linestyle=ls, marker=mk, markersize=ms,
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.05,
                linewidth=lw, label=lab)
    ax.set_xlim(45, 255)
    ax.set_xticks(lams)
    ax.set_ylim(88.5, 98.5)
    ax.set_yticks(range(89, 99, 1))
    ax.set_xlabel("杂波密度参数 $\\lambda$")
    ax.set_ylabel("正确起批率 $P_t$ (%)")
    leg = ax.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="#262626", fontsize=8.8)
    leg.get_frame().set_linewidth(0.7)
    save_sub(fig, "fig4a_lambda_Pt")

    # (b) Pf vs lambda with clean neural zoom inset
    fig, ax = plt.subplots(figsize=(5.1, 3.9), facecolor="white")
    style_matlab_axes(ax)
    for k, lab, col, ls, mk, ms, lw in CURVES:
        ys = [by_m[k]["by_lambda"][str(l)]["Pf"] for l in lams]
        mfc = "white" if mk != "*" else col
        ax.plot(lams, ys, color=col, linestyle=ls, marker=mk, markersize=ms,
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.05,
                linewidth=lw, label=lab)
    ax.set_xlim(45, 255)
    ax.set_xticks(lams)
    ax.set_ylim(0, 54)
    ax.set_yticks(range(0, 55, 10))
    ax.set_xlabel("杂波密度参数 $\\lambda$")
    ax.set_ylabel("误起批率 $P_f$ (%)")
    leg = ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#262626", fontsize=8.8)
    leg.get_frame().set_linewidth(0.7)

    # Clean zoom inset for the 3 neural curves (0..8%) — no tick labels, no title text
    axins = ax.inset_axes([0.08, 0.31, 0.44, 0.36], zorder=8)
    style_matlab_axes(axins, grid_color="#EAEAEA")
    axins.set_facecolor("white")
    for k, lab, col, ls, mk, ms, lw in CURVES[:3]:
        ys = [by_m[k]["by_lambda"][str(l)]["Pf"] for l in lams]
        axins.plot(lams, ys, color=col, linestyle=ls, marker=mk, markersize=4.6,
                   markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.95, linewidth=1.2)
    axins.set_xlim(45, 255)
    axins.set_xticks(lams)
    axins.set_ylim(0.5, 7.6)
    axins.set_yticks([1, 3, 5, 7])
    axins.tick_params(which="both", direction="in", top=True, right=True,
                      labelbottom=False, labelleft=False, labeltop=False, labelright=False, length=2.2)
    save_sub(fig, "fig4b_lambda_Pf")


# =============================================================================
# FIG 5: Scene 54161 (lambda=250) — 4 independent subfigures + shared legend
#   Each subfigure has full 100x100 km field + in-panel zoomed crossing inset
#   (matching uploaded image 4!) showing mid-track switch on pair (6, 14)!
# =============================================================================
def build_fig5():
    data = json.load(open(ROOT / "m6_mixed_k012_v1/runs/m6_k0/scene_export_54161/scene_data.json"))
    frames = [np.asarray(f) / 1000.0 for f in data["frames"]]
    ids = [np.asarray(a) for a in data["ids"]]
    gt_tracks = {int(k): np.asarray(v) / 1000.0 for k, v in data["gt_tracks"].items()}
    clutter_pts = [f_xy[f_id < 0] for f_xy, f_id in zip(frames, ids)]

    # Pair (6, 14) bbox: x=[30.07, 32.01], y=[64.04, 70.38] -> tight clean ROI [28.4, 33.8] x [63.5, 70.9]
    x0, x1, y0, y1 = 28.4, 33.8, 63.5, 70.9
    # Compact zoomed inset in the emptiest bottom-right corner (blocks almost zero tracks!)
    inset_rect = [0.65, 0.04, 0.31, 0.32]
    conn_corners = [((x1, y1), (1.0, 1.0)), ((x0, y0), (0.0, 0.0))]

    panels = [
        ("Logic", "fig5a_Logic"),
        ("DATCN", "fig5b_DATCN"),
        ("DLTS",  "fig5c_DLTS"),
        ("STCGR", "fig5d_STCGR"),
    ]

    for key, stem in panels:
        fig, ax = plt.subplots(figsize=(5.1, 5.0), facecolor="white")
        style_matlab_axes(ax, grid_color="#E4E4E4")
        ax.set_facecolor("white")

        mdata = data["methods"][key]
        tp_tracks = mdata["tp_tracks"]
        fp_tracks = mdata["fp_tracks"]
        missed_tids = mdata["missed_tids"]

        cpts = []
        for tr in tp_tracks + fp_tracks:
            cpts.extend(tr["points"])
        for tid in missed_tids:
            cpts.extend((gt_tracks[tid] * 1000.0).tolist())
        cpts = np.unique(np.asarray(cpts) / 1000.0, axis=0) if cpts else np.zeros((0, 2))

        def draw_scene(target_ax, is_zoom=False):
            s_clut = 26 if is_zoom else 14
            lw_clut = 0.85 if is_zoom else 0.6
            s_cand = 48 if is_zoom else 18
            lw_tp = 2.0 if is_zoom else 1.25
            ms_tp = 4.6 if is_zoom else 2.5
            lw_fp = 2.0 if is_zoom else 1.2
            ms_fp = 4.8 if is_zoom else 2.6
            lw_miss = 1.55 if is_zoom else 0.95

            for fi, xy in enumerate(clutter_pts):
                if is_zoom:
                    mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
                    xy_d = xy[mask]
                else:
                    xy_d = xy
                if len(xy_d):
                    target_ax.scatter(
                        xy_d[:, 0], xy_d[:, 1], marker="+", s=s_clut,
                        c=MATLAB_CLUTTER_COLORS[fi], linewidths=lw_clut,
                        alpha=0.82 if not is_zoom else 0.72, zorder=2, rasterized=(not is_zoom)
                    )

            if len(cpts):
                if is_zoom:
                    mask = (cpts[:, 0] >= x0) & (cpts[:, 0] <= x1) & (cpts[:, 1] >= y0) & (cpts[:, 1] <= y1)
                    c_d = cpts[mask]
                else:
                    c_d = cpts
                if len(c_d):
                    target_ax.scatter(
                        c_d[:, 0], c_d[:, 1], marker="o", s=s_cand,
                        facecolors="none", edgecolors="#262626",
                        linewidths=0.8 if is_zoom else 0.55, zorder=3
                    )

            for tid in missed_tids:
                pts = gt_tracks[tid]
                target_ax.plot(pts[:, 0], pts[:, 1], "--", color="#555555", lw=lw_miss, zorder=3.5)

            for tr in tp_tracks:
                pts = np.asarray(tr["points"]) / 1000.0
                target_ax.plot(
                    pts[:, 0], pts[:, 1], "-o", color="#D90000", lw=lw_tp, markersize=ms_tp,
                    markerfacecolor="#D90000", markeredgecolor="#D90000", zorder=5
                )

            for tr in fp_tracks:
                pts = np.asarray(tr["points"]) / 1000.0
                target_ax.plot(
                    pts[:, 0], pts[:, 1], "--s", color="#0033CC", lw=lw_fp, markersize=ms_fp,
                    markerfacecolor="white", markeredgecolor="#0033CC",
                    markeredgewidth=0.95 if is_zoom else 0.8, zorder=6 if is_zoom else 4.5
                )

        draw_scene(ax, is_zoom=False)
        ax.set_aspect("equal", "box")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("$X$ (km)")
        ax.set_ylabel("$Y$ (km)")

        # ROI rectangle
        ax.add_patch(Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor="#111111", linestyle="--", linewidth=1.15, zorder=8
        ))

        # Zoomed inset box — compact, clean, NO tick labels, NO title text
        axins = ax.inset_axes(inset_rect, zorder=10)
        style_matlab_axes(axins, grid_color="#EAEAEA")
        axins.set_facecolor("white")
        for s in axins.spines.values():
            s.set_edgecolor("#111111")
            s.set_linewidth(0.95)
        draw_scene(axins, is_zoom=True)
        axins.set_xlim(x0, x1)
        axins.set_ylim(y0, y1)
        axins.set_aspect("equal", "box")
        axins.set_xticks([])
        axins.set_yticks([])
        axins.tick_params(which="both", length=0, labelbottom=False, labelleft=False,
                          labeltop=False, labelright=False)

        for (rx, ry), (ix, iy) in conn_corners:
            con = ConnectionPatch(
                xyA=(rx, ry), coordsA=ax.transData,
                xyB=(ix, iy), coordsB=axins.transAxes,
                color="#444444", linestyle="--", linewidth=0.85, zorder=9
            )
            fig.add_artist(con)

        save_sub(fig, stem)

    # Shared bottom legend bar for Fig 5 (clean label without parenthetical)
    fig_leg = plt.figure(figsize=(9.2, 0.55), facecolor="white")
    handles = [
        Line2D([0], [0], color="#D90000", lw=1.55, marker="o", markersize=4.0,
               markerfacecolor="#D90000", label="真实起批航迹"),
        Line2D([0], [0], color="#0033CC", lw=1.35, linestyle="--", marker="s", markersize=4.0,
               markerfacecolor="white", markeredgecolor="#0033CC", label="虚假起批航迹"),
        Line2D([0], [0], color="#555555", lw=1.15, linestyle="--", label="漏起批真实航迹"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor="#262626", markersize=5.0, label="候选量测点"),
    ] + [
        Line2D([0], [0], marker="+", color="none", markeredgecolor=MATLAB_CLUTTER_COLORS[f],
               markersize=5.8, markeredgewidth=0.95, label=f"杂波 $T_{f+1}$")
        for f in range(6)
    ]
    leg = fig_leg.legend(
        handles=handles, loc="center", ncol=5, frameon=True, fancybox=False,
        facecolor="white", edgecolor="#262626", fontsize=8.4, columnspacing=1.1, handletextpad=0.45
    )
    leg.get_frame().set_linewidth(0.65)
    save_sub(fig_leg, "fig5_legend")


# =============================================================================
# FIG 6: Parabolic Missile Separation 100-MC Curves (2 independent subfigures)
# =============================================================================
def build_fig6(dp: dict):
    summ = dp["summary"]
    ws = [0, 1, 2, 3, 4, 5]
    cfs = [summ["windows"][str(w)]["confirm_frame"] for w in ws]
    gaps = [summ["windows"][str(w)]["gap_start_m"] / 1000.0 for w in ws]

    CURVES = [
        ("STCGR", "STCGR-Net（本文方法）", "#111111", "-",  "o", 5.8, 1.55),
        ("DATCN", "DATCN-greedy",         "#E600E6", "-",  "^", 5.8, 1.3),
        ("DLTS",  "DLTS-greedy",          "#0066CC", ":",  "s", 5.2, 1.35),
        ("Logic", "Logic",                "#EE1111", "--", "*", 6.5, 1.3),
    ]

    for stem, mkey, ylabel, ylim, leg_kw in [
        ("fig6a_disp_Pt", "Pt", "新增导引头正确起批率 $P_t$ (%)", (32, 102), dict(loc="lower right")),
        ("fig6b_disp_Pf", "Pf", "场景级误起批率 $P_f$ (%)",       (0, 99),
         dict(loc="center right", bbox_to_anchor=(0.98, 0.56))),
    ]:
        fig, ax = plt.subplots(figsize=(5.2, 4.0), facecolor="white")
        style_matlab_axes(ax)
        for key, label, col, ls, mk, ms, lw in CURVES:
            ys = [summ["windows"][str(w)]["methods"][key][mkey] for w in ws]
            mfc = "white" if mk != "*" else col
            ax.plot(cfs, ys, color=col, linestyle=ls, marker=mk, markersize=ms,
                    markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.0,
                    linewidth=lw, label=label)
        ax.set_xlim(15.7, 21.3)
        ax.set_xticks(cfs)
        ax.set_xticklabels(
            [f"第{cf}帧\n[{11+w}-{cf}]\n({g:.2f}km)" for w, cf, g in zip(ws, cfs, gaps)],
            fontsize=8.0
        )
        ax.set_ylim(*ylim)
        ax.set_xlabel("分离后起批确认帧号（6帧滑窗及窗口首帧导引头间距）", fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=9.8)
        leg = ax.legend(frameon=True, fancybox=False, edgecolor="#262626", fontsize=8.2, **leg_kw)
        leg.get_frame().set_linewidth(0.7)
        save_sub(fig, stem)


# =============================================================================
# FIG 7: Parabolic Missile Separation Full-Trajectory 4-Method Comparison (mc=133)
#   Matches user's hand-drawn sketch:
#   - Frames 1..10: curved parabolic mother trajectory
#   - Frame 10: separation point
#   - Frames 11..21: continuing tracked main warhead trajectory + 4 fanning sub-seekers
#   - Overlay each method's actual initiation at earliest confirm Frame 16 [11..16]
#     AND mark each method's first full-clean confirmation frame!
# =============================================================================
def build_fig7(dp: dict):
    c = dp["case"]
    mother = np.asarray(c["mother_obs_km"])      # (10, 2) -> frames 1..10
    main_cont = np.asarray(c["main_cont_obs_km"]) # (11, 2) -> frames 11..21
    seekers = np.asarray(c["seekers_obs_km"])     # (4, 11, 2) -> frames 11..21
    sep_pt = mother[-1]
    clutter_w0 = [np.asarray(arr) for arr in c["clutter_post_km"][:6]]

    # Clean square-ish viewport covering mother arc + separation + frames 11..19 smoothly
    show_post = 9  # frames 11..19
    x0, x1, y0, y1 = 10.0, 68.0, 24.0, 84.0

    # Frame 16 (w=0 end) horizontal y-level reference (since trajectory descends downward!)
    y_f16 = float(seekers[:, 5, 1].mean())
    y_f17 = float(seekers[:, 6, 1].mean())
    y_f18 = float(seekers[:, 7, 1].mean())

    panels = [
        ("Logic", "fig7a_Logic", 18, "第16帧仅1/4真(3误联+19杂波)\n至第18帧导引头才起全(仍含22杂波)", "#0033CC", y_f18),
        ("DATCN", "fig7b_DATCN", 17, "第16帧1/4真(3误联)\n至第17帧首次完成4/4无误起批",              "#0033CC", y_f17),
        ("DLTS",  "fig7c_DLTS",  17, "第16帧1/4真(3误联)\n至第17帧首次完成4/4无误起批",              "#0033CC", y_f17),
        ("STCGR", "fig7d_STCGR", 16, "第16帧(最早窗)即首次\n完成4/4新增导引头无误起批",              "#B80000", y_f16),
    ]

    for key, stem, first_cf, status_txt, st_col, y_ok in panels:
        fig, ax = plt.subplots(figsize=(5.1, 4.9), facecolor="white")
        style_matlab_axes(ax, grid_color="#E4E4E4")
        ax.set_facecolor("#F6F6F6")
        w0 = c["windows"]["0"][key]

        # 1. Clutter from frames 11..16 inside viewport
        for fi, xy in enumerate(clutter_w0):
            mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
            if np.any(mask):
                ax.scatter(xy[mask, 0], xy[mask, 1], marker="+", s=18,
                           c=MATLAB_CLUTTER_COLORS[fi], linewidths=0.7, alpha=0.72, zorder=2)

        # 2. Parabolic mother missile trajectory BEFORE separation (Frames 1..10)
        ax.plot(mother[:, 0], mother[:, 1], "-o", color="#1A1A1A", lw=2.1, markersize=4.0,
                markerfacecolor="#1A1A1A", markeredgecolor="#1A1A1A", zorder=6)

        # 3. Continuing MAIN WARHEAD tracked trajectory AFTER separation (Frames 10..19)
        main_full = np.vstack([sep_pt[None, :], main_cont[:show_post]])
        ax.plot(main_full[:, 0], main_full[:, 1], "-.", color="#1A1A1A", lw=1.7, zorder=5.5)
        ax.scatter(main_cont[:show_post, 0], main_cont[:show_post, 1], marker="^", s=24,
                   color="#1A1A1A", zorder=5.6)

        # Separation point star marker (Frame 10)
        ax.scatter([sep_pt[0]], [sep_pt[1]], marker="*", s=135, color="#D95319",
                   edgecolor="#111111", linewidth=0.65, zorder=9)

        # 4. Full subsequent true reference paths of 4 new sub-seekers (Frames 10..19)
        for si in range(4):
            full_s = np.vstack([sep_pt[None, :], seekers[si, :show_post]])
            ax.plot(full_s[:, 0], full_s[:, 1], ":", color="#777777", lw=0.95, zorder=3)
            ax.scatter(seekers[si, :6, 0], seekers[si, :6, 1], marker="o", s=26,
                       facecolors="none", edgecolors="#262626", linewidths=0.65, zorder=4)

        # 5. Horizontal confirmation-frame reference lines (since trajectory descends downward!)
        ax.axhline(y_f16, color="#444444", linestyle=":", linewidth=0.9, zorder=2.5)
        ax.text(x1 - 1.0, y_f16 + 0.7, "第16帧(最早6帧起批窗)", ha="right", va="bottom",
                fontsize=7.6, color="#333333",
                bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="#999999", linewidth=0.45),
                zorder=9)
        if first_cf > 16:
            ax.axhline(y_ok, color="#0066CC", linestyle="--", linewidth=0.95, zorder=2.5)

        # 6. Overlay w=0 ([11..16]) initiation results!
        for tid in w0["missed"]:
            pts = seekers[tid, :6]
            ax.plot(pts[:, 0], pts[:, 1], "--", color="#555555", lw=1.1, zorder=4.5)

        # For Logic also draw clutter FPs overlapping viewport so Logic's severe clutter pollution is visible!
        fp_to_draw = w0["fp_all_km"] if key == "Logic" else w0["fp_tracks_km"]
        for tr in fp_to_draw:
            pts = np.asarray(tr)
            if np.any((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)):
                ax.plot(pts[:, 0], pts[:, 1], "--s", color="#0033CC", lw=1.4, markersize=3.5,
                        markerfacecolor="white", markeredgecolor="#0033CC", markeredgewidth=0.8, zorder=6.5)

        for tr in w0["tp_tracks_km"]:
            pts = np.asarray(tr)
            ax.plot(pts[:, 0], pts[:, 1], "-o", color="#D90000", lw=1.75, markersize=3.8,
                    markerfacecolor="#D90000", markeredgecolor="#D90000", zorder=7.5)

        # Crisp annotations (placed in clean open regions!)
        ax.annotate(
            "抛物线母弹航迹\n(第1-10帧)", xy=(mother[3, 0], mother[3, 1]),
            xytext=(12.0, 62.5), fontsize=7.8, color="#1A1A1A",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="#888888", linewidth=0.45),
            arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.75), zorder=10
        )
        ax.annotate(
            "母弹分离点(第10帧)", xy=(sep_pt[0] + 0.5, sep_pt[1] + 0.3),
            xytext=(46.0, 74.0), fontsize=7.8, color="#B83B00",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="#D95319", linewidth=0.55),
            arrowprops=dict(arrowstyle="->", color="#B83B00", lw=0.8), zorder=10
        )
        ax.annotate(
            "主航迹持续跟踪", xy=(main_cont[6, 0], main_cont[6, 1]),
            xytext=(12.5, 36.0), fontsize=7.6, color="#1A1A1A",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="#888888", linewidth=0.45),
            arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.75), zorder=10
        )
        # Bottom-right clean status box
        ax.text(
            x1 - 1.2, y0 + 1.4, status_txt, ha="right", va="bottom",
            fontsize=7.8, color=st_col,
            bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=st_col, linewidth=0.65),
            zorder=10
        )

        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("$X$ (km)")
        ax.set_ylabel("$Y$ (km)")
        save_sub(fig, stem)

    # Shared bottom legend bar for Fig 7
    fig_leg = plt.figure(figsize=(9.6, 0.58), facecolor="white")
    handles = [
        Line2D([0], [0], color="#1A1A1A", lw=2.0, marker="o", markersize=4.2,
               markerfacecolor="#1A1A1A", label="分离前母弹航迹(第1-10帧)"),
        Line2D([0], [0], color="#1A1A1A", lw=1.7, linestyle="-.", marker="^", markersize=4.5,
               markerfacecolor="#1A1A1A", label="主航迹持续关联跟踪(第11-19帧)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#D95319",
               markeredgecolor="#111111", markersize=8.5, label="母弹分离点(第10帧)"),
        Line2D([0], [0], color="#D90000", lw=1.7, marker="o", markersize=4.0,
               markerfacecolor="#D90000", label="第16帧真实起批新增导引头"),
        Line2D([0], [0], color="#0033CC", lw=1.45, linestyle="--", marker="s", markersize=4.0,
               markerfacecolor="white", markeredgecolor="#0033CC", label="第16帧虚假起批/误联航迹"),
        Line2D([0], [0], color="#777777", lw=1.0, linestyle=":", label="新增导引头后续轨迹参考"),
    ]
    leg = fig_leg.legend(
        handles=handles, loc="center", ncol=3, frameon=True, fancybox=False,
        facecolor="white", edgecolor="#262626", fontsize=8.3, columnspacing=1.2
    )
    leg.get_frame().set_linewidth(0.65)
    save_sub(fig_leg, "fig7_legend")


def main():
    comp = json.load(open(ROOT / "m6_mixed_k012_v1/runs/m6_k0/results/summary.json", encoding="utf-8"))
    dp = json.load(open(ROOT / "m6_mixed_k012_v1/runs/m6_k0/dispersion_parabolic_formal.json", encoding="utf-8"))
    build_fig3(comp)
    build_fig4(comp)
    build_fig5()
    build_fig6(dp)
    build_fig7(dp)
    print("\nAll 18 individual subfigures & legend bars generated in:", OUT)


if __name__ == "__main__":
    main()
