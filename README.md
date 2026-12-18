# 第三章：基于时空候选判别与竞争图重评分的雷达航迹起批方法（STCGR-Net）代码与结果归档

本目录完整归档了硕士中期考核报告（`m6_k0` 正式实验版）中第三章 **STCGR-Net（TTGN + 边感知 GATv2）** 所需的**核心神经网络源码、对比基线模型、两阶段训练与评估脚本、训练权重、实验结果数据、全部论文绘图代码以及最终 600 DPI 高清配图**。

---

## 一、目录结构总览

```text
第三章网络/
├── README.md                              # 本说明文档
├── requirements.txt                       # Python 运行环境依赖
├── 01_核心网络与算法源码/                  # 神经网络定义、11维特征、图构建、波门枚举与互斥选择
│   ├── binary_track_initiation_6f/
│   │   ├── TTGN/model.py                  # 本文时空判别前端 TTGN（TCN + 双池化通道注意力 + 轻量Transformer + 门控融合）
│   │   ├── DATCN/model.py                 # 对比基线 DATCN 网络
│   │   ├── graph_postprocess/
│   │   │   ├── graph_builder.py           # 16维节点特征 + 8维边特征候选竞争图构造（硬冲突边 + 软邻域边）
│   │   │   ├── model.py                   # 2层边感知 GATv2 图重评分网络
│   │   │   ├── selection.py               # 图重评分后的量测互斥选择输出
│   │   │   └── pipeline.py                # 候选竞争图批处理与统计辅助
│   │   └── common/
│   │       ├── features.py                # 6×11 二维结构保持特征提取（含相位展开、首帧置零、全局最小-最大归一化）
│   │       ├── blocks.py                  # 残差因果 TCN 块、双池化通道注意力、轻量 Transformer 块
│   │       ├── scene_eval.py              # 传统逻辑法 Logic 与固定贪心互斥选择（greedy）
│   │       ├── metrics.py                 # 候选级/场景级 Pt、Pf、F1 指标与验证集 F1 阈值标定
│   │       ├── config.py / dataset.py / simulation.py / training.py
│   ├── s4_dlts_cpu_v1/
│   │   └── dlts_model.py                  # 对比基线 DLTS 网络
│   ├── dataset_scene_competition_v2/      # 100km×100km 复合多目标场景生成、运动波门枚举、泊松杂波生成
│   ├── dataset_true_tracks_v1/            # 协同转弯（CT）目标真值轨迹与交叉/伴飞几何构造
│   └── run_sweetspot.py                   # 场景级 GATv2 训练函数（加权 BCE + 硬冲突对排序损失）与评价封装
├── 02_训练评估与外推实验脚本/              # 对应报告第 4、5、6 节的完整实验运行脚本
│   ├── run.py                             # m6_k0 主实验：复合场景生成、公平余弦退火前端训练、GATv2 训练与 500 场景 CPU 评测
│   ├── server_run.sh                      # 服务器后台启动脚本（对应服务器目录 /home2/lrzhang/pythonProject/TTGN-GATv2/m6_mixed_k012_v1）
│   ├── run_ablations_and_export.py        # 消融实验（TTGN-binary/greedy、仅硬冲突边、无冲突排序损失、DATCN+GATv2 跨前端迁移）
│   ├── run_dispersion_exp.py              # 零样本母弹分离多导引头滑窗起批评测核心模块
│   └── run_dispersion_formal.py           # 100 次 MC 母弹分离正式实验与典型分离案例导出
├── 03_训练权重与实验结果数据/              # m6_k0 全部训练权重（best.pt）、阈值、归一化统计与结果 JSON/CSV
│   ├── normalization.pt                   # 11 维特征训练集全局最小-最大归一化参数
│   ├── checkpoints/
│   │   ├── TTGN/                          # best.pt、threshold.json (0.6065)、training_summary.json、history.json
│   │   ├── DATCN/                         # best.pt、threshold.json (0.7185)、training_summary.json、history.json
│   │   ├── DLTS/                          # best.pt、threshold.json (0.5690)、training_summary.json、history.json
│   │   ├── GATv2/                         # best.pt、threshold.json (0.1000)、training_summary.json、history.json
│   │   └── ablations/                     # DATCN_GATv2、TTGN_GATv2_hard_only、TTGN_GATv2_no_conflict 最佳权重与阈值
│   └── results/
│       ├── summary.json                   # 500 未见场景（λ=50..250）主对比汇总（图3、图4数据源）
│       ├── per_scene.csv                  # 500 场景逐场景 TP/FP/耗时明细
│       ├── ablation_summary.json          # 消融与跨前端迁移汇总（表2数据源）
│       ├── scene_export_54161/scene_data.json  # λ=250 典型复合场景（scene 54161，13孤立+3交叉+3伴飞，图5数据源）
│       ├── dispersion_formal.json         # 母弹分离 100-MC 正式结果与代表案例（图6、图7数据源）
│       ├── dispersion_full_traj_case.json # 母弹分离完整轨迹案例（图6三维/俯视图数据源）
│       └── dispersion_parabolic_formal.json    # 抛物线母弹分离全轨迹 100-MC 与案例数据
├── 04_论文绘图代码/                        # 生成报告图 3 ~ 图 7 的全部 Python 绘图脚本
│   ├── generate_all_subfigures.py         # 图3（总体柱状子图）、图4（分λ曲线）、图5（场景54161+右下角局部放大）
│   ├── plot_dispersion_initiation_dualview.py   # 图6（分离目标三维视图 + XY俯视图 + 起点帧放大）
│   ├── plot_dispersion_early_initiation_case.py # 图7（母弹分离单案例四方法对比，含理论预设原航迹）
│   └── plot_fig7_case_panels.py           # 图7 单方法独立子图 + 共用图例拆分脚本（Word 无边框表格插图版）
└── 05_报告最终配图/                        # 报告中实际使用的 600 DPI 高清 PNG 与矢量 PDF/SVG 配图
    ├── 图3_总体起批性能与耗时/
    ├── 图4_不同杂波等级曲线/
    ├── 图5_实际起批效果与局部放大/
    ├── 图6_母弹分离场景与起批起点/
    └── 图7_母弹分离各方法起批对比/
```

---

## 二、报告图表与代码/数据源一一对应表

| 报告位置 | 报告内容摘要 | 对应实验/绘图脚本 | 对应数据文件 | 最终配图目录 |
| :--- | :--- | :--- | :--- | :--- |
| **图 1、图 2、表 1** | STCGR-Net 两阶段架构与超参数设置 | `01_核心网络与算法源码/`、`02_.../run.py` | `03_.../checkpoints/*/training_summary.json` | 报告流程图 + 表 1 |
| **图 3** | 四种方法总体 `Pt / Pf / Ta` 柱状图（Logic `91.90% / 24.37% / 112.18 ms`；STCGR-Net `96.29% / 2.25% / 138.29 ms`） | `04_.../generate_all_subfigures.py` | `03_.../results/summary.json` | `05_.../图3_总体起批性能与耗时/` |
| **图 4** | 不同杂波等级 `λ = 50..250` 下 `Pt` 与 `Pf` 曲线（含局部放大） | `04_.../generate_all_subfigures.py` | `03_.../results/summary.json` | `05_.../图4_不同杂波等级曲线/` |
| **图 5** | `λ = 250` 典型复合场景（`scene 54161`）实际起批效果与右下角局部放大（STCGR-Net `25/0`，DATCN/DLTS `23/1`，Logic `23/16`） | `04_.../generate_all_subfigures.py` | `03_.../results/scene_export_54161/scene_data.json` | `05_.../图5_实际起批效果与局部放大/` |
| **表 2** | 消融及跨前端迁移对比（`TTGN-binary`、`TTGN-greedy`、`STCGR-Net`、`DATCN+GATv2`） | `02_.../run_ablations_and_export.py` | `03_.../results/ablation_summary.json` | 报告表 2 |
| **图 6** | 抛物线母弹分离多导引头场景与航迹起批起点示意（三维视图 + XY 俯视图 + 起点帧放大） | `04_.../plot_dispersion_initiation_dualview.py` | `03_.../results/dispersion_full_traj_case.json`、`dispersion_formal.json` | `05_.../图6_母弹分离场景与起批起点/` |
| **图 7** | 母弹分离场景下各方法新增 4 枚子导引头起批对比（Logic `1/4`，DLTS `1/4`，DATCN `2/4`，STCGR-Net `4/4`） | `04_.../plot_dispersion_early_initiation_case.py`、`plot_fig7_case_panels.py` | `03_.../results/dispersion_formal.json`、`dispersion_parabolic_formal.json` | `05_.../图7_母弹分离各方法起批对比/` |

---

## 三、原始运行环境说明

- **服务器原始路径**：`lrzhang@10.196.255.140:/home2/lrzhang/pythonProject/TTGN-GATv2/m6_mixed_k012_v1`
- **Python 环境**：Conda `bishe`（PyTorch + NumPy + Matplotlib）
- **注意**：`02_训练评估与外推实验脚本/` 和 `04_论文绘图代码/` 中原始脚本保留了原工程相对路径结构（未改动逻辑以保证 100% 原始可追溯性）；如需在本归档目录内直接运行，只需将 `01_核心网络与算法源码/` 加入 `PYTHONPATH` 并将脚本中的数据路径指向 `03_训练权重与实验结果数据/` 即可。
