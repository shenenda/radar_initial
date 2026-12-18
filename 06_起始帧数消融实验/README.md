# 起始帧数消融实验（M = 3, 4, 5, 6, 7, 8 帧）

本目录用于补充毕业论文第三章的**不同起始帧数对比实验**，在严格保持与正式主实验（`m6_k0`）一致的场景分布、极坐标噪声（`20 m / 0.1°`）、复合多目标几何（`3~4` 交叉 + `3~4` 伴飞 + `9~13` 孤立）、均匀泊松杂波（`λ = 50..250`）与物理波门公式的条件下，对每个帧数 $M \in \{3, 4, 5, 6, 7, 8\}$ **从头重新训练**前端 `TTGN` 与后端 `GATv2`，并在 500 个独立未见场景（12,500 条真实目标，2 线程 CPU 同口径计时）上统一评测 `Logic`、`TTGN-greedy` 和 `STCGR-Net`。

## 文件说明
- `run_frame_length_study.py`：完整的数据生成、训练、评测与汇总脚本（支持断点续跑；自动定位上级 `01_核心网络与算法源码/`）。
- `plot_frame_length_results.py`：从 `results/frame_length_summary.json` 生成 600 DPI 论文级配图（PNG + PDF）。
- `server_run_frames.sh`：Linux 服务器 6 进程并行启动脚本（对应原服务器 `bishe` 环境）。

## 快速运行命令

### 1. 快速自检（约 5 秒）
```bash
python run_frame_length_study.py smoke --frames 3 4 5 6 7 8
```

### 2. 服务器并行跑完全部 6 组（推荐，耗时口径与主表完全一致）
将 `06_起始帧数消融实验/` 上传至服务器工程根目录（与 `sweetspot_exp/` 或 `01_核心网络与算法源码/` 同级）：
```bash
cd 06_起始帧数消融实验
chmod +x server_run_frames.sh
nohup ./server_run_frames.sh > logs/master.log 2>&1 &
```
若服务器已有 GPU，可将脚本内 `--device cpu` 改为 `--device cuda`（注意测试阶段内部固定使用 2 线程 CPU 评测以保证 $T_a$ 公平可比）。

### 3. 本地单机运行（支持断点续跑）
```bash
python run_frame_length_study.py all --frames 3 4 5 6 7 8 --device cpu --threads 8
python plot_frame_length_results.py
```

## 输出产物
- `results/frame_length_table.md`：可直接填入论文的 Markdown 汇总表（含起始帧数、正确起始率、误起始率、F1、平均候选数量、观测跨度、计算耗时与误联明细）。
- `results/frame_length_table.csv` / `results/frame_length_summary.json`：完整结构化汇总数据。
- `figures/fig_frame_pt.*`、`fig_frame_pf.*`、`fig_frame_cand_ta.*`、`fig_frame_overview_2x2.*`：600 DPI 高清配图。
