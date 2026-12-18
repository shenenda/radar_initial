#!/usr/bin/env bash
# Parallel server runner for the M = 3, 4, 5, 6, 7, 8 frame-length ablation study.
# Usage on server:
#   chmod +x server_run_frames.sh
#   nohup ./server_run_frames.sh > logs/master.log 2>&1 &
set -euo pipefail
umask 027
cd -- "$(dirname -- "$0")"
mkdir -p logs runtime_tmp/cache
exec 9>logs/run_frames.lock
flock -n 9 || { echo 'frame_length_study already running' >&2; exit 2; }

export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export TMPDIR="$PWD/runtime_tmp" TEMP="$PWD/runtime_tmp" TMP="$PWD/runtime_tmp" XDG_CACHE_HOME="$PWD/runtime_tmp/cache"

# Auto-detect python (falls back to `python` if bishe env path differs)
if [[ -x "/home/lrzhang/anaconda3/envs/bishe/bin/python" ]]; then
    py="/home/lrzhang/anaconda3/envs/bishe/bin/python"
else
    py="$(command -v python)"
fi

log() { printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; if (( rc )); then log "PIPELINE_FAILED exit=$rc"; fi' EXIT

log "SMOKE_CHECK"
nice -n 10 "$py" -B -u run_frame_length_study.py smoke --frames 3 4 5 6 7 8 >logs/smoke.log 2>&1
log "SMOKE_PASSED"

declare -A pids=()
for m in 3 4 5 6 7 8; do
    nice -n 10 "$py" -B -u run_frame_length_study.py all \
        --frames "$m" --device cpu --epochs 120 --gat-epochs 120 --patience 25 --threads 8 --skip-eval \
        >"logs/train_m${m}.log" 2>&1 &
    pids[$m]=$!
    log "LAUNCHED TRAIN M=$m pid=${pids[$m]} log=logs/train_m${m}.log"
done

failed=0
for m in 3 4 5 6 7 8; do
    if wait "${pids[$m]}"; then
        log "DONE TRAIN M=$m pid=${pids[$m]}"
    else
        log "FAILED TRAIN M=$m pid=${pids[$m]} (see logs/train_m${m}.log)"
        failed=1
    fi
done
(( failed == 0 )) || exit 6

log "SEQUENTIAL_UNCONTENDED_CPU_EVAL (threads=2)"
for m in 3 4 5 6 7 8; do
    log "EVAL M=$m"
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        nice -n 10 "$py" -B -u run_frame_length_study.py eval --frames "$m" >"logs/eval_m${m}.log" 2>&1
done

log "SUMMARIZE_AND_PLOT"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B -u run_frame_length_study.py summarize --frames 3 4 5 6 7 8 >logs/summarize.log 2>&1
"$py" -B -u plot_frame_length_results.py >logs/plot.log 2>&1 || log "PLOT_WARN: re-run plot_frame_length_results.py locally on Windows for SimSun fonts"
log "ALL_COMPLETE: results/frame_length_table.md & figures/"
