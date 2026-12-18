#!/usr/bin/env bash
# Build paired M6 mixed-scene datasets (k=0, 1, 2) and run all three pipelines in parallel on CPU.
set -euo pipefail
umask 027
cd -- "$(dirname -- "$0")"
mkdir -p logs runtime_tmp/cache
exec 9>logs/run.lock
flock -n 9 || { echo 'm6_mixed_k012_v1 already running' >&2; exit 2; }

export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export TMPDIR="$PWD/runtime_tmp" TEMP="$PWD/runtime_tmp" TMP="$PWD/runtime_tmp" XDG_CACHE_HOME="$PWD/runtime_tmp/cache"
py='/home/lrzhang/anaconda3/envs/bishe/bin/python'

log() { printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; if (( rc )); then log "PIPELINE_FAILED exit=$rc"; fi' EXIT

log "SMOKE_CHECK"
nice -n 10 "$py" -B -u run.py smoke >logs/smoke.log 2>&1
log "SMOKE_PASSED"

log "PREPARE_DATASETS k=0,1,2"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 10 "$py" -B -u run.py prepare >logs/prepare.log 2>&1
test -s data_audit.json
log "PREPARE_DONE"

declare -A pids=()
for k in 0 1 2; do
    nice -n 10 "$py" -B -u run.py train --k "$k" --device cpu --epochs 120 --gat-epochs 120 --patience 25 --threads 8 >"logs/train_k${k}.log" 2>&1 &
    pids[$k]=$!
    log "LAUNCHED k=$k pid=${pids[$k]} log=logs/train_k${k}.log"
done

failed=0
for k in 0 1 2; do
    if wait "${pids[$k]}"; then
        log "DONE k=$k pid=${pids[$k]}"
    else
        log "FAILED k=$k pid=${pids[$k]} (see logs/train_k${k}.log)"
        failed=1
    fi
done
(( failed == 0 )) || exit 6

log "SUMMARIZE"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B -u run.py summarize >logs/summarize.log 2>&1
log "ALL_COMPLETE: comparison.json & comparison.md"
