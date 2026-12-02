#!/usr/bin/env bash
# Stage 2b baselines: plumbing already done + preregister locked before calling this.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export IMM_DEVICE=cuda:0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-/home/mrpoink/Projects/CPA/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-/tmp/stage2b-baselines-logs}"
mkdir -p "$LOG_DIR" "$ROOT/public/data/stage2b_baselines"
echo "[pool] starting max_workers=4 on GPU1 RTX 3060 at $(date -Is)" | tee -a "$LOG_DIR/pool.log"
"$PY" -m imm_stage2b_baselines pool 2>&1 | tee -a "$LOG_DIR/pool.log"
echo "[assemble] at $(date -Is)" | tee -a "$LOG_DIR/pool.log"
"$PY" -m imm_stage2b_baselines assemble 2>&1 | tee -a "$LOG_DIR/assemble.log"
echo "[done] at $(date -Is)" | tee -a "$LOG_DIR/pool.log"
