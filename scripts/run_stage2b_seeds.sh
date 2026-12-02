#!/usr/bin/env bash
set -euo pipefail
cd /home/mrpoink/Projects/CPA-stage2b-baselines
export PYTHONPATH=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/mrpoink/Projects/CPA/.venv/bin/python
LOG=public/data/stage2b_baselines/run.log
mkdir -p public/data/stage2b_baselines
echo "START $(date -Iseconds)" | tee -a "$LOG"
for seed in 51 52 53 54 55 56 57 58 59 60; do
  echo "=== seed $seed $(date -Iseconds) ===" | tee -a "$LOG"
  "$PY" -m imm_stage2b_baselines seed "$seed" 2>&1 | tee -a "$LOG"
done
echo "=== blind $(date -Iseconds) ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines blind 2>&1 | tee -a "$LOG"
echo "=== repeat $(date -Iseconds) ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines repeat 2>&1 | tee -a "$LOG"
echo "=== assemble $(date -Iseconds) ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines assemble 2>&1 | tee -a "$LOG"
echo "DONE $(date -Iseconds)" | tee -a "$LOG"
