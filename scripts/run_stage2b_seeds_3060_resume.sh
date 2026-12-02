#!/usr/bin/env bash
set -euo pipefail
cd /home/mrpoink/Projects/CPA-stage2b-baselines
export PYTHONPATH=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export IMM_DEVICE=cuda:1
PY=/home/mrpoink/Projects/CPA/.venv/bin/python
LOG=public/data/stage2b_baselines/run.log
mkdir -p public/data/stage2b_baselines
echo "RESUME_3060 START $(date -Iseconds) IMM_DEVICE=$IMM_DEVICE gpu=$(nvidia-smi -i 1 --query-gpu=name --format=csv,noheader)" | tee -a "$LOG"
echo "NOTE: seeds 51-58 completed on CPU; resume from seed 59 on RTX 3060 cuda:1" | tee -a "$LOG"
for seed in 59 60; do
  echo "=== seed $seed $(date -Iseconds) device=$IMM_DEVICE ===" | tee -a "$LOG"
  "$PY" -m imm_stage2b_baselines seed "$seed" 2>&1 | tee -a "$LOG"
done
echo "=== blind $(date -Iseconds) device=$IMM_DEVICE ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines blind 2>&1 | tee -a "$LOG"
echo "=== repeat $(date -Iseconds) device=$IMM_DEVICE ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines repeat 2>&1 | tee -a "$LOG"
echo "=== assemble $(date -Iseconds) ===" | tee -a "$LOG"
"$PY" -m imm_stage2b_baselines assemble 2>&1 | tee -a "$LOG"
echo "RESUME_3060 DONE $(date -Iseconds)" | tee -a "$LOG"
