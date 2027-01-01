#!/usr/bin/env bash
set -euo pipefail

QUEUE_SCRIPT="/home/mrpoink/Projects/CPA/.worktrees/v1.38-stage-d-chat-code-kinematics/tools/imm_gpu_queue.py"
LOG_FILE="/tmp/imm_v1_40_holiday_queue.log"

# 1. Wait cleanly if legacy task-6636 drainer is finishing its graceful-drain handoff
while pgrep -f "imm_gpu_queue.py drain --timeout-s 172800" >/dev/null 2>&1; do
  echo "$(date -Is) [watchdog] waiting for legacy task-6636 graceful-drain handoff..." >> "$LOG_FILE"
  sleep 10
done

# 2. Disk-space safety guard (> 15 GiB free on /data)
AVAIL_KB=$(df -k /data | awk "NR==2 {print \$4}")
if [ "${AVAIL_KB:-0}" -lt 15728640 ]; then
  echo "$(date -Is) [watchdog] HALT: /data free space < 15 GiB (${AVAIL_KB} KB)" >> "$LOG_FILE"
  exit 1
fi

# 3. GPU thermal safety guard (< 85 C)
MAX_TEMP=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -nr | head -n 1 | tr -d " ")
if [ "${MAX_TEMP:-0}" -ge 85 ]; then
  echo "$(date -Is) [watchdog] COOLING: GPU temp ${MAX_TEMP}C >= 85C; sleeping 30s" >> "$LOG_FILE"
  sleep 30
fi

# 4. Clear graceful-drain flag from handoff & drain continuously for 7 days (Restart=always)
python3 "$QUEUE_SCRIPT" resume-queue >> "$LOG_FILE" 2>&1 || true
echo "$(date -Is) [watchdog] starting persistent 7-day IMM v1.40 Holiday Queue drain" >> "$LOG_FILE"
exec python3 -u "$QUEUE_SCRIPT" drain --timeout-s 604800 --poll-sec 10 >> "$LOG_FILE" 2>&1
