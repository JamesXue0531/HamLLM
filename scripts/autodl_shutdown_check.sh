#!/usr/bin/env bash
# 无卡模式关机实测 / No-GPU-mode shutdown dry-run (round 10 #7).
#
# Run on the AutoDL instance started in 无卡模式 (no GPU, cheap), via ssh:
#   bash scripts/autodl_shutdown_check.sh            # power off in 2 minutes
#   MINUTES=1 POWEROFF_CMD="shutdown -h now" bash scripts/autodl_shutdown_check.sh
#
# Then in the AutoDL console confirm: the instance status becomes 已关机
# within a few minutes of the deadline, and the billing / 费用明细 page shows
# no further charges after that time. Record the result in PLAN.md before
# any GPU session. If the instance does not stop, do NOT start the GPU run;
# set LORA_POWEROFF_CMD to a command that does stop billing and repeat.
set -euo pipefail
MINUTES="${MINUTES:-2}"
POWEROFF_CMD="${POWEROFF_CMD:-${LORA_POWEROFF_CMD:-shutdown -h now}}"
PY="${PY:-/root/miniconda3/bin/python3}"
cd "$(dirname "$0")/.."
echo "now (Beijing): $(TZ=Asia/Shanghai date '+%F %T %Z')"
echo "power-off command: ${POWEROFF_CMD}"
echo "deadline: in ${MINUTES} min (watchdog runs detached; you may close ssh)"
nohup setsid "$PY" scripts/lora_watchdog.py --in-minutes "$MINUTES" --poweroff-cmd "$POWEROFF_CMD" \
  > /root/autodl-tmp/watchdog_check.log 2>&1 < /dev/null &
echo "watchdog pid $!; log /root/autodl-tmp/watchdog_check.log"
