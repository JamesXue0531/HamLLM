"""Independent power-off watchdog / 独立关机看门狗（第 10 轮评审 #7）.

Runs as its own process (start_new_session), sleeps until an absolute
wall-clock deadline, then runs the power-off command. It does not depend on
the trainer: a hang in model download, trainer init, training or eval, or a
crash of the Python process, cannot stop it. Kill it (pid in the pidfile) only
after the session has ended normally *and* the machine was powered off.

  # arm for the whole session (lora_pipeline.py does this for you)
  python scripts/lora_watchdog.py --deadline-epoch 1795000000

  # 无卡模式 shutdown dry-run: power off in 2 minutes
  python scripts/lora_watchdog.py --in-minutes 2

Standard library only.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone

DEFAULT_POWEROFF_CMD = "shutdown -h now"


def seconds_until(deadline_epoch: float, now: float | None = None) -> float:
    return max(0.0, float(deadline_epoch) - (time.time() if now is None else now))


def run(deadline_epoch: float, poweroff_cmd: str, sleep=time.sleep, clock=time.time) -> int:
    print(
        f"[watchdog] armed; power-off at {datetime.fromtimestamp(deadline_epoch, timezone.utc).isoformat()} "
        f"with {poweroff_cmd!r}", flush=True,
    )
    # Sleep in short slices so a wall-clock jump (NTP) is honored.
    while True:
        remaining = seconds_until(deadline_epoch, clock())
        if remaining <= 0:
            break
        sleep(min(remaining, 30.0))
    print("[watchdog] deadline reached; powering off", flush=True)
    return subprocess.run(poweroff_cmd, shell=True, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Power off at a wall-clock deadline")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--deadline-epoch", type=float, help="absolute deadline, epoch seconds")
    g.add_argument("--in-minutes", type=float, help="relative deadline (shutdown dry-run)")
    p.add_argument("--poweroff-cmd", default=DEFAULT_POWEROFF_CMD)
    args = p.parse_args(argv)
    deadline = args.deadline_epoch if args.deadline_epoch is not None else time.time() + 60.0 * args.in_minutes
    return run(deadline, args.poweroff_cmd)


if __name__ == "__main__":
    sys.exit(main())
