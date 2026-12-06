"""Whole GPU session supervisor / 整个 GPU 会话的总控（第 10 轮评审 #7）.

  python scripts/lora_pipeline.py --start-time 2026-11-21T11:00:00+08:00

Order:
 1. Validate the start time (timezone required, not in the future) and the
    budget (cap <= ¥60, rate >= ¥6.8/h, max-hours <= cap / rate).
 2. Arm the independent watchdog (scripts/lora_watchdog.py, its own
    process and session) to power off WATCHDOG_MARGIN before the cap. It
    covers model download, training, eval, hangs and crashes.
 3. holdout.py check (non-zero exit aborts).
 4. Train (lora_train.py, its own cost guard and step cap).
 5. Eval base vs adapter (lora_eval.py run, cost guard between batches).
    Skipped when --smoke-steps is set.
 6. finally: power off (default on; --no-poweroff-at-end to keep the box up).
    A --smoke-steps run also does not power off, so it can be followed by
    the real session.

``--model`` (default ``Qwen/Qwen3-8B``) is passed to both train and eval.
A local directory of the same name in the repo root (for example
``Qwen/Qwen3-8B/``) is used as-is; set ``HF_HUB_OFFLINE=1`` so a missing
local dir fails immediately instead of downloading from Hugging Face.

Every step runs as a subprocess, so a crash or a non-zero exit in any step
still reaches step 6. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora_guards import (  # noqa: E402
    HARD_CAP_CNY,
    RATE_CNY_PER_HOUR,
    ROOT,
    SAFETY_MARGIN_CNY,
    WATCHDOG_MARGIN_CNY,
    CostGuard,
    arm_watchdog,
    parse_start_time,
)

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_OUT = "data/train_runs/lora_qwen3_8b"
DEFAULT_SMOKE_OUT = "data/train_runs/lora_qwen3_8b_smoke"


def build_steps(args, python: str) -> list[tuple[str, list[str]]]:
    budget = [
        "--start-time", args.start_time,
        "--rate", str(args.rate),
        "--cap-cny", str(args.cap_cny),
        "--margin-cny", str(args.margin_cny),
    ]
    if args.max_hours is not None:
        budget += ["--max-hours", str(args.max_hours)]
    if args.poweroff_cmd:
        budget += ["--poweroff-cmd", args.poweroff_cmd]
    if getattr(args, "no_poweroff", False):
        budget += ["--no-poweroff"]

    check_cmd = [python, str(SCRIPTS / "holdout.py"), "check"]
    if getattr(args, "crac_raw", ""):
        check_cmd += ["--raw", args.crac_raw]

    train = [
        python, str(SCRIPTS / "lora_train.py"), *budget,
        "--out", args.out, "--epochs", str(args.epochs),
        "--poweroff-on-exit", "no", "--model", args.model,
    ]
    if getattr(args, "crac_raw", ""):
        train += ["--crac-raw", args.crac_raw]
    if getattr(args, "batch_size", None) is not None:
        train += ["--batch-size", str(args.batch_size)]
    if getattr(args, "grad_accum", None) is not None:
        train += ["--grad-accum", str(args.grad_accum)]
    if getattr(args, "lora_r", None) is not None:
        train += ["--lora-r", str(args.lora_r)]
    if getattr(args, "lora_alpha", None) is not None:
        train += ["--lora-alpha", str(args.lora_alpha)]
    if args.smoke_steps:
        train += ["--smoke-steps", str(args.smoke_steps)]

    steps = [
        ("holdout_check", check_cmd),
        ("train", train),
    ]
    if not args.smoke_steps:
        evaluate = [
            python, str(SCRIPTS / "lora_eval.py"), "run", *budget,
            "--adapter", str(Path(args.out) / "adapter"),
            "--out-dir", args.eval_out, "--model", args.model,
            "--batch-size", str(getattr(args, "eval_batch_size", 8)),
        ]
        if getattr(args, "crac_raw", ""):
            evaluate += ["--crac-raw", args.crac_raw]
        steps.append(("eval", evaluate))
    return steps


def run_pipeline(args, runner=subprocess.run, arm=arm_watchdog, python: str = sys.executable) -> int:
    start = parse_start_time(args.start_time)
    smoke = bool(args.smoke_steps)
    guard = CostGuard(start, rate_cny_per_hour=args.rate, cap_cny=args.cap_cny,
                      margin_cny=args.margin_cny, max_hours=args.max_hours,
                      poweroff_cmd=args.poweroff_cmd,
                      poweroff=not args.no_poweroff and not args.no_poweroff_at_end and not smoke)
    if guard.should_stop():
        raise SystemExit(f"refusing to start: {guard.stopped_reason}")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    status = {"start": start.isoformat(), "guard_deadline": guard.deadline().isoformat(),
              "watchdog_deadline": guard.deadline(WATCHDOG_MARGIN_CNY).isoformat(), "steps": []}
    rc = 1
    try:
        if not args.no_watchdog and not args.dry_run:
            status["watchdog_pid"] = arm(guard, log_dir / "watchdog.pid", WATCHDOG_MARGIN_CNY,
                                         log=log_dir / "watchdog.log")
        for name, cmd in build_steps(args, python):
            if guard.should_stop():
                status["stopped"] = guard.stopped_reason
                break
            if args.dry_run:
                status["steps"].append({"name": name, "cmd": cmd, "rc": None})
                continue
            proc = runner(cmd, cwd=str(ROOT))
            status["steps"].append({"name": name, "rc": proc.returncode})
            if proc.returncode != 0:
                status["failed"] = name
                break
        else:
            rc = 0
    finally:
        status["ended"] = datetime.now(timezone.utc).isoformat()
        status["spent_cny_est"] = round(guard.spent_cny(), 2)
        (log_dir / "pipeline_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, ensure_ascii=False))
        if not args.dry_run:
            guard.power_off()
    return rc


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description="Guarded LoRA session: watchdog → check → train → eval → power off")
    p.add_argument("--start-time", required=True, help="instance start with timezone, or epoch seconds")
    p.add_argument("--rate", type=float, default=RATE_CNY_PER_HOUR)
    p.add_argument("--cap-cny", type=float, default=HARD_CAP_CNY)
    p.add_argument("--margin-cny", type=float, default=SAFETY_MARGIN_CNY)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--out", default=None,
                   help="run output dir (default: data/train_runs/lora_qwen3_8b, or *_smoke with --smoke-steps)")
    p.add_argument("--eval-out", default="reports/lora_eval")
    p.add_argument("--log-dir", default="data/train_runs/logs")
    p.add_argument("--model", default="Qwen/Qwen3-8B",
                   help="base model id or local path, passed to train and eval")
    p.add_argument("--crac-raw", default="", help="optional path to gitignored crac-all.txt")
    p.add_argument("--batch-size", type=int, default=None, help="per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=None, help="gradient accumulation steps")
    p.add_argument("--lora-r", type=int, default=None, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha")
    p.add_argument("--eval-batch-size", type=int, default=8, help="eval generation batch size (e.g. 32 on H100/A100)")
    p.add_argument("--smoke-steps", type=int, default=0,
                   help="pass through to lora_train.py; skip eval and do not power off at end")
    p.add_argument("--poweroff-cmd", default=None)
    p.add_argument("--no-poweroff", action="store_true",
                   help="disable shutdown commands in train/eval/pipeline (e.g. Colab)")
    p.add_argument("--no-poweroff-at-end", action="store_true")
    p.add_argument("--no-watchdog", action="store_true", help="skip detached OS shutdown watchdog (tests / Colab)")
    p.add_argument("--dry-run", action="store_true", help="validate and print the steps, run nothing")
    args = p.parse_args(argv)
    if args.smoke_steps < 0:
        p.error("--smoke-steps must be >= 0")
    if args.out is None:
        args.out = DEFAULT_SMOKE_OUT if args.smoke_steps else DEFAULT_OUT
    return args


if __name__ == "__main__":
    raise SystemExit(run_pipeline(parse_args()))
