"""LoRA trial safety guards (no GPU, no third-party imports).

1. Training may read JSONL only from data/train/. Any other path, a
   closed-book file, or a holdout/eval file is rejected.
2. ``holdout.py check`` must pass before training; a failure aborts.
3. Wall-clock cost guard at ¥6.8/h from the instance start time. Save
   and power off before the ¥60 cap, with a safety margin. The cap can
   only be lowered, never raised above ¥60; the rate can only be raised;
   max-hours is clamped so rate × hours never exceeds the cap.
4. Start times must carry a timezone (ISO-8601 with offset, or epoch
   seconds) and must not be in the future (round 10 #6).
5. The training step cap is computed from the real packed dataset
   (``step_cap``), never a large constant (round 10 #1).
6. ``arm_watchdog`` starts a detached process with its own wall-clock
   deadline that powers the machine off even if training / eval hang or
   crash (round 10 #7). See scripts/lora_watchdog.py.

This module is safe to import in unit tests without torch or unsloth.
"""
from __future__ import annotations

import math
import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE_CNY_PER_HOUR = 6.8            # AutoDL RTX 6000D, minimum allowed rate
HARD_CAP_CNY = 60.0                # James's approved cap; can only be lowered
SAFETY_MARGIN_CNY = 3.4            # in-process guard stops 30 min before the cap
MIN_MARGIN_CNY = 1.7               # never less than 15 min of margin
WATCHDOG_MARGIN_CNY = 1.7          # independent watchdog fires 15 min before the cap
MAX_HOURS_LIMIT = HARD_CAP_CNY / RATE_CNY_PER_HOUR   # ≈ 8.82 h
STEP_CAP_FACTOR = 2.0              # hard step cap = 2 × expected optimizer steps
FUTURE_TOLERANCE_S = 120           # clock skew allowed for "start time is now"
DEFAULT_POWEROFF_CMD = "shutdown -h now"
START_ENV = "LORA_INSTANCE_START"
POWEROFF_ENV = "LORA_POWEROFF_CMD"


class TrainDataError(ValueError):
    pass


class HoldoutCheckError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    """Raised when the cost or time/step cap says to halt."""


class GuardConfigError(ValueError):
    """A cost/time parameter would allow spending above the approved cap."""


# ---------------------------------------------------------------------------
# Paths and the holdout gate
# ---------------------------------------------------------------------------

def _resolve(path: Path | str, root: Path = ROOT) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = (root / p).resolve()
    else:
        p = p.resolve()
    return p


def assert_train_path(path: Path | str, root: Path = ROOT) -> Path:
    """Accept only files under data/train/; reject closed / holdout / eval names."""
    root = Path(root).resolve()
    train_root = (root / "data" / "train").resolve()
    p = _resolve(path, root)
    try:
        p.relative_to(train_root)
    except ValueError as exc:
        raise TrainDataError(
            f"training data must live under data/train/, got {path}"
        ) from exc
    name = p.name.casefold()
    parts = [x.casefold() for x in p.parts]
    if name == "closed.jsonl" or name.endswith("-closed.jsonl") or "closed.jsonl" in parts:
        raise TrainDataError(f"closed-book eval file is not allowed for training: {path}")
    if "holdout" in name or "holdout" in parts or name.startswith("eval"):
        raise TrainDataError(f"holdout/eval file is not allowed for training: {path}")
    if p.suffix.casefold() != ".jsonl":
        raise TrainDataError(f"training data must be .jsonl, got {path}")
    return p


def list_train_files(root: Path = ROOT) -> list[Path]:
    train = (Path(root) / "data" / "train").resolve()
    files = sorted(p for p in train.glob("*.jsonl") if p.is_file())
    for p in files:
        assert_train_path(p, root)
    if not files:
        raise TrainDataError("no .jsonl files under data/train/")
    return files


def require_holdout_clean(root: Path = ROOT, crac_raw: Path | None = None) -> None:
    import holdout  # local scripts/ is on the path when runners start

    result = holdout.run_check(Path(root), crac_raw=crac_raw)
    if not result.ok:
        raise HoldoutCheckError(
            "holdout.py check failed; refusing to train "
            f"(empty={result.empty}, issues={len(result.issues)}, warnings={result.warnings[:3]})"
        )


# ---------------------------------------------------------------------------
# Start time
# ---------------------------------------------------------------------------

def parse_start_time(value: str | None, now: datetime | None = None) -> datetime:
    """Instance start (billing clock): ISO-8601 *with* offset, or epoch seconds.

    Naive times are rejected: AutoDL shows Beijing time, and reading
    ``2026-11-21 11:00`` as UTC would blind the guard for 8 h. Times in the
    future are rejected too (elapsed would be clamped to 0).
    """
    if not value or not str(value).strip():
        raise GuardConfigError(
            f"instance start time required (--start-time or {START_ENV}); "
            "use e.g. 2026-11-21T11:00:00+08:00 or `date +%s` from the instance"
        )
    value = str(value).strip()
    try:
        if value.replace(".", "", 1).isdigit():
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GuardConfigError(f"unparseable start time {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise GuardConfigError(
            f"start time {value!r} has no timezone; add an offset such as +08:00 "
            "(AutoDL console shows Beijing time) or pass epoch seconds"
        )
    now = now or datetime.now(timezone.utc)
    if dt - now > timedelta(seconds=FUTURE_TOLERANCE_S):
        raise GuardConfigError(f"start time {dt.isoformat()} is in the future (now {now.isoformat()})")
    return dt


# ---------------------------------------------------------------------------
# Clamping cost parameters
# ---------------------------------------------------------------------------

def validate_budget(rate: float, cap_cny: float, margin_cny: float, max_hours: float | None) -> float:
    """Refuse any setting that could spend more than ¥60. Returns effective max_hours."""
    rate, cap, margin = float(rate), float(cap_cny), float(margin_cny)
    if not math.isfinite(cap) or cap <= 0 or cap > HARD_CAP_CNY:
        raise GuardConfigError(f"--cap-cny must be in (0, {HARD_CAP_CNY:g}], got {cap_cny}")
    if not math.isfinite(rate) or rate < RATE_CNY_PER_HOUR:
        raise GuardConfigError(
            f"--rate must be >= {RATE_CNY_PER_HOUR} (the RTX 6000D price); a lower rate understates cost, got {rate}"
        )
    if not math.isfinite(margin) or margin < MIN_MARGIN_CNY or margin >= cap:
        raise GuardConfigError(f"--margin-cny must be in [{MIN_MARGIN_CNY}, cap), got {margin_cny}")
    limit_hours = cap / rate
    if max_hours is None:
        return limit_hours
    mh = float(max_hours)
    if not math.isfinite(mh) or mh <= 0 or mh > limit_hours + 1e-9:
        raise GuardConfigError(
            f"--max-hours must be in (0, {limit_hours:.2f}] (= cap ¥{cap:g} / ¥{rate:g}/h), got {max_hours}"
        )
    return mh


# ---------------------------------------------------------------------------
# Step cap from the real dataset
# ---------------------------------------------------------------------------

def expected_steps(n_sequences: int, per_device_batch: int, grad_accum: int, epochs: float,
                   world_size: int = 1) -> int:
    """Optimizer steps HF Trainer will plan for ``n_sequences`` (packed) rows."""
    if n_sequences <= 0:
        raise TrainDataError("dataset has 0 training sequences")
    batches_per_epoch = math.ceil(n_sequences / (per_device_batch * world_size))
    steps_per_epoch = max(1, batches_per_epoch // grad_accum + (1 if batches_per_epoch % grad_accum else 0))
    return max(1, math.ceil(steps_per_epoch * float(epochs)))


def step_cap(expected: int, factor: float = STEP_CAP_FACTOR) -> int:
    if expected <= 0:
        raise TrainDataError("expected steps must be > 0")
    return max(2, math.ceil(expected * factor))


def packed_sequences(token_lengths: list[int], max_length: int) -> int:
    """Upper bound on packed rows: total tokens / max_length (rounded up)."""
    total = sum(int(x) for x in token_lengths)
    if total <= 0:
        raise TrainDataError("dataset has 0 tokens")
    return max(1, math.ceil(total / max_length))


# ---------------------------------------------------------------------------
# Cost guard
# ---------------------------------------------------------------------------

class CostGuard:
    def __init__(
        self,
        start: datetime,
        *,
        rate_cny_per_hour: float = RATE_CNY_PER_HOUR,
        cap_cny: float = HARD_CAP_CNY,
        margin_cny: float = SAFETY_MARGIN_CNY,
        max_hours: float | None = None,
        max_steps: int | None = None,
        poweroff_cmd: str | None = None,
        poweroff: bool = True,
    ):
        if start.tzinfo is None or start.utcoffset() is None:
            raise GuardConfigError("CostGuard needs a timezone-aware start time")
        self.max_hours = validate_budget(rate_cny_per_hour, cap_cny, margin_cny, max_hours)
        self.start = start
        self.rate = float(rate_cny_per_hour)
        self.cap = float(cap_cny)
        self.margin = float(margin_cny)
        if max_steps is not None and int(max_steps) <= 0:
            raise GuardConfigError("max_steps must be positive (it is a hard cap, not a schedule)")
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.poweroff_cmd = poweroff_cmd if poweroff_cmd is not None else (
            os.environ.get(POWEROFF_ENV) or DEFAULT_POWEROFF_CMD
        )
        self.poweroff_enabled = poweroff
        self.stopped_reason: str | None = None
        self.poweroff_ran = False

    def elapsed_hours(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise GuardConfigError("now must be timezone-aware")
        return max(0.0, (now - self.start).total_seconds() / 3600.0)

    def spent_cny(self, now: datetime | None = None) -> float:
        return self.elapsed_hours(now) * self.rate

    def deadline(self, margin_cny: float | None = None) -> datetime:
        """Wall-clock time at which spent + margin reaches the cap (or max_hours)."""
        margin = self.margin if margin_cny is None else float(margin_cny)
        hours = min((self.cap - margin) / self.rate, self.max_hours)
        return self.start + timedelta(hours=max(0.0, hours))

    def stop_reason(self, step: int | None = None, now: datetime | None = None) -> str | None:
        spent = self.spent_cny(now)
        hours = self.elapsed_hours(now)
        if spent + self.margin >= self.cap:
            return (
                f"cost guard: spent ¥{spent:.2f} + margin ¥{self.margin:.2f} "
                f">= cap ¥{self.cap:.2f}"
            )
        if hours >= self.max_hours:
            return f"time cap: {hours:.2f} h >= max {self.max_hours:.2f} h"
        if self.max_steps is not None and step is not None and step >= self.max_steps:
            return f"step cap: {step} >= max {self.max_steps}"
        return None

    def should_stop(self, step: int | None = None, now: datetime | None = None) -> bool:
        reason = self.stop_reason(step, now)
        if reason:
            self.stopped_reason = reason
            return True
        return False

    def power_off(self) -> None:
        if not self.poweroff_enabled or not self.poweroff_cmd:
            return
        subprocess.run(self.poweroff_cmd, shell=True, check=False)
        self.poweroff_ran = True


def halt_training(guard: CostGuard, save_fn, step: int | None = None, now: datetime | None = None) -> bool:
    """If a cap is hit, save the adapter (best-effort) and power off. Returns True if halted."""
    if not guard.should_stop(step=step, now=now):
        return False
    try:
        save_fn()
    finally:
        guard.power_off()
    return True


# ---------------------------------------------------------------------------
# Independent watchdog (separate process, own wall clock)
# ---------------------------------------------------------------------------

def watchdog_command(guard: CostGuard, margin_cny: float = WATCHDOG_MARGIN_CNY,
                     python: str | None = None) -> list[str]:
    deadline = guard.deadline(margin_cny)
    return [
        python or sys.executable, str(Path(__file__).resolve().parent / "lora_watchdog.py"),
        "--deadline-epoch", f"{deadline.timestamp():.0f}",
        "--poweroff-cmd", guard.poweroff_cmd,
    ]


def arm_watchdog(guard: CostGuard, pidfile: Path, margin_cny: float = WATCHDOG_MARGIN_CNY,
                 log: Path | None = None) -> int:
    """Start the detached watchdog (new session, survives a crash of this process)."""
    cmd = watchdog_command(guard, margin_cny)
    pidfile = Path(pidfile)
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    out = open(log, "ab") if log else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                            start_new_session=True, close_fds=True)
    pidfile.write_text(f"{proc.pid}\n{shlex.join(cmd)}\n", encoding="utf-8")
    return proc.pid


def is_autodl() -> bool:
    return Path("/root/autodl-tmp").is_dir() or bool(os.environ.get("AutoDLContainerUUID"))
