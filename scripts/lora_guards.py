"""LoRA trial safety guards (no GPU, no third-party imports).

1. Training may read JSONL only from data/train/. Any other path, a
   closed-book file, or a holdout/eval file is rejected.
2. ``holdout.py check`` must pass before training; a non-zero style
   failure (empty dir, leaks, closed/unverified rows) aborts.
3. Wall-clock cost guard at ¥6.8/h from the instance start time. Save
   the adapter and power off before the ¥60 cap, with a safety margin.
   A hard max-steps / max-hours cap is also enforced.

This module is safe to import in unit tests without torch or unsloth.
"""
from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE_CNY_PER_HOUR = 6.8
HARD_CAP_CNY = 60.0
# Stop this many yuan before the hard cap so save + shutdown still fit.
SAFETY_MARGIN_CNY = 3.4  # 30 minutes at ¥6.8/h
DEFAULT_MAX_HOURS = 8.0  # ¥54.4, under the cap even without the margin
DEFAULT_MAX_STEPS = 10_000
DEFAULT_POWEROFF_CMD = "shutdown -h now"
START_ENV = "LORA_INSTANCE_START"
POWEROFF_ENV = "LORA_POWEROFF_CMD"
RATE_ENV = "LORA_RATE_CNY_PER_HOUR"


class TrainDataError(ValueError):
    pass


class HoldoutCheckError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    """Raised when the cost or time/step cap says to halt training."""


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


def parse_start_time(value: str | None) -> datetime:
    """ISO-8601 or epoch seconds. Naive timestamps are treated as UTC."""
    if not value:
        raise ValueError(
            f"instance start time required (--start-time or {START_ENV}); "
            "do not silently assume process start, billing may have begun earlier"
        )
    value = value.strip()
    if value.isdigit() or (value.replace(".", "", 1).isdigit() and value.count(".") < 2):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    iso = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class CostGuard:
    def __init__(
        self,
        start: datetime,
        *,
        rate_cny_per_hour: float = RATE_CNY_PER_HOUR,
        cap_cny: float = HARD_CAP_CNY,
        margin_cny: float = SAFETY_MARGIN_CNY,
        max_hours: float | None = DEFAULT_MAX_HOURS,
        max_steps: int | None = DEFAULT_MAX_STEPS,
        poweroff_cmd: str | None = None,
        poweroff: bool = True,
    ):
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        self.start = start
        self.rate = float(rate_cny_per_hour)
        self.cap = float(cap_cny)
        self.margin = float(margin_cny)
        self.max_hours = max_hours
        self.max_steps = max_steps
        self.poweroff_cmd = poweroff_cmd if poweroff_cmd is not None else (
            os.environ.get(POWEROFF_ENV) or DEFAULT_POWEROFF_CMD
        )
        self.poweroff_enabled = poweroff
        self.stopped_reason: str | None = None
        self.poweroff_ran = False

    def elapsed_hours(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return max(0.0, (now - self.start).total_seconds() / 3600.0)

    def spent_cny(self, now: datetime | None = None) -> float:
        return self.elapsed_hours(now) * self.rate

    def stop_reason(self, step: int | None = None, now: datetime | None = None) -> str | None:
        spent = self.spent_cny(now)
        hours = self.elapsed_hours(now)
        if spent + self.margin >= self.cap:
            return (
                f"cost guard: spent ¥{spent:.2f} + margin ¥{self.margin:.2f} "
                f">= cap ¥{self.cap:.2f}"
            )
        if self.max_hours is not None and hours >= self.max_hours:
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
        if not self.poweroff_enabled:
            return
        if not self.poweroff_cmd:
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
