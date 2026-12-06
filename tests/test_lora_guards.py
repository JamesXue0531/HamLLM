"""Unit tests for LoRA trial guards. No GPU, no torch, no unsloth, no spend."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import lora_guards as g
import lora_train


def test_assert_train_path_accepts_only_data_train(tmp_path):
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    ok = train / "fcc_part97_v1.jsonl"
    ok.write_text("{}\n", encoding="utf-8")
    assert g.assert_train_path(ok, root=tmp_path) == ok.resolve()
    assert g.assert_train_path("data/train/fcc_part97_v1.jsonl", root=tmp_path) == ok.resolve()


@pytest.mark.parametrize("rel", [
    "data/verified/fcc_part97/open.jsonl",
    "data/verified/fcc_part97/closed.jsonl",
    "data/eval/holdout_v1.json",
    "data/train/closed.jsonl",
    "data/train/holdout_leak.jsonl",
    "data/seeds/seeds.jsonl",
    "elsewhere.jsonl",
])
def test_assert_train_path_rejects_other_paths(tmp_path, rel):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}\n", encoding="utf-8")
    with pytest.raises(g.TrainDataError):
        g.assert_train_path(p, root=tmp_path)


def test_assert_train_path_rejects_escape_via_dotdot(tmp_path):
    verified = tmp_path / "data" / "verified"
    verified.mkdir(parents=True)
    sneak = verified / "open.jsonl"
    sneak.write_text("{}\n", encoding="utf-8")
    with pytest.raises(g.TrainDataError):
        g.assert_train_path(tmp_path / "data" / "train" / ".." / "verified" / "open.jsonl", root=tmp_path)


def test_list_train_files_fails_when_empty(tmp_path):
    (tmp_path / "data" / "train").mkdir(parents=True)
    with pytest.raises(g.TrainDataError, match="no .jsonl"):
        g.list_train_files(tmp_path)


def test_require_holdout_clean_aborts_on_failure(monkeypatch):
    monkeypatch.setattr(
        "holdout.run_check",
        lambda root, crac_raw=None: SimpleNamespace(ok=False, empty=True, issues=["empty"], warnings=[]),
    )
    with pytest.raises(g.HoldoutCheckError):
        g.require_holdout_clean()


def test_require_holdout_clean_passes_when_check_ok(monkeypatch):
    monkeypatch.setattr(
        "holdout.run_check",
        lambda root, crac_raw=None: SimpleNamespace(ok=True, empty=False, issues=[], warnings=[]),
    )
    g.require_holdout_clean()


NOW = datetime(2026, 11, 21, 3, 0, tzinfo=timezone.utc)


def _args(**kw):
    base = dict(epochs=2, rate=6.8, cap_cny=60, margin_cny=3.4, max_hours=None,
                poweroff_cmd="true", no_poweroff=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_prepare_runs_holdout_check_before_reading_train(tmp_path, monkeypatch):
    """Training must not start if holdout.py check would exit non-zero."""
    called = {"check": 0}

    def fail_check(root, crac_raw=None):
        called["check"] += 1
        return SimpleNamespace(ok=False, empty=True, issues=["no files"], warnings=[])

    monkeypatch.setattr("holdout.run_check", fail_check)
    (tmp_path / "data" / "train").mkdir(parents=True)
    (tmp_path / "data" / "train" / "ok.jsonl").write_text(
        json.dumps({"id": "x", "question": "q", "answer": "A"}) + "\n", encoding="utf-8"
    )
    start = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    with pytest.raises(g.HoldoutCheckError):
        lora_train.prepare(tmp_path, start, _args())
    assert called["check"] == 1


# --- round 10 #6: start time ------------------------------------------------

def test_parse_start_time_required():
    with pytest.raises(g.GuardConfigError, match="start time"):
        g.parse_start_time(None)
    with pytest.raises(g.GuardConfigError, match="start time"):
        g.parse_start_time("")


def test_parse_start_time_iso_with_offset_and_epoch():
    assert g.parse_start_time("2026-11-21T02:00:00Z", now=NOW) == datetime(2026, 11, 21, 2, tzinfo=timezone.utc)
    bj = g.parse_start_time("2026-11-21T10:00:00+08:00", now=NOW)
    assert bj == datetime(2026, 11, 21, 2, tzinfo=timezone.utc)
    assert g.parse_start_time("1795143600", now=NOW) == datetime.fromtimestamp(1795143600, tz=timezone.utc)


@pytest.mark.parametrize("naive", ["2026-11-21 11:00", "2026-11-21T11:00:00", "2026-11-21"])
def test_parse_start_time_rejects_naive(naive):
    with pytest.raises(g.GuardConfigError, match="timezone"):
        g.parse_start_time(naive, now=NOW)


def test_parse_start_time_rejects_future():
    with pytest.raises(g.GuardConfigError, match="future"):
        g.parse_start_time("2026-11-21T12:00:00+08:00", now=NOW)  # 04:00Z > 03:00Z
    # small clock skew is tolerated
    g.parse_start_time((NOW + timedelta(seconds=30)).isoformat(), now=NOW)


def test_parse_start_time_rejects_garbage():
    with pytest.raises(g.GuardConfigError):
        g.parse_start_time("yesterday", now=NOW)


def test_cost_guard_rejects_naive_start():
    with pytest.raises(g.GuardConfigError):
        g.CostGuard(datetime(2026, 11, 21, 3, 0))


# --- budget clamps ------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(cap_cny=60.01), dict(cap_cny=100), dict(cap_cny=0), dict(cap_cny=float("nan")),
    dict(rate=6.0), dict(rate=0), dict(margin_cny=0), dict(margin_cny=1.0), dict(margin_cny=60),
    dict(max_hours=8.9), dict(max_hours=24), dict(max_hours=0), dict(max_hours=-1),
    dict(cap_cny=30, max_hours=5),  # 5 h × 6.8 = 34 > 30
])
def test_validate_budget_refuses_over_cap(kw):
    args = dict(rate=6.8, cap_cny=60, margin_cny=3.4, max_hours=None)
    args.update(kw)
    with pytest.raises(g.GuardConfigError):
        g.validate_budget(args["rate"], args["cap_cny"], args["margin_cny"], args["max_hours"])


def test_validate_budget_defaults_and_limit():
    assert g.validate_budget(6.8, 60, 3.4, None) == pytest.approx(60 / 6.8)
    assert g.validate_budget(6.8, 60, 3.4, 8.8) == 8.8
    assert g.MAX_HOURS_LIMIT * g.RATE_CNY_PER_HOUR == pytest.approx(60.0)


def test_train_cli_refuses_cap_above_60(tmp_path):
    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    with pytest.raises(g.GuardConfigError):
        lora_train.train(["--start-time", start, "--cap-cny", "80", "--dry-run", "--root", str(tmp_path)])
    with pytest.raises(g.GuardConfigError):
        lora_train.train(["--start-time", start, "--max-hours", "10", "--dry-run", "--root", str(tmp_path)])
    with pytest.raises(g.GuardConfigError, match="timezone"):
        lora_train.train(["--start-time", "2026-11-21 11:00", "--dry-run", "--root", str(tmp_path)])


def _guard(**kwargs) -> g.CostGuard:
    start = kwargs.pop("start", datetime.now(timezone.utc) - timedelta(minutes=1))
    kwargs.setdefault("poweroff", False)
    return g.CostGuard(start, **kwargs)


def test_cost_guard_stops_before_cap_with_margin():
    guard = _guard()
    start = guard.start
    assert guard.should_stop(now=start + timedelta(hours=8.0)) is False   # 54.4 + 3.4 < 60
    now = start + timedelta(hours=8.4)                                    # 57.12 + 3.4 >= 60
    assert guard.should_stop(now=now) is True
    assert "cap" in (guard.stopped_reason or "")
    assert guard.spent_cny(now) < 60
    assert guard.deadline() == start + timedelta(hours=(60 - 3.4) / 6.8)
    assert guard.deadline(g.WATCHDOG_MARGIN_CNY) > guard.deadline()
    assert guard.spent_cny(guard.deadline(g.WATCHDOG_MARGIN_CNY)) < 60


def test_cost_guard_max_hours_and_steps():
    guard = _guard(max_hours=5.0, max_steps=100)
    start = guard.start
    assert guard.should_stop(step=10, now=start + timedelta(hours=4.9)) is False
    assert guard.should_stop(step=10, now=start + timedelta(hours=5.0)) is True
    guard2 = _guard(max_steps=100)
    assert guard2.should_stop(step=99, now=start) is False
    assert guard2.should_stop(step=100, now=start) is True
    with pytest.raises(g.GuardConfigError):
        _guard(max_steps=0)


def test_halt_training_saves_then_powers_off(monkeypatch):
    ran = {"save": 0, "cmd": None}
    monkeypatch.setattr(g.subprocess, "run", lambda cmd, shell=True, check=False: ran.__setitem__("cmd", cmd))
    guard = g.CostGuard(datetime.now(timezone.utc), cap_cny=10.0, margin_cny=2.0,
                        poweroff_cmd="shutdown -h now", poweroff=True)
    now = guard.start + timedelta(hours=2)  # ¥13.6 > 10 - 2
    assert g.halt_training(guard, lambda: ran.__setitem__("save", ran["save"] + 1), step=1, now=now) is True
    assert ran == {"save": 1, "cmd": "shutdown -h now"}
    assert guard.poweroff_ran is True


def test_halt_training_is_noop_when_under_budget():
    guard = _guard()
    called = {"n": 0}
    assert g.halt_training(guard, lambda: called.__setitem__("n", 1), step=1, now=guard.start) is False
    assert called["n"] == 0


# --- round 10 #1: schedule and step cap --------------------------------------

def test_expected_steps_matches_hf_formula():
    # 1,357 rows, batch 8, grad-accum 2 → 170 batches → 85 steps/epoch
    assert g.expected_steps(1357, 8, 2, 2) == 170
    assert g.expected_steps(1357, 8, 2, 1) == 85
    assert g.expected_steps(17, 8, 2, 3) == 6     # 3 batches → 2 steps/epoch
    assert g.step_cap(170) == 340
    with pytest.raises(g.TrainDataError):
        g.expected_steps(0, 8, 2, 2)


def test_packed_sequences_estimate():
    assert g.packed_sequences([1000] * 10, 2048) == 5
    with pytest.raises(g.TrainDataError):
        g.packed_sequences([], 2048)


def test_sft_config_never_passes_positive_max_steps():
    fields = {"output_dir", "num_train_epochs", "max_steps", "per_device_train_batch_size",
              "gradient_accumulation_steps", "learning_rate", "logging_steps", "save_strategy",
              "save_total_limit", "bf16", "seed", "report_to", "packing", "dataset_text_field",
              "max_length", "use_cpu"}
    kw = lora_train.sft_config_kwargs(fields, out=Path("/tmp/o"), epochs=2, lr=2e-4, on_cpu=False)
    assert kw["max_steps"] == -1 and kw["num_train_epochs"] == 2.0
    assert kw["max_length"] == lora_train.MAX_SEQ and "max_seq_length" not in kw
    assert kw["packing"] is False and kw["bf16"] is True
    old = (fields - {"max_length"}) | {"max_seq_length"}
    assert lora_train.sft_config_kwargs(old, out=Path("/tmp/o"), epochs=2, lr=2e-4, on_cpu=False)["max_seq_length"]
    cpu = lora_train.sft_config_kwargs(fields, out=Path("/tmp/o"), epochs=2, lr=2e-4, on_cpu=True)
    assert cpu["use_cpu"] is True and cpu["bf16"] is False
    with pytest.raises(RuntimeError):
        lora_train.sft_config_kwargs(fields - {"packing"}, out=Path("/tmp/o"), epochs=2, lr=2e-4, on_cpu=False)


def test_trainer_tokenizer_kwarg_by_version():
    assert lora_train.trainer_tokenizer_kwarg({"processing_class", "model"}, "T") == {"processing_class": "T"}
    assert lora_train.trainer_tokenizer_kwarg({"tokenizer"}, "T") == {"tokenizer": "T"}
    with pytest.raises(RuntimeError):
        lora_train.trainer_tokenizer_kwarg({"model"}, "T")


def test_epochs_bounded(tmp_path):
    start = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    for bad in (0, 4, 10_000):
        with pytest.raises(SystemExit):
            lora_train.prepare(tmp_path, start, _args(epochs=bad))


class _Base:
    pass


def _state(**kw):
    return SimpleNamespace(**kw)


def test_guard_callback_subclasses_base_and_refuses_oversized_plan():
    guard = _guard(max_steps=10)
    cls = lora_train.make_guard_callback(_Base, guard, lambda: None, hard_step_cap=10)
    assert issubclass(cls, _Base)
    cb = cls()
    control = SimpleNamespace(should_training_stop=False)
    cb.on_train_begin(None, _state(max_steps=11), control)
    assert control.should_training_stop is True and "hard cap" in guard.stopped_reason
    control2 = SimpleNamespace(should_training_stop=False)
    cb2 = lora_train.make_guard_callback(_Base, _guard(max_steps=10), lambda: None, 10)()
    cb2.on_train_begin(None, _state(max_steps=10), control2)
    assert control2.should_training_stop is False


def test_guard_callback_is_a_real_trainer_callback():
    transformers = pytest.importorskip("transformers")
    cls = lora_train.make_guard_callback(transformers.TrainerCallback, _guard(max_steps=5), lambda: None, 5)
    cb = cls()
    assert isinstance(cb, transformers.TrainerCallback)
    for name in ("on_init_end", "on_epoch_begin", "on_log", "on_save", "on_train_end"):
        assert callable(getattr(cb, name))


def test_guard_callback_stops_at_step_cap():
    saved = {"n": 0}
    guard = _guard(max_steps=3)
    cb = lora_train.make_guard_callback(_Base, guard, lambda: saved.__setitem__("n", 1), 6)()
    control = SimpleNamespace(should_training_stop=False)
    cb.on_step_end(None, _state(global_step=2), control)
    assert control.should_training_stop is False
    cb.on_step_end(None, _state(global_step=3), control)
    assert control.should_training_stop is True and saved["n"] == 1


# --- round 10 #7: power-off on normal exit / crash, watchdog ---------------

def _train_env(monkeypatch, tmp_path, *, fail_in=None):
    """Patch the heavy parts of lora_train.train so the real control flow runs."""
    ran = {"poweroff": 0, "saved": 0}
    guard = _guard(poweroff=True, poweroff_cmd="true")
    monkeypatch.setattr(guard, "power_off", lambda: ran.__setitem__("poweroff", ran["poweroff"] + 1))
    msgs = [lora_format_msgs()]
    monkeypatch.setattr(lora_train, "prepare", lambda root, st, args: (msgs, {"n_records": 1}, guard, []))

    class M:
        def save_pretrained(self, path):
            ran["saved"] += 1

    def load_model(args):
        if fail_in == "load":
            raise RuntimeError("download failed")
        return M(), M()

    monkeypatch.setattr(lora_train, "load_model", load_model)
    import sys as _sys
    import types
    for name, mod in (("trl", types.SimpleNamespace(SFTConfig=None, SFTTrainer=None)),
                      ("transformers", types.SimpleNamespace(TrainerCallback=_Base, __version__="4.56.2")),
                      ("datasets", types.SimpleNamespace(Dataset=None))):
        monkeypatch.setitem(_sys.modules, name, mod)
    monkeypatch.setattr(lora_train, "render_texts", lambda tok, ex: (_ for _ in ()).throw(RuntimeError("boom"))
                        if fail_in == "render" else ["x"])
    return ran, guard


def lora_format_msgs():
    import lora_format
    return lora_format.mc_messages("Q?", ["a", "b", "c", "d"], key="A")


@pytest.mark.parametrize("fail_in", ["load", "render"])
def test_crash_still_saves_and_powers_off(monkeypatch, tmp_path, fail_in):
    ran, guard = _train_env(monkeypatch, tmp_path, fail_in=fail_in)
    with pytest.raises(RuntimeError):
        lora_train.train(["--start-time", "1", "--out", str(tmp_path / "o"), "--poweroff-on-exit", "yes"])
    assert ran["poweroff"] == 1
    assert ran["saved"] == (0 if fail_in == "load" else 2)  # model + tokenizer saved once


def test_poweroff_on_exit_flag(monkeypatch, tmp_path):
    ran, _ = _train_env(monkeypatch, tmp_path, fail_in="render")
    with pytest.raises(RuntimeError):
        lora_train.train(["--start-time", "1", "--out", str(tmp_path / "o"), "--poweroff-on-exit", "no"])
    assert ran["poweroff"] == 0
    monkeypatch.setattr(lora_train, "is_autodl", lambda: True)
    assert lora_train.poweroff_on_exit(SimpleNamespace(no_poweroff=False, poweroff_on_exit="auto")) is True
    monkeypatch.setattr(lora_train, "is_autodl", lambda: False)
    assert lora_train.poweroff_on_exit(SimpleNamespace(no_poweroff=False, poweroff_on_exit="auto")) is False
    assert lora_train.poweroff_on_exit(SimpleNamespace(no_poweroff=True, poweroff_on_exit="yes")) is False


def test_normal_completion_powers_off(monkeypatch, tmp_path):
    """Full train() path with fake trainer: normal end → save + power off."""
    ran, guard = _train_env(monkeypatch, tmp_path)
    import sys as _sys
    import types

    class FakeTrainer:
        def __init__(self, model, args, train_dataset, callbacks, processing_class=None):
            assert processing_class is not None
            self.callbacks = callbacks
            self.state = SimpleNamespace(global_step=4, max_steps=4)

        def train(self):
            control = SimpleNamespace(should_training_stop=False)
            for cb in self.callbacks:
                cb.on_train_begin(None, self.state, control)
            return SimpleNamespace(training_loss=1.0)

    import dataclasses

    @dataclasses.dataclass
    class FakeConfig:
        output_dir: str = ""
        num_train_epochs: float = 1
        max_steps: int = -1
        per_device_train_batch_size: int = 1
        gradient_accumulation_steps: int = 1
        learning_rate: float = 0
        logging_steps: int = 1
        save_strategy: str = ""
        save_total_limit: int = 0
        bf16: bool = False
        seed: int = 0
        report_to: str = ""
        packing: bool = False
        dataset_text_field: str = ""
        max_length: int = 0
        use_cpu: bool = False

    trl = types.SimpleNamespace(SFTConfig=FakeConfig, SFTTrainer=FakeTrainer)
    tr = types.SimpleNamespace(TrainerCallback=_Base, __version__="4.56.2")
    ds = types.SimpleNamespace(Dataset=SimpleNamespace(from_dict=lambda d: d))
    monkeypatch.setitem(_sys.modules, "trl", trl)
    monkeypatch.setitem(_sys.modules, "transformers", tr)
    monkeypatch.setitem(_sys.modules, "datasets", ds)

    class Tok:
        def __call__(self, t, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

        def save_pretrained(self, p):
            ran["saved"] += 1

    monkeypatch.setattr(lora_train, "load_model", lambda args: (Tok(), Tok()))
    rc = lora_train.train(["--start-time", "1", "--out", str(tmp_path / "o"), "--poweroff-on-exit", "yes"])
    assert rc == 0 and ran["poweroff"] == 1 and ran["saved"] == 2
    cfg = json.loads((tmp_path / "o" / "run_config.json").read_text())
    assert cfg["expected_steps"] == 2 and cfg["hard_step_cap"] == 4  # 1 row × 2 epochs
    summary = json.loads((tmp_path / "o" / "train_summary.json").read_text())
    assert summary["planned_steps"] == 4


def test_watchdog_command_and_deadline():
    guard = _guard(poweroff_cmd="shutdown -h now")
    cmd = g.watchdog_command(guard, python="py")
    i = cmd.index("--deadline-epoch")
    deadline = float(cmd[i + 1])
    assert deadline == pytest.approx(guard.deadline(g.WATCHDOG_MARGIN_CNY).timestamp(), abs=1)
    assert cmd[cmd.index("--poweroff-cmd") + 1] == "shutdown -h now"
    assert cmd[1].endswith("lora_watchdog.py")


def test_watchdog_runs_poweroff_after_deadline(monkeypatch):
    import lora_watchdog as wd

    clock = {"t": 1000.0}
    calls = []
    monkeypatch.setattr(wd.subprocess, "run", lambda cmd, shell, check: calls.append(cmd) or SimpleNamespace(returncode=0))
    rc = wd.run(1065.0, "echo off", sleep=lambda s: clock.__setitem__("t", clock["t"] + s), clock=lambda: clock["t"])
    assert rc == 0 and calls == ["echo off"] and clock["t"] >= 1065.0


def test_arm_watchdog_is_detached_and_fires(tmp_path):
    """Real process: survives independently and runs the command at the deadline."""
    marker = tmp_path / "off"
    guard = g.CostGuard(datetime.now(timezone.utc) - timedelta(hours=(60 - g.WATCHDOG_MARGIN_CNY) / 6.8)
                        + timedelta(seconds=1), poweroff_cmd=f"touch {marker}", poweroff=True)
    pid = g.arm_watchdog(guard, tmp_path / "wd.pid", log=tmp_path / "wd.log")
    import os
    import time
    assert os.getsid(pid) != os.getsid(0)  # own session
    for _ in range(50):
        if marker.exists():
            break
        time.sleep(0.1)
    assert marker.exists()
    assert str(pid) in (tmp_path / "wd.pid").read_text()


def test_pipeline_powers_off_after_failure_and_success(monkeypatch, tmp_path):
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    offs = []
    monkeypatch.setattr(g.CostGuard, "power_off", lambda self: offs.append(1))
    armed = []

    def arm(guard, pidfile, margin, log=None):
        armed.append(guard.deadline(margin))
        return 4242

    for rcs, want_rc in (([0, 1, 0], 1), ([0, 0, 0], 0)):
        calls = []
        seq = iter(rcs)

        def runner(cmd, cwd):
            calls.append(cmd)
            return SimpleNamespace(returncode=next(seq))

        args = lp.parse_args(["--start-time", start, "--log-dir", str(tmp_path)])
        offs.clear()
        assert lp.run_pipeline(args, runner=runner, arm=arm) == want_rc
        assert offs == [1]
        assert len(calls) == (2 if want_rc else 3)
        assert "--poweroff-on-exit" in calls[1] and calls[1][calls[1].index("--poweroff-on-exit") + 1] == "no"
    assert armed
    status = json.loads((tmp_path / "pipeline_status.json").read_text())
    assert status["watchdog_pid"] == 4242


def test_pipeline_rejects_naive_start_and_big_cap(tmp_path):
    import lora_pipeline as lp

    with pytest.raises(g.GuardConfigError):
        lp.run_pipeline(lp.parse_args(["--start-time", "2026-11-21 11:00", "--log-dir", str(tmp_path)]))
    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    with pytest.raises(g.GuardConfigError):
        lp.run_pipeline(lp.parse_args(["--start-time", start, "--cap-cny", "61", "--log-dir", str(tmp_path)]))


def test_smoke_steps_allowed_on_gpu():
    args = lora_train._parse_args(["--smoke-steps", "2"])
    assert args.smoke_steps == 2
    assert args.cpu is False
    assert args.backend == "unsloth"
    assert args.no_poweroff is False


def test_smoke_steps_still_works_with_cpu():
    args = lora_train._parse_args(["--cpu", "--smoke-steps", "2"])
    assert args.smoke_steps == 2
    assert args.cpu is True
    assert args.backend == "peft"
    assert args.no_poweroff is True


def test_smoke_steps_rejects_negative():
    with pytest.raises(SystemExit):
        lora_train._parse_args(["--smoke-steps", "-1"])


def test_gpu_smoke_does_not_power_off_by_default(monkeypatch):
    monkeypatch.setattr(lora_train, "is_autodl", lambda: True)
    args = SimpleNamespace(no_poweroff=False, poweroff_on_exit="auto", smoke_steps=2)
    assert lora_train.poweroff_on_exit(args) is False
    args.smoke_steps = 0
    assert lora_train.poweroff_on_exit(args) is True


def test_gpu_smoke_powers_off_when_explicitly_yes():
    args = SimpleNamespace(no_poweroff=False, poweroff_on_exit="yes", smoke_steps=2)
    assert lora_train.poweroff_on_exit(args) is True
    args = SimpleNamespace(no_poweroff=False, poweroff_on_exit="no", smoke_steps=2)
    assert lora_train.poweroff_on_exit(args) is False


def test_pipeline_passes_model_to_train_and_eval():
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    args = lp.parse_args(["--start-time", start, "--model", "/tmp/local-qwen"])
    steps = {name: cmd for name, cmd in lp.build_steps(args, "py")}
    assert steps["train"][steps["train"].index("--model") + 1] == "/tmp/local-qwen"
    assert steps["eval"][steps["eval"].index("--model") + 1] == "/tmp/local-qwen"
    args = lp.parse_args(["--start-time", start])
    steps = {name: cmd for name, cmd in lp.build_steps(args, "py")}
    assert steps["train"][steps["train"].index("--model") + 1] == "Qwen/Qwen3-8B"
    assert steps["eval"][steps["eval"].index("--model") + 1] == "Qwen/Qwen3-8B"


def test_pipeline_smoke_skips_eval_and_does_not_power_off(tmp_path):
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    marker = tmp_path / "off"
    calls = []

    def runner(cmd, cwd):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    args = lp.parse_args([
        "--start-time", start, "--log-dir", str(tmp_path),
        "--smoke-steps", "2", "--model", "/tmp/local-qwen",
        "--poweroff-cmd", f"touch {marker}", "--no-watchdog",
    ])
    assert lp.run_pipeline(args, runner=runner, arm=lambda *a, **k: 0) == 0
    assert len(calls) == 2
    assert calls[1][calls[1].index("--smoke-steps") + 1] == "2"
    assert calls[1][calls[1].index("--model") + 1] == "/tmp/local-qwen"
    assert "--poweroff-on-exit" in calls[1] and calls[1][calls[1].index("--poweroff-on-exit") + 1] == "no"
    assert not any("lora_eval.py" in str(part) for cmd in calls for part in cmd)
    assert not marker.exists()
    status = json.loads((tmp_path / "pipeline_status.json").read_text())
    assert [s["name"] for s in status["steps"]] == ["holdout_check", "train"]


def test_pipeline_rejects_negative_smoke_steps():
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    with pytest.raises(SystemExit):
        lp.parse_args(["--start-time", start, "--smoke-steps", "-1"])


def test_pipeline_smoke_isolates_default_out_dir():
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    real_args = lp.parse_args(["--start-time", start])
    smoke_args = lp.parse_args(["--start-time", start, "--smoke-steps", "2"])
    custom_args = lp.parse_args(["--start-time", start, "--smoke-steps", "2", "--out", "custom/dir"])
    assert real_args.out == lp.DEFAULT_OUT
    assert smoke_args.out == lp.DEFAULT_SMOKE_OUT
    assert smoke_args.out != real_args.out
    assert custom_args.out == "custom/dir"


def test_pipeline_forwards_budget_and_colab_flags():
    import lora_pipeline as lp

    start = str(int(datetime.now(timezone.utc).timestamp()) - 60)
    args = lp.parse_args([
        "--start-time", start,
        "--rate", "10.0", "--cap-cny", "50.0", "--margin-cny", "5.0", "--max-hours", "4.0",
        "--no-poweroff", "--crac-raw", "/tmp/crac-all.txt",
        "--batch-size", "16", "--grad-accum", "1", "--lora-r", "32", "--lora-alpha", "64",
        "--eval-batch-size", "32",
    ])
    steps = {name: cmd for name, cmd in lp.build_steps(args, "py")}
    assert steps["holdout_check"][-2:] == ["--raw", "/tmp/crac-all.txt"]
    for step_name in ("train", "eval"):
        cmd = steps[step_name]
        assert cmd[cmd.index("--rate") + 1] == "10.0"
        assert cmd[cmd.index("--cap-cny") + 1] == "50.0"
        assert cmd[cmd.index("--margin-cny") + 1] == "5.0"
        assert cmd[cmd.index("--max-hours") + 1] == "4.0"
        assert "--no-poweroff" in cmd
        assert cmd[cmd.index("--crac-raw") + 1] == "/tmp/crac-all.txt"
    assert steps["train"][steps["train"].index("--batch-size") + 1] == "16"
    assert steps["train"][steps["train"].index("--lora-r") + 1] == "32"
    assert steps["eval"][steps["eval"].index("--batch-size") + 1] == "32"


