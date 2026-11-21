"""Unit tests for LoRA trial guards. No GPU, no torch, no unsloth, no spend."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import lora_eval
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
    monkeypatch.setattr(lora_train, "ROOT", tmp_path)
    args = SimpleNamespace(
        rate=6.8, cap_cny=60, margin_cny=3.4, max_hours=8, max_steps=100,
        poweroff_cmd="true", no_poweroff=True,
    )
    with pytest.raises(g.HoldoutCheckError):
        lora_train.prepare(tmp_path, "2026-11-20T00:00:00+00:00", args)
    assert called["check"] == 1


def test_parse_start_time_required():
    with pytest.raises(ValueError, match="start time"):
        g.parse_start_time(None)
    with pytest.raises(ValueError, match="start time"):
        g.parse_start_time("")


def test_parse_start_time_iso_and_epoch():
    dt = g.parse_start_time("2026-11-20T12:00:00Z")
    assert dt == datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    naive = g.parse_start_time("2026-11-20T12:00:00")
    assert naive.tzinfo == timezone.utc
    epoch = g.parse_start_time("1795166400")  # 2026-11-20 12:00:00 UTC
    assert epoch == datetime.fromtimestamp(1795166400, tz=timezone.utc)


def _guard(**kwargs) -> g.CostGuard:
    start = kwargs.pop("start", datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc))
    kwargs.setdefault("poweroff", False)
    return g.CostGuard(start, **kwargs)


def test_cost_guard_stops_before_cap_with_margin():
    guard = _guard(rate_cny_per_hour=6.8, cap_cny=60.0, margin_cny=3.4, max_hours=None, max_steps=None)
    start = guard.start
    # 8.0 h * 6.8 = 54.4; 54.4 + 3.4 = 57.8 < 60 → still running
    assert guard.should_stop(now=start + timedelta(hours=8.0)) is False
    # 8.4 h * 6.8 = 57.12; 57.12 + 3.4 = 60.52 >= 60 → stop
    now = start + timedelta(hours=8.4)
    assert guard.should_stop(now=now) is True
    assert "cap" in (guard.stopped_reason or "")
    assert guard.spent_cny(now) < 60


def test_cost_guard_hard_max_hours_and_steps():
    guard = _guard(max_hours=5.0, max_steps=100, margin_cny=0, cap_cny=10_000)
    start = guard.start
    assert guard.should_stop(step=10, now=start + timedelta(hours=4.9)) is False
    assert guard.should_stop(step=10, now=start + timedelta(hours=5.0)) is True
    guard2 = _guard(max_hours=100, max_steps=100, margin_cny=0, cap_cny=10_000)
    assert guard2.should_stop(step=99, now=start) is False
    assert guard2.should_stop(step=100, now=start) is True


def test_halt_training_saves_then_powers_off(monkeypatch):
    ran = {"save": 0, "cmd": None}

    def fake_run(cmd, shell=True, check=False):
        ran["cmd"] = cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    guard = g.CostGuard(
        datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc),
        rate_cny_per_hour=6.8, cap_cny=10.0, margin_cny=1.0,
        max_hours=None, max_steps=None,
        poweroff_cmd="shutdown -h now", poweroff=True,
    )
    now = guard.start + timedelta(hours=2)  # ¥13.6 > 10-1
    halted = g.halt_training(guard, lambda: ran.__setitem__("save", ran["save"] + 1), step=1, now=now)
    assert halted is True
    assert ran["save"] == 1
    assert ran["cmd"] == "shutdown -h now"
    assert guard.poweroff_ran is True


def test_halt_training_is_noop_when_under_budget():
    guard = _guard()
    called = {"n": 0}
    assert g.halt_training(guard, lambda: called.__setitem__("n", 1), step=1, now=guard.start) is False
    assert called["n"] == 0


def _item(i, pool, gold):
    return {"id": i, "pool": pool, "gold": gold, "question": "q", "choices": ["a", "b", "c", "d"]}


def test_eval_reports_base_and_adapter_accuracy_per_pool():
    """Must report base vs adapter separately for all four pools; not overall alone."""
    items = (
        [_item("t1", "ncvec-technician", "A")] * 41
        + [_item("g1", "ncvec-general", "B")] * 42
        + [_item("e1", "ncvec-extra", "C")] * 60
        + [_item("c1", "crac-2025", "D")] * 138
    )
    # Give unique ids so lookups work.
    items = [
        {**it, "id": f"{it['id']}-{n}"}
        for n, it in enumerate(items)
    ]
    base_preds = {it["id"]: it["gold"] for it in items}  # all correct
    adapter_preds = dict(base_preds)
    # Adapter is worse on CRAC (Chinese, English-only training) and better on Technician.
    for it in items:
        if it["pool"] == "crac-2025":
            adapter_preds[it["id"]] = "A"  # wrong (gold D)
        if it["pool"] == "ncvec-technician":
            pass  # still all correct
    # Make base miss half of General so the two columns differ.
    for it in items:
        if it["pool"] == "ncvec-general" and it["id"].endswith(("0", "2", "4", "6", "8")):
            base_preds[it["id"]] = "A"  # gold is B

    result = lora_eval.score_predictions(items, base_preds, adapter_preds)
    report = lora_eval.format_report(result)

    for name, expected_n, label in (
        ("ncvec-technician", 41, "Technician"),
        ("ncvec-general", 42, "General"),
        ("ncvec-extra", 60, "Extra"),
        ("crac-2025", 138, "CRAC"),
    ):
        assert name in result["pools"]
        pool = result["pools"][name]
        assert pool["label"] == label
        assert pool["expected_n"] == expected_n
        assert pool["base"]["n"] == expected_n
        assert pool["adapter"]["n"] == expected_n
        assert "accuracy" in pool["base"] and "accuracy" in pool["adapter"]
        assert "Base acc" in report and "Adapter acc" in report
        assert label in report

    # Same item counts for base and adapter (identical set).
    for name in lora_eval.POOL_ORDER:
        assert result["pools"][name]["base"]["n"] == result["pools"][name]["adapter"]["n"]
    assert result["decoding"] == lora_eval.DECODING

    assert result["pools"]["crac-2025"]["adapter"]["accuracy"] == 0.0
    assert result["pools"]["crac-2025"]["base"]["accuracy"] == 1.0
    assert result["pools"]["ncvec-technician"]["base"]["accuracy"] == 1.0
    assert result["pools"]["ncvec-technician"]["adapter"]["accuracy"] == 1.0
    assert result["overall"]["base"]["n"] == 281  # additional, not a substitute

    assert "CRAC" in result["note_zh"] and "英文" in result["note_zh"]
    assert "Chinese" in result["note_en"] and "English only" in result["note_en"]
    assert lora_eval.NOTE_ZH in report and lora_eval.NOTE_EN in report
    # Must not be an overall-only table: all four labels appear as row headers.
    for label in ("Technician", "General", "Extra", "CRAC"):
        assert f"| {label} |" in report


def test_gold_letter_handles_prose_and_multikey():
    assert lora_eval.gold_letter("C. Advancing skills in the technical and communication phases") == "C"
    assert lora_eval.gold_letter("AC") == "AC"
    assert lora_eval.gold_letter("答案：AC") == "AC"
    assert lora_eval.gold_letter("A") == "A"
