"""Offline verdict regressions from recorded Round-1 / Round-2 JSONL. No network."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import compute_script_verdict, load_jsonl, SEEDS_PATH, VERIFIED_DIR
from run_round2 import assemble
from run_pilot import assemble_record
from strict_check import strict_check

SEEDS = {s["id"]: s for s in load_jsonl(SEEDS_PATH)}
R1 = {r["id"]: r for r in load_jsonl(VERIFIED_DIR / "all.jsonl")}
R2 = {}
for name in ("open.jsonl", "closed.jsonl"):
    for r in load_jsonl(VERIFIED_DIR / "round2" / name):
        R2[r["id"]] = r


def _judge_from_r2(rec: dict, *, overall: str | None = None, steps=None) -> dict:
    v = rec.get("verdicts") or {}
    return {
        "verdict": overall if overall is not None else v.get("cross_model"),
        "final_correct": overall == "pass" if overall is not None else v.get("judge_final_correct"),
        "explanation_error": v.get("judge_explanation_error"),
        "fabrication": v.get("fabrication", False),
        "steps": list(steps if steps is not None else (v.get("judge_steps") or [])),
        "notes": "",
    }


def _assemble_r2(rec_id: str, *, overall: str | None = None, steps=None) -> dict:
    rec = R2[rec_id]
    seed = SEEDS[rec["seed_id"]]
    gen = {
        "question": rec.get("question"),
        "answer": rec.get("answer"),
        "explanation": rec.get("explanation"),
        "netlist": rec.get("netlist"),
    }
    return assemble(
        seed,
        gen,
        _judge_from_r2(rec, overall=overall, steps=steps),
        rec.get("mode") or "open",
        rec.get("latency_ms_generate") or 0,
        rec.get("latency_ms_judge") or 0,
    )


def test_all_steps_pass_model_fail_script_pass():
    rec = R2["ckt-bias-17-flash-closed"]
    steps = rec["verdicts"]["judge_steps"]
    assert steps and all(s.get("verdict") == "pass" for s in steps)
    # Historical model overall was fail (see model_overall_ignored); script must ignore it.
    ignored = rec["verdicts"].get("model_overall_ignored") or {}
    assert str(ignored.get("verdict")).lower() == "fail"
    out = _assemble_r2("ckt-bias-17-flash-closed", overall="fail")
    assert out["verdicts"]["cross_model"] == "pass"
    assert out["verified"] is True
    assert out["verdicts"]["verdict_source"] == "script"
    ignored = out["verdicts"]["model_overall_ignored"]
    assert str(ignored.get("verdict")).lower() == "fail"


def test_step_fail_model_pass_script_fail():
    rec = R2["ckt-lc_filter-08-flash-closed"]
    steps = rec["verdicts"]["judge_steps"]
    assert any(s.get("verdict") == "fail" for s in steps)
    ignored = rec["verdicts"].get("model_overall_ignored") or {}
    assert str(ignored.get("verdict")).lower() == "pass"  # model said pass
    out = _assemble_r2("ckt-lc_filter-08-flash-closed", overall="pass")
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verified"] is False
    assert out["verdicts"]["steps_state"] == "fail"


def test_vbe_0_45_error_is_caught():
    rec = R1["ckt-bias-17-v4-pro"]
    seed = SEEDS["ckt-bias-17"]
    assert "0.45" in (rec.get("explanation") or "")
    strict = strict_check(seed, rec["answer"], rec["explanation"])
    assert strict["explanation_error"] is True
    blob = " ".join(strict.get("failed_reasons") or []) + " " + " ".join(
        (s.get("text") or "") + " " + (s.get("reason") or "") for s in (strict.get("steps") or [])
    )
    assert "0.45" in blob
    # Even if every judge step is pass, the 0.45 V claim must fail the script verdict.
    fake_judge = {
        "verdict": "pass",
        "final_correct": True,
        "steps": [{"step": "Thevenin", "verdict": "pass", "reason": "ok"}],
    }
    new = assemble_record(
        seed,
        "deepseek-v4-pro",
        {"question": rec.get("question"), "answer": rec.get("answer"),
         "explanation": rec.get("explanation"), "netlist": rec.get("netlist")},
        fake_judge,
        0,
        0,
    )
    assert new["verdicts"]["cross_model"] == "fail"
    assert new["verified"] is False
    assert new["verdicts"]["strict_explanation_error"] is True


def test_1000x_unit_magnitude_error_is_caught():
    rec = R2["ckt-oscillator-13-flash-closed"]
    assert "571.2 kHz" in (rec.get("answer") or "") or "571.2" in (rec.get("explanation") or "")
    out = _assemble_r2("ckt-oscillator-13-flash-closed", overall="pass")
    assert out["verdicts"]["strict_explanation_error"] is True
    reasons = " ".join(out["verdicts"].get("strict_failed_reasons") or [])
    assert "5.712e+06 vs 571200" in reasons or "571200" in reasons
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verified"] is False


def test_network_is_blocked():
    import httpx
    import urllib.request
    import socket

    with pytest.raises(RuntimeError, match="forbidden"):
        httpx.Client().request("GET", "https://api.deepseek.com/models")
    with pytest.raises(RuntimeError, match="forbidden"):
        urllib.request.urlopen("https://api.deepseek.com/models")
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("api.deepseek.com", 443), timeout=1)
