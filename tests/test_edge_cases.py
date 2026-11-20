"""Edge-case tests by 测试工程师 / Edge-case tests by the test engineer.

Offline only (conftest blocks network). Covers judge output that is missing,
empty, malformed, or ambiguous. A record must never count as verified unless
the judge actually returned per-step results.
仅离线运行。覆盖核验模型输出缺失、为空、格式错误或含糊的情况：
核验模型没有给出逐步结果时，记录绝不能算作"已核验通过"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import compute_script_verdict, load_jsonl, SEEDS_PATH, VERIFIED_DIR
from run_round2 import assemble, extract_json_lenient

SEEDS = {s["id"]: s for s in load_jsonl(SEEDS_PATH)}
R2 = {}
for name in ("open.jsonl", "closed.jsonl"):
    for r in load_jsonl(VERIFIED_DIR / "round2" / name):
        R2[r["id"]] = r

GOOD_ID = "ckt-bias-17-flash-closed"  # recompute passes, all judge steps pass


def _assemble(judge):
    rec = R2[GOOD_ID]
    gen = {k: rec.get(k) for k in ("question", "answer", "explanation", "netlist")}
    return assemble(SEEDS[rec["seed_id"]], gen, judge, rec.get("mode") or "closed", 0, 0)


# ---- sanity: the good record really passes with its real steps ----
def test_good_record_passes_with_real_steps():
    steps = R2[GOOD_ID]["verdicts"]["judge_steps"]
    out = _assemble({"steps": steps})
    assert out["verified"] is True


# ---- missing / empty judge output must NOT be verified ----
MISSING_JUDGE_CASES = {
    "judge_none (API error / timeout / JSON parse failed)": None,
    "judge_empty_dict": {},
    "steps_empty_list": {"verdict": "pass", "steps": []},
    "steps_missing_verdict": {"steps": [{"step": "a"}, {"step": "b", "verdict": ""}]},
    "steps_not_a_list": {"verdict": "pass", "steps": "all good"},
    "steps_non_dict_items": {"steps": ["pass", "pass"]},
}


@pytest.mark.parametrize("judge", MISSING_JUDGE_CASES.values(), ids=MISSING_JUDGE_CASES.keys())
def test_missing_judge_steps_not_verified_compute(judge):
    out = compute_script_verdict(judge)
    assert out["verified"] is False, f"verdict={out['verdict']} steps_state={out['steps_state']}"


@pytest.mark.parametrize("judge", MISSING_JUDGE_CASES.values(), ids=MISSING_JUDGE_CASES.keys())
def test_missing_judge_steps_not_verified_end_to_end(judge):
    out = _assemble(judge)
    assert out["verified"] is False, f"cross_model={out['verdicts']['cross_model']}"


# ---- step verdict parsing ----
def test_step_verdict_case_and_whitespace():
    out = compute_script_verdict({"steps": [{"verdict": " PASS "}, {"verdict": "Pass"}]})
    assert out["verdict"] == "pass" and out["n_steps"] == 2


def test_unknown_step_verdict_becomes_unsure():
    out = compute_script_verdict({"steps": [{"verdict": "pass"}, {"verdict": "maybe"}]})
    assert out["verdict"] == "unsure" and out["verified"] is False


def test_one_fail_among_passes_fails():
    out = compute_script_verdict(
        {"verdict": "pass", "steps": [{"verdict": "pass"}] * 5 + [{"verdict": "fail", "reason": "x"}]}
    )
    assert out["verdict"] == "fail"
    assert any("x" in r for r in out["reasons"])


def test_fail_beats_unsure():
    out = compute_script_verdict({"steps": [{"verdict": "unsure"}, {"verdict": "fail"}]})
    assert out["verdict"] == "fail"


def test_recompute_fail_overrides_all_pass_steps():
    out = compute_script_verdict({"steps": [{"verdict": "pass"}]}, recompute_fail=True)
    assert out["verdict"] == "fail" and out["verified"] is False


def test_model_overall_pass_cannot_rescue_failed_step():
    out = compute_script_verdict(
        {"verdict": "pass", "final_correct": True, "steps": [{"verdict": "fail"}]}
    )
    assert out["verdict"] == "fail"


# ---- lenient JSON extraction on bad model output ----
@pytest.mark.parametrize("text", ["", "   ", "sorry, I cannot help", "<html>502 Bad Gateway</html>"])
def test_extract_json_rejects_garbage(text):
    with pytest.raises(ValueError):
        extract_json_lenient(text)


def test_extract_json_fenced_and_trailing_comma():
    obj = extract_json_lenient('```json\n{"steps": [{"verdict": "pass"},],}\n```')
    assert obj["steps"][0]["verdict"] == "pass"


def test_extract_json_top_level_array_is_not_accepted_as_judge():
    try:
        obj = extract_json_lenient('[{"verdict": "pass"}]')
    except ValueError:
        return
    assert isinstance(obj, dict)


def test_truncated_json_does_not_yield_verified():
    """Model output cut off mid-stream (max_tokens). Repaired JSON must not pass with no steps."""
    try:
        obj = extract_json_lenient('{"verdict": "pass", "final_correct": true, "steps": [{"step": "Ohm", "verd')
    except ValueError:
        return
    assert compute_script_verdict(obj)["verified"] is False


# ---- fabrication must fail (code review round 1, item 3) ----
def test_fabricated_part97_citation_fails():
    """judge says fabrication=True with all steps pass -> must NOT be verified."""
    steps = R2[GOOD_ID]["verdicts"]["judge_steps"]
    out = _assemble({"fabrication": True, "steps": steps})
    assert out["verdicts"]["fabrication"] is True
    assert out["verified"] is False, f"cross_model={out['verdicts']['cross_model']}"
