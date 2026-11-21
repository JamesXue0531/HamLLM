"""第 5b 轮通用法规检查 / Round-5b generic regulation checks.

测试工程师第 5 轮探针 + 代码评审第 5 轮必改项 (a)–(d)：限定方向词、否定义务、
被动语态、中文“只能/仅限”、中文谓语跳过状语、金标准自检、短释义覆盖率。
Tester round-5 probe + reviewer round-5 must-fix items: bound direction, negated
obligation, passive voice, Chinese only-words, Chinese predicate after adverbials,
verbatim gold self-check, short faithful paraphrase coverage. All checks go
through score_record with an all-pass judge. Offline only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import regulation_check as rc  # noqa: E402
from common import load_jsonl, official_regulation_text, score_record  # noqa: E402

PASS_JUDGE = {"steps": [{"step": "s", "verdict": "pass"}]}
SEEDS = load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl")
BY_ID = {s["id"]: s for s in SEEDS}


def _seed(text: str) -> dict:
    return {
        "id": "fcc-part97-97.999-test", "type": "regulation", "pool": "part97",
        "source_id": "97.999", "source_text": "§ 97.999 Test.\n" + text,
        "gold_answer": text, "gold_values": {},
    }


def _score(official: str, answer: str) -> dict:
    return score_record(_seed(official), answer, "", "", PASS_JUDGE)


MUST_FAIL = [
    # 限定方向词 / bound direction (probe item 1, review item c)
    ("Each VE must be at least 18 years of age.", "Each VE must be at most 18 years of age."),
    ("Each VE must be at least 18 years of age.", "Each VE must be no more than 18 years of age."),
    ("Each VE must be at least 18 years of age.", "Each VE must be under 18 years of age."),
    ("Transmitter power must not exceed 200 W.", "Transmitter power must be at least 200 W."),
    ("No station may transmit with a power exceeding 1.5 kW.", "No station may transmit with a power below 1.5 kW."),
    ("The licensee must use the minimum power necessary.", "The licensee must use the maximum power necessary."),
    ("考试至少由三名考官主持。", "考试至多由三名考官主持。"),
    ("考试至少由三名考官主持。", "考试由不超过三名考官主持。"),
    ("发射功率不得超过二十五瓦。", "发射功率不得低于二十五瓦。"),
    ("设台人应当年满十八周岁。", "设台人应当未满十八周岁。"),
    ("业余无线电台应当使用最小发射功率。", "业余无线电台应当使用最大发射功率。"),
    # 否定义务 / negated obligation (probe item 2, review item b)
    ("The station identification procedure is not required for transmissions directed only to the model craft.",
     "The station identification procedure is required for transmissions directed only to the model craft."),
    ("The station must notify the FCC.", "The station is not required to notify the FCC."),
    ("The station must notify the FCC.", "The station need not notify the FCC."),
    ("业余无线电台应当使用最小发射功率。", "业余无线电台无须使用最小发射功率。"),
    ("业余无线电台应当使用最小发射功率。", "业余无线电台不需要使用最小发射功率。"),
    ("业余无线电台应当使用最小发射功率。", "业余无线电台无需使用最小发射功率。"),
    ("业余无线电台应当使用最小发射功率。", "业余无线电台不必使用最小发射功率。"),
    # 被动语态 / passive voice (review item a)
    ("The station may transmit on 144-148 MHz.", "The station is prohibited from transmitting on 144-148 MHz."),
    # 中文“只能/仅能” (probe item 3)
    ("业余无线电台不得发送广告。", "业余无线电台只能发送广告。"),
    ("业余无线电台不得发送广告。", "业余无线电台仅能发送广告。"),
    # 中文谓语跳过状语 / Chinese predicate after adverbials (review item d)
    ("设台人应当在十日内报告。", "设台人可以报告。"),
    ("设台人应当在十日内向主管部门报告。", "设台人可以在十日内向主管部门报告。"),
]


@pytest.mark.parametrize("official,answer", MUST_FAIL)
def test_r5b_contradictions_not_verified(official, answer):
    out = _score(official, answer)
    assert out["verified"] is False, (answer, out.get("gold_policy"))
    assert out["verdict"] == "fail"


MUST_PASS = [
    ("Each VE must be at least 18 years of age.", "Each VE must be 18 or older."),
    ("Each VE must be at least 18 years of age.", "Each VE must be eighteen years of age or older."),
    ("Transmitter power must not exceed 200 W.", "Power may not be more than 200 W."),
    ("The station may transmit on 144-148 MHz.", "Stations are permitted to transmit on 144-148 MHz."),
    ("The station must notify the FCC.", "The station is required to notify the FCC."),
    ("设台人应当在十日内报告。", "设台人必须在十日内报告。"),
    ("考试至少由三名考官主持。", "考试至少由3名考官主持。"),
    ("每次发射不得超过10分钟。", "一次发射最多十分钟。"),
]


@pytest.mark.parametrize("official,answer", MUST_PASS)
def test_r5b_equivalent_rewrites_have_no_contradiction(official, answer):
    assert rc.regulation_contradictions(official, answer) == []


def test_prohibition_in_another_clause_does_not_flip_bound():
    """不能发广告 is its own clause; it must not flip 最多 in the next clause."""
    official = "业余无线电台应当使用最小发射功率，不得发送广告，每次发射不得超过10分钟。"
    answer = "业余电台应该用尽量小的功率，不能发广告，一次发射最多十分钟。"
    assert rc.regulation_contradictions(official, answer) == []


@pytest.mark.parametrize("seed", [s for s in SEEDS if s.get("type") == "regulation"], ids=lambda s: s["id"])
def test_gold_scored_against_itself_always_verifies(seed):
    """Invariant (probe item 4): the verbatim gold answer must always pass."""
    out = score_record(seed, seed["gold_answer"], "", "", PASS_JUDGE)
    assert out["verified"] is True, (seed["id"], out.get("gold_policy"))


def test_claimed_table_cell_change_fails():
    seed = BY_ID["fcc-part97-97.301-a-b"]
    gold = seed["gold_answer"]
    line = "10 m | 28.000-29.700 | 28.000-29.700 | 28.000-29.700 | —"
    assert line in gold
    mutated = gold.replace(line, "10 m | 28.000-29.700 | 28.000-29.000 | 28.000-29.700 | —")
    assert rc.check_allocations(official_regulation_text(seed), mutated)
    out = score_record(seed, mutated, "", "", PASS_JUDGE)
    assert out["verified"] is False


def test_short_faithful_paraphrase_uses_focused_coverage():
    seed = BY_ID["fcc-part97-97.509-a-h"]
    ans = ("Exams are given by a team of at least three accredited VEs, "
           "each at least 18 years old, at a VEC-coordinated session.")
    out = score_record(seed, ans, "", "", PASS_JUDGE)
    assert out["verified"] is True


def test_unfaithful_summary_keeps_whole_section_coverage():
    """An answer mostly made of words not in the official text gets no focused coverage."""
    official = official_regulation_text(BY_ID["fcc-part97-97.509-a-h"])
    vague = ("Generally speaking, hobbyists should consult their local club, read widely, "
             "practice often and study diligently before sitting any exam with three VEs.")
    assert rc.claim_precision(official, vague) < rc.CLAIM_PRECISION_THRESHOLD
    assert rc._focused_coverage(official, vague) == 0.0


def test_global_coverage_threshold_unchanged():
    assert rc.KEY_FACT_COVERAGE_THRESHOLD == 0.45


def test_english_list_commas_keep_prohibition_scope():
    """'No station may transmit on 5332, 5348 ... 5405 MHz with power exceeding 100 W' allows <= 100 W."""
    official = ("No station may transmit on 5332, 5348, 5358.5, 5373 and 5405 kHz "
                "in the 60 m band with a radiated power exceeding 100 W ERP.")
    assert rc.regulation_contradictions(official, "Stations on 5332-5405 kHz are limited to 100 W ERP.") == []
    assert rc.regulation_contradictions(official, "Stations on 5332-5405 kHz must use at least 100 W ERP.")


def test_reason_clause_quantifier_is_not_an_only_claim():
    official = "A station transmitting an SS emission may not use a transmitter output exceeding 10 W PEP."
    answer = ("The limit is 10 W PEP. No square roots or voltage calculations are required "
              "because all limits are stated directly in power units.")
    assert rc.regulation_contradictions(official, answer) == []
