"""通用法规检查（第 5 轮）/ Generic regulation checks (round 5).

代码评审第 4 轮：may→must 最简单的改写不能再判通过；矛盾检查不能靠从具体题目里摘的关键词。
Review round 4: a plain may→must swap must fail, and contradiction checks must be
generic (sentence alignment + modal / quantifier / number structure), with a
small Chinese lexicon so Chinese regulations plug in. Offline only.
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
SEEDS = {s["id"]: s for s in load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl")}


def _seed(text: str) -> dict:
    return {
        "id": "fcc-part97-97.999-test", "type": "regulation", "pool": "part97",
        "source_id": "97.999", "source_text": "§ 97.999 Test.\n" + text,
        "gold_answer": text, "gold_values": {},
    }


# --- 情态 / modal polarity -------------------------------------------------

EN_OFFICIAL = "§ 97.999 Test. The station may transmit on 144-148 MHz."


@pytest.mark.parametrize("answer", [
    "The station must transmit on 144-148 MHz.",       # may -> must (review r4 item 1)
    "The station shall transmit on 144-148 MHz.",      # may -> shall
    "The station may not transmit on 144-148 MHz.",    # may -> may not
])
def test_modal_swap_fails(answer):
    assert rc.regulation_contradictions(EN_OFFICIAL, answer)
    out = score_record(_seed("The station may transmit on 144-148 MHz."), answer, "", "", PASS_JUDGE)
    assert out["verdict"] == "fail" and out["verified"] is False


def test_review_r4_may_to_must_with_lexical_match_fails():
    """The exact review repro: lexical match on, judge all pass, still fail."""
    seed = _seed("The station may transmit on 144-148 MHz.")
    out = score_record(seed, "The station must transmit on 144-148 MHz.", "", "", PASS_JUDGE)
    assert out["agrees"] is True
    assert out["gold_policy"] == "contradiction"


@pytest.mark.parametrize("answer", [
    "The station may transmit on 144-148 MHz.",
    "A station is permitted to send on 144 to 148 MHz.",
    "Stations are allowed to transmit on 144000-148000 kHz.",   # kHz = MHz (review r4 non-blocking)
])
def test_same_meaning_passes(answer):
    assert rc.regulation_contradictions(EN_OFFICIAL, answer) == []


def test_prohibited_vs_permitted_short_sentence():
    off = "An amateur station must not transmit music."
    assert rc.regulation_contradictions(off, "Music is permitted.")
    assert rc.regulation_contradictions(off, "Music transmissions are not permitted.") == []


def test_no_subject_may_is_prohibition():
    off = "No amplifier capable of operation below 144 MHz may be constructed by a non-amateur licensee."
    ans = "A non-amateur licensee may not construct an amplifier capable of operation below 144 MHz."
    assert rc.regulation_contradictions(off, ans) == []


# --- 数字 / numbers bound to the same sentence -----------------------------

def test_number_unit_changes_fail_but_conversions_pass():
    off = "Such drills and tests may not exceed a total time of 1 hour per week."
    assert rc.regulation_contradictions(off, "Such drills and tests may not exceed a total time of 2 hours per week.")
    assert rc.regulation_contradictions(off, "Drills and tests may not exceed a total of 60 minutes per week.") == []


def test_wrong_value_in_another_unit_fails():
    off = "Such drills and tests may not exceed a total time of 1 hour per week."
    assert rc.regulation_contradictions(off, "Such drills and tests may not exceed a total time of 90 minutes per week.")


def test_thousands_separator_in_arithmetic_is_not_split():
    off = "The CSCE must show examinations completed within the previous 365 days."
    ans = "The CSCE must show examinations completed within the previous 365 days (365 × 24 = 8,760 hours)."
    assert rc.regulation_contradictions(off, ans) == []


def test_worked_arithmetic_is_not_a_claim():
    off = "Each station must identify at least every 10 minutes during a communication."
    ans = "Each station must identify at least every 10 minutes during a communication, i.e. 10 × 60 = 600 seconds."
    assert rc.regulation_contradictions(off, ans) == []


@pytest.mark.parametrize("text,kind,value", [
    ("twice in any calendar year", "times", 2.0),
    ("for 72 hours", "time", 72 * 3600.0),
    ("200 W PEP", "P", 200.0),
    ("at least 18 years old", "age", 18.0),
    ("20 words per minute", "wpm", 20.0),
    ("不超过十分钟", "time", 600.0),
    ("每年两次", "times", 2.0),
])
def test_extract_quantities(text, kind, value):
    qs = rc.extract_quantities(text)
    assert any(q.kind == kind and abs(q.value - value) < 1e-6 for q in qs), qs


def test_citations_and_ranges_are_not_quantities():
    assert rc.extract_quantities("See § 97.119(a) and 144-148 MHz, paragraph (4).") == []


# --- 中文法规 / Chinese regulations -----------------------------------------

ZH_OFFICIAL = (
    "业余无线电台可以使用144-148MHz频段。业余无线电台不得发送音乐。"
    "每次发射时间不得超过10分钟。演练每年不超过两次。"
)


@pytest.mark.parametrize("answer", [
    "业余无线电台必须使用144-148MHz频段。",   # 可以 -> 必须
    "业余无线电台可以发送音乐。",             # 不得 -> 可以
    "每次发射时间不得超过30分钟。",           # 10 -> 30 分钟
    "演练每年不超过三次。",                   # 两次 -> 三次
])
def test_chinese_contradictions_fail(answer):
    assert rc.regulation_contradictions(ZH_OFFICIAL, answer)


def test_chinese_paraphrase_passes():
    ans = "业余电台可以在144-148MHz频段工作，不得发送音乐，每次发射不超过十分钟。"
    assert rc.regulation_contradictions(ZH_OFFICIAL, ans) == []


@pytest.mark.parametrize("s,v", [("十", 10), ("十五", 15), ("二十", 20), ("一百二十", 120), ("两千", 2000)])
def test_zh_number(s, v):
    assert rc.zh_number(s) == v


def test_chinese_lexicon_does_not_read_xuke_as_may():
    assert rc.modal_clauses("业余无线电台执照许可证由主管部门颁发。") == []


# --- 量词 / quantifier insertion --------------------------------------------

def test_descriptive_only_is_not_an_only_claim():
    off = "The club station call sign administrator must retain the collected information for at least 15 months."
    ans = ("The only numeric value in the provision is the retention period: the administrator "
           "must retain the collected information for at least 15 months.")
    assert rc.regulation_contradictions(off, ans) == []


def test_every_matches_official_each():
    off = "Each examinee must comply with the instructions given by the administering VEs."
    ans = "Every examinee must follow the instructions provided by the volunteer examiners who administer the examination."
    assert not any("only-claim" in r for r in rc.regulation_contradictions(off, ans))


# --- 频段表 / band tables: ditto rows, regions, relevant-row coverage ---------

def test_ditto_rows_inherit_band_and_regions_list():
    official = rc._normalize_words(rc._official_body(official_regulation_text(SEEDS["fcc-part97-97.301-c-d"])))
    rows = rc._extract_table_allocations(official)
    assert any(r["license_class"] == "general" and r["band"] == "40 m" and r["region"] == "2"
               and abs(r["raw_lo"] - 7.175) < 1e-9 and abs(r["raw_hi"] - 7.3) < 1e-9 for r in rows)
    allocs = rc._extract_prose_allocations("General Class: 40 m is 7.175-7.200 MHz in Regions 1 and 3.")
    assert allocs[0]["regions"] == ["1", "3"]


def test_region_named_earlier_in_clause_applies_to_each_range():
    allocs = rc._extract_prose_allocations(
        "For General Class in ITU Region 2, the 40 m privileges are 7.025-7.125 MHz and 7.175-7.300 MHz; "
        "in Regions 1 and 3 the upper segment is 7.175-7.200 MHz."
    )
    assert [a["regions"] for a in allocs] == [["2"], ["2"], ["1", "3"]]


def test_75m_paraphrase_coverage_uses_relevant_rows():
    """测试工程师 r4 低优先级：75 m 意译覆盖率按整张表算只有 0.22 / coverage was 0.22 against the whole table."""
    seed = SEEDS["fcc-part97-97.301-c-d"]
    ans = ("General Class operators have no 75 m phone privileges in ITU Region 1; in Region 2 they "
           "may use 3.800–4.000 MHz, and in Region 3 3.800–3.900 MHz.")
    cov = rc.official_key_fact_coverage(official_regulation_text(seed), ans)
    assert cov >= rc.KEY_FACT_COVERAGE_THRESHOLD
    out = score_record(seed, ans, "", "", PASS_JUDGE)
    assert out["verdict"] == "pass", out["script_reasons"]


# --- 结构 / no per-item keyword lists ----------------------------------------

def test_checker_has_no_item_specific_keyword_lists():
    src = (ROOT / "scripts/regulation_check.py").read_text(encoding="utf-8").lower()
    for word in ("music", "manager", "session", "payment", "pecuniary", "hopping", "drill", "advertising"):
        assert f'"{word}' not in src, word
