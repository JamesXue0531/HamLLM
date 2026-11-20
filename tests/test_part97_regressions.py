"""Part 97 法规判定回归测试 / Part 97 regulation-verdict regression tests (round 4).

James 2026-11-20 规则：只差措辞可以过；数字、频段、等级、区域、可以/必须 与官方原文矛盾必须判错。
Rule: wording-only differences may pass; any contradiction of the official text
(numbers, bands, license class, ITU region, may/must) must not verify.
Offline only. Uses common.score_record with an all-pass judge so only the script checks decide.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import load_jsonl, score_record  # noqa: E402

SEEDS = {s["id"]: s for s in load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl")}
RECS = {}
for m in ("closed", "open"):
    for r in load_jsonl(ROOT / f"data/verified/fcc_part97/{m}.jsonl"):
        RECS[r["id"]] = r
PASS_JUDGE = {"steps": [{"step": "s", "verdict": "pass"}]}


def score(seed_id, answer):
    return score_record(SEEDS[seed_id], answer, "", "", PASS_JUDGE)


# 6 条人工确认的真矛盾 / six records manually confirmed as real contradictions
BAD_RECORDS = [
    "fcc-part97-97.401-flash-closed", "fcc-part97-97.513-flash-closed",
    "fcc-part97-97.303-a-e-flash-closed", "fcc-part97-97.311-flash-closed",
    "fcc-part97-97.407-d-flash-closed", "fcc-part97-97.301-c-d-flash-open",
]


@pytest.mark.parametrize("rec_id", BAD_RECORDS)
def test_confirmed_contradictions_do_not_verify(rec_id):
    r = RECS[rec_id]
    out = score_record(SEEDS[r["seed_id"]], r["answer"], r.get("explanation") or "",
                       r["question"], PASS_JUDGE)
    assert out["verified"] is False


# 近乎照抄原文、只改一个数字，必须判错 / near-verbatim gold with one number changed must not verify
NUMBER_SWAPS = [
    ("fcc-part97-97.407-d", "1 hour", "2 hours"),
    ("fcc-part97-97.407-d", "72 hours", "720 hours"),
    ("fcc-part97-97.407-d", "twice", "three times"),
    ("fcc-part97-97.119-a-e", "10 minutes", "30 minutes"),
    ("fcc-part97-97.313-a-i", "200 W", "2000 W"),
    ("fcc-part97-97.213", "3 minutes", "30 minutes"),
]


@pytest.mark.parametrize("sid,a,b", NUMBER_SWAPS, ids=[f"{s}:{a}->{b}" for s, a, b in NUMBER_SWAPS])
def test_number_changed_in_gold_does_not_verify(sid, a, b):
    gold = SEEDS[sid]["gold_answer"]
    assert a in gold
    assert score(sid, gold.replace(a, b))["verified"] is False


def test_verbatim_gold_verifies():
    for sid in ("fcc-part97-97.311", "fcc-part97-97.407-d"):
        assert score(sid, SEEDS[sid]["gold_answer"])["verified"] is True


def test_general_75m_region2_wrong_fails():
    ans = ("A General Class operator has no 75 m segment in Region 1, 3.850–4.000 MHz in "
           "Region 2 and 3.800–3.900 MHz in Region 3.")
    assert score("fcc-part97-97.301-c-d", ans)["verdict"] == "fail"


def test_general_40m_correct_not_failed():
    """正确答案不能被误判成 fail（"Do" 续行的频段）/ a correct answer must not be failed ("Do" continuation rows)."""
    ans = ("For a General Class control operator in ITU Region 2, the 40 m privileges are "
           "7.025–7.125 MHz and 7.175–7.300 MHz; in Regions 1 and 3 the upper segment is "
           "7.175–7.200 MHz. An Advanced Class operator has 7.025–7.300 MHz in Region 2 and "
           "7.025–7.200 MHz in Regions 1 and 3.")
    assert score("fcc-part97-97.301-c-d", ans)["verdict"] != "fail"
