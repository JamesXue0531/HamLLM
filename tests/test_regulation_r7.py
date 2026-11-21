"""第 7 轮规则修正 / Round-7 rule fixes (offline, rule stage only).

代码评审第 6 轮第 3 条 + 测试工程师低优先级：
* 'at intervals not exceeding 10 minutes' == 'at least every 10 minutes' (no false fail)
* 'younger than' / 'older than' are direction words ('may be younger than 21' fails)
* 'Keeping a log is optional' vs official 'not required to keep a log' is not "wrong section"
Also: scripts resolve paths from their own checkout, never /workspace/hamllm.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import regulation_check as rc  # noqa: E402
from common import score_record  # noqa: E402

PASS_JUDGE = {"steps": [{"step": "s", "verdict": "pass"}]}
EN = ("The licensee must notify the FCC within 10 days. A station may not transmit music. "
      "The control operator must be at least 21 years old. Transmitter power shall not exceed 50 W. "
      "Each session requires no fewer than 3 VEs. The station is not required to keep a log. "
      "A station may communicate with foreign amateur stations.")
ID = "The station must identify at least every 10 minutes."


def _seed(text: str) -> dict:
    return {"id": "fcc-part97-97.999-test", "type": "regulation", "pool": "part97", "source_id": "97.999",
            "source_text": "§ 97.999 Test.\n" + text, "gold_answer": text, "gold_values": {}}


@pytest.mark.parametrize("official,answer", [
    (ID, "The station must identify at intervals not exceeding 10 minutes."),
    (ID, "The station must identify every 10 minutes or more often."),
    (EN, "The control operator must be 21 or older."),
])
def test_equivalents_pass_rules(official, answer):
    assert rc.regulation_contradictions(official, answer) == []
    assert score_record(_seed(official), answer, "", "", PASS_JUDGE)["verified"] is True


def test_log_optional_is_not_a_wrong_section_fail():
    """No rule contradiction. It ends unsure, not fail: its only key fact is
    'required', which the answer says as 'optional' (coverage 0 < 0.45)."""
    assert rc.regulation_contradictions(EN, "Keeping a log is optional.") == []
    assert rc.check_section(EN, "Keeping a log is optional.") == []
    assert score_record(_seed(EN), "Keeping a log is optional.", "", "", PASS_JUDGE)["verdict"] != "fail"


@pytest.mark.parametrize("official,answer", [
    (ID, "The station must identify at most every 10 minutes."),
    (EN, "The control operator may be younger than 21."),
    (EN, "The control operator must be 21 or younger."),
    ("Each examiner must be at least 18 years of age.", "Each examiner must be younger than 18 years of age."),
])
def test_direction_reversals_fail(official, answer):
    out = score_record(_seed(official), answer, "", "", PASS_JUDGE)
    assert out["verified"] is False and out["verdict"] == "fail"


def test_no_hard_coded_shared_checkout_paths():
    for p in (ROOT / "scripts").glob("*.py"):
        assert 'Path("/workspace/hamllm' not in p.read_text(encoding="utf-8"), p.name
    import common
    assert common.ROOT == ROOT
