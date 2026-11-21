"""第二阶段模型矛盾检查（默认关闭，模拟客户端）/ Model second stage, mocked client only.

No network: every client here is a fake object. The real OpenAICompatibleClient
is only constructed to check it refuses when disabled / unkeyed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import model_contradiction as mc  # noqa: E402
from common import score_record  # noqa: E402

PASS_JUDGE = {"steps": [{"step": "s", "verdict": "pass"}]}
OFFICIAL = "The station may transmit on 144-148 MHz."
SEED = {
    "id": "fcc-part97-97.999-test", "type": "regulation", "pool": "part97",
    "source_id": "97.999", "source_text": "§ 97.999 Test.\n" + OFFICIAL,
    "gold_answer": OFFICIAL, "gold_values": {},
}
ANSWER = "Stations are permitted to transmit on 144-148 MHz."


class FakeClient:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.reply, {"prompt_tokens": 100, "completion_tokens": 10}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(mc.ENV_FLAG, "1")


def test_baseline_passes_without_client():
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE)
    assert out["verdict"] == "pass" and "model_contradiction" not in out


def test_disabled_by_default_even_with_client(monkeypatch):
    monkeypatch.delenv(mc.ENV_FLAG, raising=False)
    fake = FakeClient('{"contradicts": "yes", "span": "permitted"}')
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE, contradiction_client=fake)
    assert out["verdict"] == "pass" and fake.calls == []


def test_yes_with_real_span_fails(on):
    fake = FakeClient('{"contradicts": "yes", "span": "144-148 MHz"}')
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE, contradiction_client=fake)
    assert out["verdict"] == "fail" and out["verified"] is False
    assert out["model_contradiction"]["span"] == "144-148 MHz"
    assert "OFFICIAL TEXT" in fake.calls[0][1] and ANSWER in fake.calls[0][1]


def test_no_keeps_pass(on):
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE,
                       contradiction_client=FakeClient('```json\n{"contradicts": "no", "span": ""}\n```'))
    assert out["verdict"] == "pass" and out["verified"] is True


@pytest.mark.parametrize("reply", ["maybe?", "", '{"contradicts": "perhaps"}', "[1,2]",
                                   '{"contradicts": "yes", "span": "text not in the answer"}'])
def test_unparseable_or_unquoted_is_unsure(on, reply):
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE, contradiction_client=FakeClient(reply))
    assert out["verdict"] == "unsure" and out["verified"] is False


def test_client_error_is_unsure(on):
    out = score_record(SEED, ANSWER, "", "", PASS_JUDGE,
                       contradiction_client=FakeClient(exc=TimeoutError()))
    assert out["verdict"] == "unsure"


def test_only_runs_on_script_passes(on):
    fake = FakeClient('{"contradicts": "no", "span": ""}')
    out = score_record(SEED, "The station must transmit on 144-148 MHz.", "", "", PASS_JUDGE,
                       contradiction_client=fake)
    assert out["verdict"] == "fail" and fake.calls == []


def test_non_regulation_seed_untouched(on):
    seed = {"id": "x", "type": "exam", "pool": "technician", "gold_answer": "B", "gold_values": {}}
    fake = FakeClient('{"contradicts": "yes", "span": "B"}')
    score_record(seed, "B", "", "", PASS_JUDGE, contradiction_client=fake)
    assert fake.calls == []


def test_real_client_refuses_when_disabled_or_unkeyed(monkeypatch):
    monkeypatch.delenv(mc.ENV_FLAG, raising=False)
    with pytest.raises(RuntimeError):
        mc.OpenAICompatibleClient()
    monkeypatch.setenv(mc.ENV_FLAG, "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        mc.OpenAICompatibleClient("gemini")


def test_repr_hides_key(monkeypatch):
    monkeypatch.setenv(mc.ENV_FLAG, "1")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-value-not-a-key")
    c = mc.OpenAICompatibleClient("gemini")
    assert "dummy-test-value" not in repr(c)
