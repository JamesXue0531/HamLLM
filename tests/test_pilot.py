import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest
from common import load_jsonl, SEEDS_PATH, extract_json_object, redact, is_peak
from datetime import datetime, timezone

def test_seed_count_and_schema():
    seeds = load_jsonl(SEEDS_PATH)
    assert len(seeds) == 200
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))
    cats = {c: 0 for c in ("fcc", "china", "circuit")}
    for s in seeds:
        for k in ("id", "source", "lang", "type", "category", "source_text", "gold_answer"):
            assert k in s and s[k] not in (None, ""), k
        cats[s["category"]] += 1
    assert cats["fcc"] == 70
    assert cats["china"] == 30
    assert cats["circuit"] == 100

def test_extract_json():
    assert extract_json_object('{"a": 1}')["a"] == 1
    assert extract_json_object("```json\n{\"a\": 2}\n```")["a"] == 2
    with pytest.raises(ValueError):
        extract_json_object("no json here")

def test_redact_does_not_echo_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-TESTSECRETVALUE123456")
    s = redact("Authorization: Bearer sk-TESTSECRETVALUE123456 and sk-TESTSECRETVALUE123456")
    assert "TESTSECRET" not in s
    assert "[REDACTED]" in s

def test_missing_key_fails(monkeypatch):
    from common import get_api_key
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        get_api_key()

def test_peak_weekend_is_offpeak():
    # Saturday
    sat = datetime(2026, 11, 21, 7, 0, tzinfo=timezone.utc)
    assert is_peak(sat) is False
    # Friday 19:00 UTC is off-peak
    fri = datetime(2026, 11, 20, 19, 0, tzinfo=timezone.utc)
    assert is_peak(fri) is False
    # Friday 07:00 UTC is peak
    fri_peak = datetime(2026, 11, 20, 7, 0, tzinfo=timezone.utc)
    assert is_peak(fri_peak) is True
