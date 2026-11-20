"""Official gold / official Part 97 text mismatch must fail the record.

Offline only. James did not approve skipping gold_match for regulation items.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_fcc_part97 import N_CLOSED, assemble, pick_closed_seeds, pool_of
from common import fabricated_part97_citations, load_jsonl

PASS_STEPS = [
    {"step": "covers the rule", "verdict": "pass", "reason": "ok"},
    {"step": "no invented section", "verdict": "pass", "reason": "ok"},
]

REG_SEED = {
    "id": "fcc-part97-97.1-test",
    "source": "47 CFR Part 97, eCFR Title 47 (test fixture)",
    "lang": "en",
    "type": "regulation",
    "category": "fcc",
    "pool": "part97",
    "source_id": "97.1",
    "source_text": (
        "§ 97.1 Basis and purpose.\n"
        "The rules and regulations in this part are designed to provide an amateur "
        "radio service having a fundamental purpose as expressed in emergency "
        "communications, advancing the radio art, and international goodwill."
    ),
    "gold_answer": (
        "The rules and regulations in this part are designed to provide an amateur "
        "radio service having a fundamental purpose as expressed in emergency "
        "communications, advancing the radio art, and international goodwill."
    ),
    "gold_values": {},
    "netlist": None,
    "circuit_kind": None,
    "notes": "pool=part97",
}


def test_regulation_official_text_mismatch_is_fail_not_verified():
    gen = {
        "question": "What does 47 CFR 97.1 do?",
        "answer": "It sets advertising rates for commercial broadcast stations.",
        "explanation": "Part 97 is a commercial broadcasting tariff schedule.",
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verdicts"]["gold_match"] is False
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
    assert any("gold_match failed" in r for r in out["verdicts"]["script_reasons"])


def test_regulation_official_text_match_can_still_verify():
    gold = REG_SEED["gold_answer"]
    gen = {
        "question": "What is the basis and purpose of Part 97?",
        "answer": gold,
        "explanation": "As the official text states: " + gold,
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verdicts"]["gold_match"] is True
    assert out["verified"] is True
    assert out["verdicts"]["cross_model"] == "pass"


def test_saved_regulation_mismatches_fail_when_reassembled():
    """Records that slipped through as verified under the relaxed rule must fail now."""
    root = Path(__file__).resolve().parents[1]
    seeds = {s["id"]: s for s in load_jsonl(root / "data" / "seeds" / "fcc_part97.jsonl")}
    slipped = [
        "fcc-part97-97.301-c-d-flash-open",
        "fcc-part97-97.21-i-c-flash-closed",
    ]
    found = 0
    for name in ("open.jsonl", "closed.jsonl"):
        for rec in load_jsonl(root / "data" / "verified" / "fcc_part97" / name):
            if rec["id"] not in slipped:
                continue
            found += 1
            seed = seeds[rec["seed_id"]]
            gen = {k: rec.get(k) for k in ("question", "answer", "explanation", "netlist")}
            v = rec.get("verdicts") or {}
            judge = {
                "fabrication": v.get("fabrication", False),
                "steps": v.get("judge_steps") or [],
            }
            out = assemble(seed, gen, judge, rec.get("mode") or "open", 0, 0)
            assert out["verdicts"]["gold_match"] is False
            assert out["verified"] is False
            assert out["verdicts"]["cross_model"] == "fail"
    assert found == len(slipped)


def test_ondisk_regulation_mismatch_is_not_verified():
    """After rescore, no regulation record with gold_match=False may stay verified."""
    root = Path(__file__).resolve().parents[1]
    n = 0
    for name in ("open.jsonl", "closed.jsonl"):
        for rec in load_jsonl(root / "data" / "verified" / "fcc_part97" / name):
            if rec.get("type") != "regulation":
                continue
            if rec.get("verdicts", {}).get("gold_match") is False:
                n += 1
                assert rec.get("verified") is False
                assert rec["verdicts"]["cross_model"] == "fail"
    assert n >= 13


def test_fake_citation_97_999z_fails():
    gen = {
        "question": "What does 47 CFR 97.1 require?",
        "answer": REG_SEED["gold_answer"],
        "explanation": "This follows 47 CFR 97.999z, which is not in the official text.",
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert "97.999z" in " ".join(fabricated_part97_citations(REG_SEED, gen["explanation"])) or any(
        "97.999" in c for c in (out["verdicts"].get("fabricated_citations") or [])
    )
    assert out["verdicts"]["fabrication"] is True
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"


def test_real_citation_in_official_text_is_not_fabrication():
    gen = {
        "question": "What does 47 CFR 97.1 require?",
        "answer": REG_SEED["gold_answer"],
        "explanation": "As 47 CFR 97.1 states: " + REG_SEED["gold_answer"],
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verdicts"].get("fabricated_citations") == []
    assert out["verdicts"]["fabrication"] is False
    assert out["verified"] is True


def test_judge_error_makes_otherwise_passing_record_unsure():
    gen = {
        "question": "What is the basis and purpose of Part 97?",
        "answer": REG_SEED["gold_answer"],
        "explanation": "As the official text states: " + REG_SEED["gold_answer"],
    }
    out = assemble(
        REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0,
        judge_error="json: truncated",
    )
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "unsure"
    assert any("judge_error" in r for r in out["verdicts"]["audit_reasons"])


def test_judge_error_does_not_override_a_hard_fail():
    gen = {
        "question": "What does 47 CFR 97.1 do?",
        "answer": "It sets advertising rates for commercial broadcast stations.",
        "explanation": "Part 97 is a commercial broadcasting tariff schedule.",
    }
    out = assemble(
        REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0,
        judge_error="json: truncated",
    )
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"


def test_passing_record_stores_audit_reasons():
    gold = REG_SEED["gold_answer"]
    gen = {
        "question": "What is the basis and purpose of Part 97?",
        "answer": gold,
        "explanation": "As the official text states: " + gold,
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is True
    audit = out["verdicts"].get("audit_reasons") or []
    assert audit, "passing records must still store audit reasons"
    assert any("gold_match ok" in r for r in audit)
    assert any("no fabricated" in r for r in audit)
    assert any("strict_check ok" in r for r in audit)


def test_pick_closed_seeds_mix_is_deterministic():
    root = Path(__file__).resolve().parents[1]
    seeds = load_jsonl(root / "data" / "seeds" / "fcc_part97.jsonl")
    a = pick_closed_seeds(seeds, N_CLOSED)
    b = pick_closed_seeds(seeds, N_CLOSED)
    assert [s["id"] for s in a] == [s["id"] for s in b]
    assert len(a) == N_CLOSED
    assert len({s["id"] for s in a}) == N_CLOSED
    counts = {}
    for s in a:
        counts[pool_of(s)] = counts.get(pool_of(s), 0) + 1
    assert counts.get("extra") == 30
    assert counts.get("part97") == 20
    assert counts.get("general") == 15
    assert counts.get("technician") == 15
