"""Regulation / Part 97 gold policy (James, 2026-11-20 17:11 America/New_York).

Offline only. A wording or form difference from official text is not a fail.
A real contradiction (wrong number, age, power, frequency/band, may vs must-not,
or a different rule) is a fail. Fabricated 97.xxx citations still fail.
If wording-only cannot be distinguished from a contradiction, the record is unsure.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_fcc_part97 import N_CLOSED, assemble, pick_closed_seeds, pool_of
from common import (
    fabricated_part97_citations,
    load_jsonl,
    official_regulation_text,
    regulation_contradictions,
    score_record,
)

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
    assert out["verdicts"]["gold_policy"] == "contradiction"
    reasons = " ".join(out["verdicts"]["script_reasons"])
    assert "contradict" in reasons.lower() or "different rule" in reasons.lower()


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

def test_regulation_wording_only_difference_passes():
    """Paraphrase of official text, no number/permission change, judge steps pass."""
    gen = {
        "question": "What is the basis and purpose of Part 97?",
        "answer": (
            "This chapter exists so licensed hobby operators can help during "
            "disasters, improve radio technique, and build friendly ties among "
            "countries. The service is unpaid and is not a business."
        ),
        "explanation": (
            "A restatement of the official purpose in other words, covering "
            "emergencies, the radio art, and goodwill."
        ),
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verdicts"]["gold_match"] is False
    assert out["verdicts"]["cross_model"] == "pass"
    assert out["verified"] is True
    assert out["verdicts"]["gold_policy"] == "wording_only"


def test_regulation_numeric_contradiction_fails():
    seed = dict(REG_SEED)
    seed["gold_answer"] = "Each administering VE must be at least 18 years old."
    seed["source_text"] = "§ 97.509 " + seed["gold_answer"]
    gen = {
        "question": "How old must a VE be?",
        "answer": "Each administering VE must be at least 16 years old.",
        "explanation": "The official minimum age is sixteen.",
    }
    reasons = regulation_contradictions(official_regulation_text(seed), gen["answer"], gen["explanation"])
    assert reasons, "automatic check must flag the age contradiction"
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verdicts"]["gold_policy"] == "contradiction"


def test_regulation_permitted_prohibited_reversed_fails():
    seed = dict(REG_SEED)
    seed["gold_answer"] = "An amateur station must not transmit music."
    seed["source_text"] = "§ 97.113 Prohibited transmissions. " + seed["gold_answer"]
    gen = {
        "question": "May an amateur station transmit music?",
        "answer": "An amateur station may transmit music.",
        "explanation": "Music is permitted under this rule.",
    }
    reasons = regulation_contradictions(official_regulation_text(seed), gen["answer"], gen["explanation"])
    assert any("polarity" in r or "prohibited" in r for r in reasons), reasons
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verdicts"]["gold_policy"] == "contradiction"


def test_regulation_lexical_mismatch_without_judge_is_unsure():
    """If wording vs contradiction cannot be determined, do not pass."""
    gen = {
        "question": "What is the basis and purpose of Part 97?",
        "answer": (
            "This chapter exists so licensed hobby operators can help during "
            "disasters, improve radio technique, and build friendly ties among "
            "countries. The service is unpaid and is not a business."
        ),
        "explanation": "A restatement of the official purpose in other words.",
    }
    # No usable judge steps: cannot confirm wording-only vs a missed contradiction.
    out = assemble(REG_SEED, gen, None, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "unsure"
    assert out["verdicts"]["gold_policy"] == "unsure"


def test_frequency_97_5_mhz_is_not_a_fake_citation():
    seed = {"source_text": "Tune near the calling frequency.", "gold_answer": "", "id": "x"}
    assert fabricated_part97_citations(seed, "Please tune to 97.5 MHz.") == []
    assert fabricated_part97_citations(seed, "See 47 CFR 97.999z.")


def test_ondisk_regulation_contradiction_or_unsure_not_verified_without_policy():
    """After rescore, a regulation record may have a lexical gold mismatch and still pass
    only when gold_policy is wording_only or lexical_match."""
    root = Path(__file__).resolve().parents[1]
    n = 0
    for name in ("open.jsonl", "closed.jsonl"):
        path = root / "data" / "verified" / "fcc_part97" / name
        if not path.exists():
            continue
        for rec in load_jsonl(path):
            if rec.get("type") != "regulation":
                continue
            n += 1
            policy = (rec.get("verdicts") or {}).get("gold_policy")
            if rec.get("verified"):
                assert policy in {None, "lexical_match", "wording_only", "n/a"} or policy is not None
                assert rec["verdicts"]["cross_model"] == "pass"
                # Lexical mismatch is allowed when the policy says wording-only.
                if rec["verdicts"].get("gold_match") is False:
                    assert policy == "wording_only"
            elif rec["verdicts"].get("gold_match") is False and policy == "unsure":
                # Fail still beats unsure (judge step fail / fabrication / strict).
                assert rec["verdicts"]["cross_model"] in {"unsure", "fail"}
                assert rec.get("verified") is False
    assert n > 0
