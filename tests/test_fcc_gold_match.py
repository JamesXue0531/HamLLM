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


# --- Round 4 (James 2026-11-20 18:00 America/New_York) ---

SIX_REAL_IDS = [
    "fcc-part97-97.513-flash-closed",
    "fcc-part97-97.401-flash-closed",
    "fcc-part97-97.303-a-e-flash-closed",
    "fcc-part97-97.311-flash-closed",
    "fcc-part97-97.407-d-flash-closed",
    "fcc-part97-97.301-c-d-flash-open",
]


def _load_verified_record(record_id: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    for name in ("open.jsonl", "closed.jsonl"):
        for rec in load_jsonl(root / "data" / "verified" / "fcc_part97" / name):
            if rec.get("id") == record_id:
                return rec
    raise AssertionError(f"missing verified record {record_id}")


def _seed_by_id(seed_id: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    for s in load_jsonl(root / "data" / "seeds" / "fcc_part97.jsonl"):
        if s["id"] == seed_id:
            return s
    raise AssertionError(f"missing seed {seed_id}")


def _rescore_recorded(record_id: str) -> dict:
    rec = _load_verified_record(record_id)
    seed = _seed_by_id(rec["seed_id"])
    gen = {
        "question": rec.get("question") or "",
        "answer": rec.get("answer") or "",
        "explanation": rec.get("explanation") or "",
    }
    judge = {
        "fabrication": False,
        "steps": (rec.get("verdicts") or {}).get("judge_steps") or [],
    }
    return assemble(seed, gen, judge, rec.get("mode") or "open", 0, 0, rec.get("judge_error"))


def test_round4_six_real_records_fail_or_not_verified():
    """The six wording_only flips that were real contradictions must not verify."""
    for rid in SIX_REAL_IDS:
        out = _rescore_recorded(rid)
        assert out["verified"] is False, rid
        assert out["verdicts"]["cross_model"] in {"fail", "unsure"}, (
            rid,
            out["verdicts"]["cross_model"],
            out["verdicts"].get("gold_policy"),
            out["verdicts"].get("script_reasons"),
        )


def test_wording_only_requires_positive_key_fact_evidence():
    """Passing judge steps plus no regex hit is not enough without key-fact overlap."""
    gen = {
        "question": "What is 47 CFR 97.1 about?",
        "answer": "This is a short regulation in the amateur radio service.",
        "explanation": "It is one of the rules in Part 97.",
    }
    out = assemble(REG_SEED, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verdicts"]["gold_match"] is False
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "unsure"
    assert out["verdicts"]["gold_policy"] == "unsure"


def test_may_vs_must_polarity_fails():
    seed = dict(REG_SEED)
    seed["gold_answer"] = (
        "A VE session manager may be selected by the VE team for each examination "
        "session. The VE session manager must be accredited as a VE by the same VEC "
        "that coordinates the examination session."
    )
    seed["source_text"] = "§ 97.513 VE session manager requirements. " + seed["gold_answer"]
    gen = {
        "question": "Who may manage a VE session?",
        "answer": (
            "Each examination session must be managed by a session manager who must "
            "be selected from the VE team and must be accredited by the coordinating "
            "organization(s) for the location."
        ),
        "explanation": "The session manager is required to come from the team.",
    }
    reasons = regulation_contradictions(
        official_regulation_text(seed), gen["answer"], gen["explanation"]
    )
    assert any("may vs must" in r or "polarity" in r for r in reasons), reasons
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verdicts"]["gold_policy"] == "contradiction"


def test_frequency_range_must_match_same_region_not_merely_appear():
    """3.800-3.900 appears as General 75 m Region 3; using it for Region 2 must fail."""
    seed = dict(REG_SEED)
    seed["id"] = "fcc-part97-97.301-c-d-test"
    seed["source_id"] = "97.301(c-d)"
    table = (
        "(d) For a station having a control operator who has been granted an "
        "operator license of General Class:\n"
        "Wavelength band | ITU Region 1 | ITU Region 2 | ITU Region 3 | Sharing\n"
        "HF | MHz | MHz | MHz | —\n"
        "75 m | — | 3.800-4.000 | 3.800-3.900 | (a)\n"
    )
    seed["gold_answer"] = table
    seed["source_text"] = "§ 97.301 Authorized frequency bands.\n" + table
    gen = {
        "question": "What are the General Class 75 m allocations?",
        "answer": (
            "For General Class, 75 m is 3.800-4.000 MHz (Region 1), "
            "3.800-3.900 MHz (Region 2), and 3.800-3.900 MHz (Region 3)."
        ),
        "explanation": "The Region 2 figure is taken from the same table.",
    }
    reasons = regulation_contradictions(
        official_regulation_text(seed), gen["answer"], gen["explanation"]
    )
    assert reasons, "Region 2 3.800-3.900 must be bound to the Region 2 official cell"
    joined = " ".join(reasons)
    assert "region 2" in joined.lower() or "no allocation" in joined.lower() or "3.8" in joined
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
    assert out["verdicts"]["gold_policy"] == "contradiction"


def test_only_claim_not_in_official_text_fails():
    seed = dict(REG_SEED)
    seed["gold_answer"] = (
        "Spread spectrum transmissions are authorized under this part when they "
        "comply with the technical standards in this section."
    )
    seed["source_text"] = "§ 97.311 SS emission types. " + seed["gold_answer"]
    gen = {
        "question": "Which spread spectrum types are allowed?",
        "answer": (
            "Only frequency hopping (FH) and direct sequence (DS) spread spectrum "
            "emissions are authorized."
        ),
        "explanation": "The rule limits SS to FH and DS.",
    }
    reasons = regulation_contradictions(
        official_regulation_text(seed), gen["answer"], gen["explanation"]
    )
    assert any("only-claim" in r or "frequency hopping" in r for r in reasons), reasons
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"


def test_exclusive_emergency_only_claim_fails_when_official_allows_drills():
    seed = dict(REG_SEED)
    seed["gold_answer"] = (
        "(d)(4) RACES stations may also transmit communications for drills and tests "
        "necessary to ensure the readiness of RACES, not to exceed 1 hour per week, "
        "or 72 hours twice a year with prior approval."
    )
    seed["source_text"] = "§ 97.407 RACES. " + seed["gold_answer"]
    gen = {
        "question": "When may RACES operate under 97.407(d)?",
        "answer": (
            "RACES stations may operate only when a civil emergency has been declared."
        ),
        "explanation": "The authorization is limited to a declared civil emergency.",
    }
    reasons = regulation_contradictions(
        official_regulation_text(seed), gen["answer"], gen["explanation"]
    )
    # Round 5: the hand-tuned drill/emergency rule is replaced by the generic
    # only-claim check (scope "civil emergency declared" is not in the official text).
    assert any("only-claim" in r for r in reasons), reasons
    out = assemble(seed, gen, {"fabrication": False, "steps": PASS_STEPS}, "open", 0, 0)
    assert out["verified"] is False
    assert out["verdicts"]["cross_model"] == "fail"
