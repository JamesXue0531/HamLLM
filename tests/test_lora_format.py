"""Shared train/eval prompt format, strict letter parsing, choice re-layout (round 10 #2, #3)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

import holdout
import lora_format as lf

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("text,want", [
    # reviewer's reproductions (round 10 #3)
    ("I think a dummy load, so D", "D"),
    ("It is a C-class amplifier... answer B", "B"),
    ("B is wrong; the answer is C", "C"),
    # tester's cases
    ("A dipole antenna is resonant at a half wavelength.", ""),
    ("Add a resistor in series; the answer is C", "C"),
    ("This is a filter; answer: D", "D"),
    ("Bad grounding causes RF feedback; C", "C"),
    # fixed format and variants
    ("Answer: B\n\nA dipole antenna is …", "B"),
    ("Answer: B", "B"),
    ("**Answer:** D", "D"),
    ("answer: (C)", "C"),
    ("The correct choice is A.", "A"),
    ("答案：C", "C"),
    ("答案：A、B", "AB"),
    ("Answer: AC", "AC"),
    ("Answer: A, C", "AC"),
    ("Answer: CA", "AC"),
    ("B", "B"),
    ("(B).", "B"),
    ("<think>Answer: A</think>\nAnswer: C", "C"),
    ("Ａｎｓｗｅｒ：Ｂ", "B"),  # full-width (NFKC)
    # must not parse
    ("a", ""),
    ("answer: a", ""),
    ("The answer is A-class licensing", ""),
    ("Answer: E", ""),
    ("", ""),
    ("A resistor and a capacitor in series.", ""),
    ("I am not sure.", ""),
])
def test_extract_letters(text, want):
    assert lf.extract_letters(text) == want


# Review round 11: the leading "Answer: X" wins; first marker, not last;
# "A or B" is ambiguous; multi-answer accepts "and".
@pytest.mark.parametrize("text,want", [
    ("Answer: B\n\nOption A is wrong, so answer D is a common trap.", "B"),
    ("Answer: B\n\nThe answer A would be correct for 2 m, not here.", "B"),
    ("Answer: C\n\nA common mistake is to pick answer B.", "C"),
    ("So the answer is A or B.", ""),
    ("Answer: B and C", "BC"),
    # more of the same rules
    ("Answer: A or B", ""),
    ("A or B", ""),
    ("Answer: B/C", ""),
    ("答案：B 或 C", ""),
    ("Answer: B, C and D", "BCD"),
    ("Answer: B, A is wrong because …", "B"),
    ("Answer: B and A dipole is not involved", "B"),
    ("answer is C, not B", "C"),
    ("I think the answer is B; answer B is right.", "B"),
    # no leading line, two different explicit markers → conflict → unparseable
    ("The answer is B. Picking answer C is a trap.", ""),
    # leading line without a letter falls back to the other rules
    ("Answer: the dummy load\nSo the answer is D.", "D"),
])
def test_extract_letters_round11(text, want):
    assert lf.extract_letters(text) == want


def test_lowercase_article_never_choice_a():
    for text in ("a dummy load", "it is a filter", "use a choke, a capacitor and a resistor"):
        assert lf.extract_letters(text) == ""


def test_training_and_eval_prompts_share_the_user_format():
    choices = ["one", "two", "three", "four"]
    train = lf.mc_messages("Q?", choices, key="C", explanation="Because.")
    evalp = lf.mc_messages("Q?", choices)
    assert train[:2] == evalp
    assert train[2]["content"] == "Answer: C\n\nBecause."
    assert lf.extract_letters(train[2]["content"]) == "C"
    user = evalp[1]["content"]
    for line in ("A. one", "B. two", "C. three", "D. four", "Answer: X"):
        assert line in user


def test_multi_answer_prompt_and_key():
    m = lf.mc_messages("多选题？", ["甲", "乙", "丙", "丁"], key="CA", multi=True)
    assert "Answer: AC" in m[1]["content"] and m[2]["content"] == "Answer: AC"


@pytest.mark.parametrize("bad", ["", "E", "AA", "a b", "ABCDE"])
def test_normalize_key_rejects(bad):
    with pytest.raises(lf.FormatError):
        lf.normalize_key(bad)


def test_shuffle_remaps_gold_and_is_deterministic():
    choices = ["w", "x", "y", "z"]
    for key in ("A", "B", "C", "D", "AC", "BCD", "ABCD"):
        c1, k1, o1 = lf.shuffle_choices("item-1", choices, key)
        c2, k2, o2 = lf.shuffle_choices("item-1", choices, key)
        assert (c1, k1, o1) == (c2, k2, o2)
        assert sorted(c1) == sorted(choices)
        gold_text = {choices["ABCD".index(ch)] for ch in key}
        assert {c1["ABCD".index(ch)] for ch in k1} == gold_text


def test_place_gold_puts_answer_at_target():
    choices = ["right", "w1", "w2", "w3"]
    for t in range(4):
        new, key, order = lf.place_gold("x", choices, "A", t)
        assert key == "ABCD"[t] and new[t] == "right" and sorted(new) == sorted(choices)
        assert [choices[i] for i in order] == new


def test_balanced_layout_spreads_gold_even_when_all_official_a():
    # CRAC-like: correct answer always listed first.
    items = [{"id": f"c{i}", "choices": [f"ok{i}", "b", "c", "d"], "key": "A"} for i in range(40)]
    lay = lf.balanced_layout(items)
    counts = Counter(lay[it["id"]][1] for it in items)
    assert counts == Counter({"A": 10, "B": 10, "C": 10, "D": 10})
    for it in items:
        new, key, _ = lay[it["id"]]
        assert new["ABCD".index(key)] == it["choices"][0]


def test_ncvec_gold_from_correct_choice_line():
    seeds = {s["id"]: s for s in holdout.load_jsonl(holdout.NCVEC_SEEDS)}
    # gold_answer of these 7 lost its letter; the 'Correct choice' line has it.
    want = {"fcc-tech-T0C09": "B", "fcc-tech-T1D02": "B", "fcc-tech-T7D08": "A", "fcc-tech-T8D12": "A",
            "fcc-extra-E5A04": "A", "fcc-extra-E7B04": "A", "fcc-extra-E7H02": "C"}
    for sid, letter in want.items():
        stem, choices, key = lf.parse_ncvec_seed(seeds[sid])
        assert key == letter and len(choices) == 4 and stem
    with pytest.raises(lf.FormatError):
        lf.ncvec_correct_letter("Q: x\nA. a\nB. b")


def _open_rows():
    return holdout.load_jsonl(ROOT / "data/verified/fcc_part97/open.jsonl")


def test_record_to_messages_exam_uses_seed_choices_and_letter():
    seeds = {s["id"]: s for s in holdout.load_jsonl(holdout.NCVEC_SEEDS)}
    rec = next(r for r in _open_rows() if r["id"] == "fcc-tech-T1A01-flash-open")
    msgs = lf.record_to_messages(rec, seeds)
    assert msgs[1]["content"].startswith(rec["question"])
    assert "C. Advancing skills in the technical and communication phases of the radio art" in msgs[1]["content"]
    assert msgs[2]["content"].startswith("Answer: C\n\n")


def test_record_to_messages_rejects_unmatched_gold_and_missing_seed():
    seeds = {s["id"]: s for s in holdout.load_jsonl(holdout.NCVEC_SEEDS)}
    rec = dict(next(r for r in _open_rows() if r["type"] == "exam"))
    bad = json.loads(json.dumps(rec))
    bad["verdicts"]["gold_match"] = False
    with pytest.raises(lf.FormatError, match="gold_match"):
        lf.record_to_messages(bad, seeds)
    with pytest.raises(lf.FormatError, match="seed"):
        lf.record_to_messages({**rec, "seed_id": "nope"}, seeds)


def test_record_to_messages_regulation_is_open():
    rec = next(r for r in _open_rows() if r["type"] == "regulation")
    msgs = lf.record_to_messages(rec, {})
    assert not msgs[2]["content"].startswith("Answer: ")
    assert lf.OPEN_INSTRUCTION in msgs[1]["content"]


def test_all_verified_open_records_format():
    """Every training-eligible record renders in the shared format."""
    seeds = {s["id"]: s for s in holdout.load_jsonl(holdout.NCVEC_SEEDS)}
    kept, _ = holdout.filter_records(_open_rows())
    assert len(kept) == holdout.EXPECTED_OPEN_TRAIN_COUNT
    n_mc = 0
    for rec in kept:
        msgs = lf.record_to_messages(rec, seeds)
        n_mc += msgs[2]["content"].startswith("Answer: ")
    assert n_mc == 1273
