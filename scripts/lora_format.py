"""Shared prompt format for LoRA training (SFT export) and holdout eval.

训练导出和评测共用同一套提示词格式（第 10 轮评审 #2、#3）：
One prompt format for both SFT export and eval (review round 10 #2, #3):

- The user turn lists the question and lettered choices ``A.`` … ``D.``.
- The assistant turn starts with ``Answer: X`` (X = choice letters,
  uppercase), then a blank line and the explanation.
- ``extract_letters`` parses a model reply strictly: the leading
  ``Answer: X`` line wins; otherwise the first explicit marker; "A or B" and
  conflicting markers are unparseable. Uppercase letters only, so the
  English article "a" is never read as choice A. An unparseable reply
  returns "" and is counted as wrong *and* as a parse failure.
- ``shuffle_choices`` permutes choices deterministically per item id and
  remaps the gold key (CRAC lists the correct answer first in 121/138 items).

No torch / transformers imports here, so this module is unit-testable.
"""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata

LETTERS = "ABCD"
SYSTEM_PROMPT = (
    "You are a careful amateur-radio exam tutor. "
    "Reply with the line 'Answer: X' first, where X is the letter of the correct choice, "
    "then a blank line and a brief explanation. Do not invent regulation numbers or values."
)
INSTRUCTION_SINGLE = "Reply with 'Answer: X' on the first line (X is one of {letters}), then explain briefly."
INSTRUCTION_MULTI = (
    "One or more choices may be correct. Reply with 'Answer: ' followed by every correct letter "
    "in alphabetical order (for example 'Answer: AC') on the first line, then explain briefly. "
    "本题可能有多个正确选项，请在第一行按字母顺序写出全部正确选项，例如 'Answer: AC'。"
)
OPEN_INSTRUCTION = "Answer the question, then explain briefly."
EVAL_SHUFFLE_SEED = 20261120


class FormatError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Building prompts
# ---------------------------------------------------------------------------

def letters_for(n_choices: int) -> str:
    if not 2 <= n_choices <= len(LETTERS):
        raise FormatError(f"expected 2-4 choices, got {n_choices}")
    return LETTERS[:n_choices]


def format_mc_user(question: str, choices: list[str], multi: bool = False) -> str:
    question = (question or "").strip()
    if not question:
        raise FormatError("empty question")
    if any(not (c or "").strip() for c in choices):
        raise FormatError("empty choice text")
    letters = letters_for(len(choices))
    lines = [question, ""]
    lines += [f"{letter}. {choice.strip()}" for letter, choice in zip(letters, choices)]
    lines += ["", INSTRUCTION_MULTI if multi else INSTRUCTION_SINGLE.format(letters=", ".join(letters))]
    return "\n".join(lines)


def format_mc_assistant(key: str, explanation: str = "") -> str:
    key = normalize_key(key)
    expl = (explanation or "").strip()
    return f"Answer: {key}" + (f"\n\n{expl}" if expl else "")


def mc_messages(question: str, choices: list[str], key: str | None = None,
                explanation: str = "", multi: bool = False) -> list[dict]:
    """Chat messages for an MC item. With ``key`` it is a training example;
    without, it is an eval prompt (system + user only)."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_mc_user(question, choices, multi=multi)},
    ]
    if key is not None:
        msgs.append({"role": "assistant", "content": format_mc_assistant(key, explanation)})
    return msgs


def open_messages(question: str, answer: str, explanation: str = "") -> list[dict]:
    """Free-form regulation records (no choices; never evaluated by letter)."""
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        raise FormatError("open record needs question and answer")
    expl = (explanation or "").strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{question}\n\n{OPEN_INSTRUCTION}"},
        {"role": "assistant", "content": answer + (f"\n\n{expl}" if expl else "")},
    ]


# ---------------------------------------------------------------------------
# Keys, shuffling
# ---------------------------------------------------------------------------

def normalize_key(key: str) -> str:
    k = (key or "").strip().upper()
    if not k or not re.fullmatch(r"[A-D]{1,4}", k) or len(set(k)) != len(k):
        raise FormatError(f"bad answer key {key!r}")
    return "".join(sorted(k))


def ncvec_correct_letter(source_text: str) -> str:
    """Gold from the official 'Correct choice: X. …' line of a NCVEC seed."""
    m = re.search(r"^Correct choice:\s*([A-D])[\.\)]", source_text or "", re.M)
    if not m:
        raise FormatError("no 'Correct choice: X.' line in NCVEC source_text")
    return m.group(1)


def shuffle_choices(item_id: str, choices: list[str], key: str,
                    seed: int = EVAL_SHUFFLE_SEED) -> tuple[list[str], str, list[int]]:
    """Deterministic per-item permutation. Returns (choices, remapped key, order).

    ``order[new_index] = old_index``. The same id + seed gives the same order
    for the base and the adapter run.
    """
    key = normalize_key(key)
    n = len(choices)
    letters = letters_for(n)
    if any(ch not in letters for ch in key):
        raise FormatError(f"key {key} out of range for {n} choices")
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    order = list(range(n))
    rng.shuffle(order)
    new_choices = [choices[i] for i in order]
    old_to_new = {old: new for new, old in enumerate(order)}
    new_key = "".join(sorted(letters[old_to_new[letters.index(ch)]] for ch in key))
    return new_choices, new_key, order


# ---------------------------------------------------------------------------
# Strict parsing of a model reply
# ---------------------------------------------------------------------------

# One letter group, A–D uppercase, not part of a word ("C-class", "A dipole").
_GROUP = r"[\(（]?([A-D]{1,4})(?![A-Za-z0-9\-])[\)）]?"
# A further letter joined by a comma / "and" / 和 counts only if it is itself
# followed by the end, punctuation or another joiner ("Answer: B, A is wrong"
# stays B; "Answer: B and C" is BC). A newline never joins letters.
_JOIN = re.compile(
    r"[ \t]*(?:,|，|、|&|和|及|以及|\band\b)[ \t]*" + _GROUP
    + r"(?=[ \t]*(?:$|[,，、&.。;；!)）\n]|\band\b|和|及))",
    re.M,
)
_FIRST = re.compile(r"[ \t]*\**" + _GROUP)
# "A or B", "A/B", "A 或 B" right after the letters → ambiguous.
_OR = re.compile(r"[ \t]*(?:\bor\b|或者|或|/)[ \t]*[\(（]?[A-D](?![A-Za-z0-9\-])")
# Leading format required by training: "Answer: X" / "**Answer:** X" / "答案：X".
_LEAD_RE = re.compile(r"^\**[ \t]*(?i:answer|正确答案|答案)[ \t]*\**[ \t]*[:：][ \t]*\**")
# Anywhere: "answer is C", "the answer B", "correct choice is A", "答案是 C".
_MARKER_RE = re.compile(
    r"(?i:\banswer|\bcorrect (?:choice|option)|正确答案|答案)\**[ \t]*(?i:is\b|是|为)?[ \t]*[:：=]?[ \t]*\**"
)
# Reply that ends with a bare choice letter: "…, so D", "Bad …; C", "(B)."
_TRAILING_RE = re.compile(r"(?:^|[\s;,:；，：(（])[\(（]?([A-D])[\)）]?[\.。!]?\s*$")
_TRAILING_OR_RE = re.compile(r"[A-D][\)）]?[ \t]*(?:\bor\b|或者|或|/)[ \t]*[\(（]?[A-D][\)）]?[\.。!]?\s*$")
# Reply that is only the letter(s): "B", "(C)", "AC", "B."
_BARE_RE = re.compile(r"^\s*[\(（]?([A-D]{1,4})[\)）]?[\.。]?\s*$")
AMBIGUOUS = None  # sentinel returned by _letters_at


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    # Drop a Qwen3 thinking block if the template emitted one.
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    return text.strip()


def _letters_at(text: str, pos: int) -> str | None:
    """Letters starting at ``pos``: "" if none, None if ambiguous ("A or B")."""
    m = _FIRST.match(text, pos)
    if not m:
        return ""
    letters = set(m.group(1))
    end = m.end()
    while True:
        j = _JOIN.match(text, end)
        if not j:
            break
        letters |= set(j.group(1))
        end = j.end()
    if _OR.match(text, end):
        return AMBIGUOUS
    return "".join(sorted(letters))


def extract_letters(text: str) -> str:
    """Return the sorted choice key ("B", "AC") or "" if unparseable.

    1. The training format: ``Answer: X`` at the start of the first non-empty
       line wins; anything the explanation says afterwards is ignored.
    2. Otherwise the FIRST explicit marker ("answer is X", "答案是 X"); if a
       later marker names different letters, the reply is ambiguous → "".
    3. Otherwise a reply that is only letters, then a bare letter at the end.
    "A or B" (or "A/B", "A 或 B") is ambiguous → "". Multi-answer keys may be
    adjacent ("AC") or joined by commas / "and" / 和 ("B and C" → "BC").
    Letters must be uppercase A–D and not part of a word ("C-class", "A dipole").
    """
    t = _clean(text)
    if not t:
        return ""
    first_line = next((ln.strip() for ln in t.splitlines() if ln.strip()), "")
    lead = _LEAD_RE.match(first_line)
    if lead:
        got = _letters_at(first_line, lead.end())
        if got is AMBIGUOUS:
            return ""
        if got:
            return got
    found: list[str] = []
    for m in _MARKER_RE.finditer(t):
        got = _letters_at(t, m.end())
        if got is AMBIGUOUS:
            if not found:
                return ""
            continue
        if got:
            found.append(got)
    if found:
        return found[0] if all(f == found[0] for f in found) else ""
    m = _BARE_RE.match(t)
    if m:
        return "".join(sorted(set(m.group(1))))
    if _TRAILING_OR_RE.search(t):
        return ""
    m = _TRAILING_RE.search(t)
    if m:
        return m.group(1)
    return ""


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    s = re.sub(r"[\s\.\,;:!?'\"“”‘’()\[\]]+", " ", s)
    return s.strip()


# ---------------------------------------------------------------------------
# SFT export (training side of the shared format)
# ---------------------------------------------------------------------------

def parse_ncvec_seed(seed: dict) -> tuple[str, list[str], str]:
    """(official stem, official choices, gold letter) from a committed NCVEC seed."""
    from holdout import parse_ncvec_source_text  # scripts/ on sys.path

    text = str(seed.get("source_text") or "")
    stem, choices = parse_ncvec_source_text(text)
    key = ncvec_correct_letter(text)
    if len(choices) != 4:
        raise FormatError(f"{seed.get('id')}: expected 4 NCVEC choices, got {len(choices)}")
    return stem, choices, key


def record_to_messages(rec: dict, seeds: dict[str, dict]) -> list[dict]:
    """One verified training record -> chat messages in the shared format.

    Exam records: the (rewritten) question + the official choices of the
    seed in official order, assistant ``Answer: X`` + explanation, where X
    is the seed's official 'Correct choice' letter. The generated answer is
    a paraphrase, so the letter is only used when the verifier recorded
    ``verdicts.gold_match is True`` (answer matches the official key);
    otherwise the record is rejected (FormatError), never trained with a
    guessed letter. Official order is kept for training because the
    generated explanations refer to official letters ("choice C").
    Regulation records have no choices and use the open template.
    """
    rtype = rec.get("type")
    question = (rec.get("question") or rec.get("stem") or "").strip()
    answer = (rec.get("answer") or "").strip()
    expl = (rec.get("explanation") or "").strip()
    if rtype == "exam":
        seed = seeds.get(str(rec.get("seed_id") or ""))
        if seed is None:
            raise FormatError(f"{rec.get('id')}: seed {rec.get('seed_id')!r} not found")
        if (rec.get("verdicts") or {}).get("gold_match") is not True:
            raise FormatError(f"{rec.get('id')}: exam record without gold_match=True")
        _, choices, key = parse_ncvec_seed(seed)
        return mc_messages(question, choices, key=key, explanation=expl)
    return open_messages(question, answer, expl)


def _item_rng(item_id: str, seed: int, salt: str = "") -> random.Random:
    digest = hashlib.sha256(f"{seed}:{salt}:{item_id}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def place_gold(item_id: str, choices: list[str], key: str, target: int,
               seed: int = EVAL_SHUFFLE_SEED) -> tuple[list[str], str, list[int]]:
    """Single-answer item: put the correct choice at position ``target`` and
    shuffle the distractors deterministically. Returns (choices, key, order)."""
    key = normalize_key(key)
    letters = letters_for(len(choices))
    if len(key) != 1 or key not in letters:
        raise FormatError(f"place_gold needs a single in-range key, got {key}")
    if not 0 <= target < len(choices):
        raise FormatError(f"target {target} out of range")
    gold_old = letters.index(key)
    others = [i for i in range(len(choices)) if i != gold_old]
    _item_rng(item_id, seed, "distractors").shuffle(others)
    order = others[:target] + [gold_old] + others[target:]
    return [choices[i] for i in order], letters[target], order


def balanced_layout(items: list[dict], seed: int = EVAL_SHUFFLE_SEED) -> dict[str, tuple[list[str], str, list[int]]]:
    """Deterministic choice orders for one pool so the gold letter is spread
    evenly over A–D (single-answer items rotate A, B, C, D in a seeded item
    order); multi-answer items are shuffled with ``shuffle_choices``.

    ``items``: dicts with ``id``, ``choices``, ``key``. Returns id -> layout.
    """
    out: dict[str, tuple[list[str], str, list[int]]] = {}
    singles = [it for it in items if len(normalize_key(it["key"])) == 1]
    ranked = sorted(singles, key=lambda it: hashlib.sha256(f"{seed}:rank:{it['id']}".encode()).hexdigest())
    for i, it in enumerate(ranked):
        n = len(it["choices"])
        out[it["id"]] = place_gold(it["id"], it["choices"], it["key"], i % n, seed)
    for it in items:
        if it["id"] not in out:
            out[it["id"]] = shuffle_choices(it["id"], it["choices"], it["key"], seed)
    return out
