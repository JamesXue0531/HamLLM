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
TRAIN_SHUFFLE_SEED = 20261206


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

# One letter group, A–D uppercase, not part of a word or hyphenated token ("C-class", "A1").
_GROUP = r"[\(（]?([A-D]{1,4})(?![A-Za-z0-9\-])[\)）]?"
# A further letter joined by a comma / "and" / 和 counts only if it is itself
# followed by the end, punctuation, plural "are"/均/都, or another joiner
# ("Answer: B, A is wrong" stays B; "Answer: A, B and C are all valid." is ABC).
_JOIN = re.compile(
    r"[ \t]*(?:,|，|、|&|和|及|以及|\band\b)[ \t]*" + _GROUP
    + r"(?=[ \t]*(?:$|[,，、&.。;；!)）\n]|\b(?:and|are)\b|和|及|均|都))",
    re.M,
)
_FIRST = re.compile(r"[ \t]*\**" + _GROUP)
# "A or B", "neither A nor B", "A/B", "A 或 B" right after the letters → ambiguous.
_OR = re.compile(r"[ \t]*(?:(?i:\bor\b|\bnor\b)|或者|或|/)[ \t]*[\(（]?[A-D](?![A-Za-z0-9\-])")
# Leading format required by training: "Answer: X" / "**Answer:** X" / "答案：X".
_LEAD_RE = re.compile(r"^\**[ \t]*(?i:answer|正确答案|答案)[ \t]*\**[ \t]*[:：][ \t]*\**")
# Anywhere: "answer is C", "the answer B", "correct choice is A", "答案是 C".
_MARKER_RE = re.compile(
    r"(?i:\banswer|\bcorrect (?:choice|option)|正确答案|答案)\**[ \t]*(?i:is\b|是|为)?[ \t]*[:：=]?[ \t]*\**"
)
# Reply that ends with a bare choice letter: "…, so D", "Bad …; C", "(B)."
_TRAILING_RE = re.compile(r"(?:^|[\s;,:；，：(（])[\(（]?([A-D])[\)）]?[\.。!]?\s*$")
_TRAILING_OR_RE = re.compile(r"[A-D][\)）]?[ \t]*(?:(?i:\bor\b|\bnor\b)|或者|或|/)[ \t]*[\(（]?[A-D][\)）]?[\.。!]?\s*$")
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


def parse_crac_seed(seed: dict) -> tuple[str, list[str], str]:
    """(official stem, official choices, gold letters) from a CRAC seed."""
    text = str(seed.get("source_text") or "")
    stem_parts: list[str] = []
    choices: list[str] = []
    key = ""
    mode: str | None = None
    for line in text.splitlines():
        if line.startswith("题干："):
            mode = "stem"
            stem_parts = [line[3:].strip()]
        elif re.match(r"^[A-Da-d]\.\s*", line):
            mode = "choice"
            choices.append(re.sub(r"^[A-Da-d]\.\s*", "", line).strip())
        elif line.startswith("正确答案："):
            mode = None
            m = re.match(r"^正确答案：\s*([A-Da-d]{1,4})(?:[。.]|\s|$)", line)
            if m:
                key = normalize_key(m.group(1))
        elif line.startswith("官方题目"):
            mode = None
        elif mode == "stem":
            stem_parts.append(line.strip())
        elif mode == "choice" and choices:
            choices[-1] = (choices[-1] + " " + line.strip()).strip()
    stem = " ".join(p for p in stem_parts if p)
    if not stem or len(choices) != 4:
        raise FormatError(f"{seed.get('id')}: expected stem + 4 CRAC choices, got {len(choices)}")
    if not key:
        raise FormatError(f"{seed.get('id')}: missing '正确答案：X' line in CRAC source_text")
    return stem, choices, key


_ZH_PROTECT_PATTERNS = (
    # License classes: 适用 A/B/C 类, A/B/C 类, A/B 类, B/C 类
    re.compile(r"(?:适用(?:类别)?|类别)\s*(?:A/B/C|A/B|B/C)(?:\s*类)?"),
    re.compile(r"(?<![A-Za-z0-9])(?:A/B/C|A/B|B/C)(?:\s*类)?(?![A-Za-z0-9])"),
    # Amplifier / license classes: A 类, B 类, C 类, D 类, AB 类, Class A/B/AB/C/D
    re.compile(r"(?<![A-Za-z0-9])(?:AB|[A-D])\s*类"),
    re.compile(r"(?i)\bclass\s*(?:AB|[A-D])\b"),
    # Technical acronyms that consist solely of letters A-D
    re.compile(r"(?<![A-Za-z0-9])(?:DAC|CAD|BAD|CAB|DAB)(?![A-Za-z0-9])"),
    # AC / DC electrical & callsign prefix terms
    re.compile(
        r"(?:缩写|前缀|呼号|交流|直流|电源|电压|电流|耦合|分量|供电|信号|偏置|电阻|负载|测试)"
        r"\s*(?:为|是)?\s*(?:AC|DC)(?![A-Za-z0-9])"
    ),
    re.compile(
        r"(?<![A-Za-z0-9])(?:AC|DC)\s*"
        r"(?:电源|电压|电流|信号|分量|耦合|供电|交流|直流|对应|表示|是英文|属于|，属于|、DC|、AC|/DC|/AC)"
    ),
    # Callsigns, emission codes, electrical units, and formulas (e.g. 5A, F2B, 2 A, 25 C, 25 °C, B×K)
    re.compile(r"(?<=\d)\s*[A-D](?![A-Za-z0-9])"),
    re.compile(r"°\s*C\b"),
    re.compile(r"(?<![A-Za-z0-9+])[A-D]\s*[=＝≈<>≥≤×÷*/](?![A-D]{2,4}(?![A-Za-z0-9]))"),
    re.compile(r"[=＝≈<>≥≤×÷*/]\s*[A-D](?![A-Za-z0-9+])"),
    # Physical antenna segments (A 段 / B 段 / C 段) and flip-flop pins (D 端 / 输入端 D)
    re.compile(r"(?<![A-Za-z0-9])[A-D]\s*(?:段|端)(?![A-Za-z0-9])"),
    re.compile(r"(?:输入端|输出端|触发器)\s*[A-D](?![A-Za-z0-9])"),
)


def remap_zh_choice_letters(text: str, old_to_new: dict[str, str], old_key: str) -> str:
    """Remap choice-letter references (A-D / AB / A+B+C) inside a Chinese CRAC
    explanation after shuffling choices, while preserving license classes
    (A/B/C 类, AB 类), technical abbreviations (AC, DC, DAC), units (2 A, 25 C),
    formulas (Bn = B × K), and physical labels (A 段, D 端)."""
    if not text or all(k == v for k, v in old_to_new.items()):
        return text

    placeholders: list[str] = []

    def _hold(val: str) -> str:
        idx = len(placeholders)
        placeholders.append(val)
        return f"\x00H{idx}\x00"

    work = text
    for pat in _ZH_PROTECT_PATTERNS:
        work = pat.sub(lambda m: _hold(m.group(0)), work)

    def _map_combo(letters_str: str) -> str:
        return "".join(sorted(old_to_new[ch] for ch in letters_str))

    is_multi = len(normalize_key(old_key)) > 1

    # 1. Plus-joined choice sums like A+B+C=ABC or A+B (multi-choice only so
    #    physical segment sums like trapped-dipole A+B+C in MC1 stay intact).
    if is_multi:
        def _repl_plus(m: re.Match) -> str:
            atoms = m.group(1).split("+")
            mapped = sorted(old_to_new[a] for a in atoms)
            res = "+".join(mapped)
            if m.group(2):
                res += "=" + "".join(mapped)
            return _hold(res)

        work = re.sub(
            r"(?<![A-Za-z0-9])([A-D](?:\+[A-D]){1,3})(?:=([A-D]{2,4}))?(?![A-Za-z0-9])",
            _repl_plus,
            work,
        )

    # 2. Multi-letter choice keys (2-4 distinct letters in A-D).
    def _repl_multi(m: re.Match) -> str:
        tok = m.group(1)
        if len(set(tok)) != len(tok):
            return _hold(tok)
        if not is_multi and tok in {"AC", "DC", "BCD"}:
            before = work[max(0, m.start() - 6):m.start()]
            if not re.search(r"(?:答案|选项|正确|选|组合|即|：|:)\s*$", before):
                return _hold(tok)
        return _hold(_map_combo(tok))

    work = re.sub(r"(?<![A-Za-z0-9])([A-D]{2,4})(?![A-Za-z0-9])", _repl_multi, work)

    # 3. Separated pure choice-letter lists (e.g. A、B、C -> sorted remapped letters).
    def _repl_list(m: re.Match) -> str:
        sep = m.group(2)
        parts = [p.strip() for p in m.group(1).split(sep)]
        if all(len(p) == 1 and p in old_to_new for p in parts) and len(set(parts)) == len(parts):
            return _hold(sep.join(sorted(old_to_new[p] for p in parts)))
        return m.group(0)

    work = re.sub(
        r"(?<![A-Za-z0-9])([A-D](?:([、,，])\s*[A-D]){1,3})(?!\s*[《“\"\.\(（A-Za-z0-9])",
        _repl_list,
        work,
    )

    # 4. Remaining standalone single choice letters A-D.
    work = re.sub(
        r"(?<![A-Za-z0-9])([A-D])(?![A-Za-z0-9])",
        lambda m: _hold(old_to_new[m.group(1)]),
        work,
    )

    for idx, val in enumerate(placeholders):
        work = work.replace(f"\x00H{idx}\x00", val)
    return work


_INLINE_ZH_CHOICES_RE = re.compile(
    r"(?:(?:请从(?:下列|以下)(?:选项|四项|各项)?中选出[^：:]*|请判断|选项(?:为|如下)?)?[：:]\s*)?"
    r"A[\.．]\s*.+?B[\.．]\s*.+?C[\.．]\s*.+?D[\.．]\s*.+$",
    re.S,
)


def _strip_inline_zh_choices(question: str) -> str:
    """Remove redundant inline 'A. ... B. ... C. ... D. ...' option listings
    embedded at the end of a rewritten Chinese question, because
    ``format_mc_user`` appends the (shuffled) choices right below it."""
    m = _INLINE_ZH_CHOICES_RE.search(question)
    if not m:
        return question
    cleaned = question[:m.start()].rstrip(" ：:，,；;")
    return cleaned if cleaned else question


def record_to_messages(rec: dict, seeds: dict[str, dict], *,
                       shuffle_crac: bool = True,
                       train_shuffle_seed: int = TRAIN_SHUFFLE_SEED) -> list[dict]:
    """One verified training record -> chat messages in the shared format.

    Exam records: the (rewritten) question + the official choices of the
    seed, assistant ``Answer: X`` + explanation, where X is the seed's
    official 'Correct choice' / '正确答案' letter(s). The generated answer is
    a paraphrase, so the letter is only used when the verifier recorded
    ``verdicts.gold_match is True`` (answer matches the official key);
    otherwise the record is rejected (FormatError), never trained with a
    guessed letter.

    For NCVEC (English), official choice order is already balanced across A-D
    and kept as-is. For CRAC (Chinese), the official pool lists the correct
    answer first in ~100% of single-choice items (A) and ~98% of multi-choice
    items (AB / ABC), which causes severe A-position shortcut overfitting if
    left unshuffled. When ``shuffle_crac=True`` (default), CRAC choices are
    deterministically shuffled per record id with ``train_shuffle_seed``, the
    gold key is remapped, and choice-letter references in ``explanation`` are
    remapped to match. Regulation / circuit / propagation records use the open
    template.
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
        src_text = str(seed.get("source_text") or "")
        is_zh = str(seed.get("lang") or "").startswith("zh") or "正确答案：" in src_text
        _, choices, key = parse_crac_seed(seed) if is_zh else parse_ncvec_seed(seed)
        if is_zh and shuffle_crac:
            question = _strip_inline_zh_choices(question)
            item_id = str(rec.get("id") or rec.get("seed_id") or question)
            choices, new_key, order = shuffle_choices(item_id, choices, key, seed=train_shuffle_seed)
            letters = letters_for(len(choices))
            old_to_new = {letters[old_i]: letters[new_i] for new_i, old_i in enumerate(order)}
            expl = remap_zh_choice_letters(expl, old_to_new, key)
            key = new_key
        return mc_messages(question, choices, key=key, explanation=expl, multi=(len(key) > 1))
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
