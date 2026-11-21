"""Regulation (Part 97 and similar) contradiction checks.

法规判定：拿答案和官方原文逐句对齐，再做通用检查，不靠从某几道题里摘出来的关键词表。
Regulation verdict helpers. Claimed sentences are aligned to official sentences
by shared content tokens, then generic structural checks run on the aligned
pairs (round 5, after review round 4 and 测试工程师's regression report):

* modal / deontic polarity: may vs must/shall, permitted vs prohibited,
  obligation vs prohibition, compared per predicate verb and per sentence;
* quantifier insertion: an "only"/"all" (仅/只/所有) claim whose scope is not
  in the official text;
* number / unit binding: every quantity (durations, intervals, power, counts,
  "twice", frequencies, ages, ...) must match the quantity of the same kind in
  the aligned official sentence; frequency ranges bind to class / band / ITU
  region rows of official tables (ditto "Do" rows inherit the band);
* section match: answers about a different rule;
* citation validity lives in common.fabricated_part97_citations.

Language support is a small lexicon per language (English and Chinese below),
so Chinese regulations (e.g. 工信部令第67号) plug in without new rules.
No network, no API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

REGULATION_GOLD_POLICY = (
    "James (2026-11-20 17:11 America/New_York; tightened 18:00 ET, round 4; "
    "generic checks round 5): For regulation / Part 97 items (open or closed "
    "book), a wording or form difference from the official gold text is not a "
    "fail. A wording-only pass requires positive evidence of agreement with the "
    "official text: at least KEY_FACT_COVERAGE_THRESHOLD of the key facts of the "
    "relevant official part (whole prose, plus only the table rows the answer "
    "talks about) must appear in the answer or explanation. Otherwise the gold "
    "aspect is unsure and the record is not verified. A real contradiction is a "
    "fail, also when the answer otherwise copies the official text: any number "
    "or quantity (duration, interval, power, count, 'twice', age, frequency, "
    "band) that differs from the official one bound to the same sentence / row / "
    "region / class; may vs must/shall; permitted vs prohibited; an 'only'/'all' "
    "claim not in the official text; or an answer to a different section. "
    "Fabricated 97.xxx citations still fail. Non-regulation items still require "
    "gold_agrees."
)

# Fraction of official key facts that must appear in the claimed text before a
# lexical mismatch may be treated as wording-only (and eligible to verify).
KEY_FACT_COVERAGE_THRESHOLD = 0.45

_WORD_NUM = {
    "twenty-one": "21", "twenty-two": "22", "twenty-three": "23", "twenty-four": "24",
    "twenty-five": "25", "twenty-six": "26", "twenty-seven": "27", "twenty-eight": "28",
    "twenty-nine": "29",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "eleven": "11",
    "twelve": "12",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000",
    "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
}


def _normalize_words(s: str) -> str:
    """Replace spelled-out numbers with digits. Longer phrases first (sixteen before six)."""
    out = (s or "").lower()
    for w, n in sorted(_WORD_NUM.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(rf"\b{re.escape(w)}\b", n, out)
    return out


_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "that", "this",
    "with", "from", "by", "as", "is", "are", "be", "been", "being", "was", "were",
    "it", "its", "at", "if", "not", "no", "may", "must", "shall", "than", "then",
    "station", "amateur", "operator", "section", "part", "rule", "rules", "the",
}

_RANGE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*[-–—]\s*(?P<hi>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>GHz|MHz|kHz|Hz)?",
    re.I,
)


def _unit_kind(unit: str | None) -> str:
    u = (unit or "").lower().replace(" ", "")
    if u in {"year", "years", "yearold", "yearsold"}:
        return "age"
    if u in {"ve", "ves", "examiner", "examiners"}:
        return "count"
    if u in {"kw", "w", "watt", "watts"}:
        return "P"
    if u in {"ghz", "mhz", "khz", "hz"}:
        return "f"
    if u in {"db"}:
        return "dB"
    if u in {"km", "m", "meter", "meters"}:
        return "len"
    return u or "num"


def _si(val: float, unit: str | None) -> float:
    u = (unit or "").lower()
    scale = {
        "ghz": 1e9, "mhz": 1e6, "khz": 1e3, "hz": 1.0,
        "kw": 1e3, "w": 1.0, "watt": 1.0, "watts": 1.0,
        "km": 1e3, "m": 1.0, "meter": 1.0, "meters": 1.0,
    }.get(u, 1.0)
    return val * scale



def _nearby_freq_unit(text: str, pos: int) -> str:
    """Prefer an explicit unit on the range; else the last GHz/MHz/kHz/Hz in the prior 250 chars (table headers)."""
    before = (text or "")[max(0, pos - 250) : pos]
    found = re.findall(r"\b(GHz|MHz|kHz|Hz)\b", before, re.I)
    return found[-1] if found else ""


def _extract_ranges(text: str) -> list[tuple[float, float, str]]:
    ranges = []
    for m in _RANGE.finditer(text or ""):
        lo, hi = float(m.group("lo")), float(m.group("hi"))
        if lo >= hi:
            continue
        # Skip arithmetic "width 146 - 144" / "5.85 - 5.83 =".
        start, end = m.start(), m.end()
        around = (text or "")[max(0, start - 12) : end + 8].lower()
        if "width" in around or re.search(r"=\s*$", around) or "= " in around[end - start :]:
            continue
        unit = m.group("unit") or _nearby_freq_unit(text or "", start)
        ranges.append((_si(lo, unit or None), _si(hi, unit or None), _unit_kind(unit) if unit else "raw"))
    return ranges


def _close_pair(a: float, b: float, c: float, d: float) -> bool:
    span = max(abs(c), abs(d), 1e-18)
    return abs(a - c) / span <= 0.01 and abs(b - d) / span <= 0.01


def _range_matches(got: tuple[float, float, str], official: list[tuple[float, float, str]]) -> bool:
    glo, ghi, gk = got
    for olo, ohi, ok in official:
        if gk == "f" and ok == "f":
            if _close_pair(glo, ghi, olo, ohi):
                return True
        elif gk == ok and gk != "raw":
            if _close_pair(glo, ghi, olo, ohi):
                return True
        elif gk == "raw" or ok == "raw":
            # Same bare numbers, or one side is Hz and the other is still in MHz/kHz digits.
            if _close_pair(glo, ghi, olo, ohi):
                return True
            for scale in (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
                if _close_pair(glo, ghi, olo * scale, ohi * scale) or _close_pair(
                    glo * scale, ghi * scale, olo, ohi
                ):
                    return True
    return False



_STEM_IRREG = {
    "automatically": "automatic", "automaticallys": "automatic",
    "locally": "local", "remotely": "remote",
    "communications": "communication",
}


def _stem_token(w: str) -> str:
    w = (w or "").lower()
    if w in _STEM_IRREG:
        return _STEM_IRREG[w]
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 6:
        return w[:-3]
    if w.endswith("ed") and len(w) > 5:
        return w[:-2]
    if w.endswith("es") and len(w) > 5:
        return w[:-2]
    if w.endswith("ly") and len(w) > 5:
        return _stem_token(w[:-2])
    if w.endswith("s") and len(w) > 4 and not w.endswith("ss"):
        return w[:-1]
    return w


_KEY_STOP = _STOP | {
    "designed", "provide", "provided", "following", "official", "requirement",
    "requirements", "specified", "paragraph", "paragraphs", "section", "sections",
    "subsection", "including", "pursuant", "thereof", "herein", "above", "below",
    "within", "without", "between", "among", "other", "others", "also", "into",
    "these", "those", "their", "them", "been", "being", "regulation", "regulations",
    "amended", "commission", "chapter", "title", "having", "expressed",
    "fundamental", "purpose", "designed", "under", "such", "which", "when",
    "where", "than", "then", "each", "from", "with", "that", "this",
}


def _official_body(text: str) -> str:
    """Drop Federal Register amendment stamps, eCFR retrieval headers, and bare section cites.

    Those add numbers (dates, FR pages, 47 CFR) that are not the gold's key facts.
    """
    t = text or ""
    t = re.sub(r"\[\[.*?\]\]", " ", t, flags=re.S)
    t = re.sub(r"Official text from 47 CFR \(eCFR [^)]+\)\s*:?", " ", t, flags=re.I)
    t = re.sub(r"U\.S\. government work \([^)]*\)\s*\.?", " ", t, flags=re.I)
    t = re.sub(r"\bas amended(?: at)?[^.\n]*", " ", t, flags=re.I)
    t = re.sub(r"\b\d{1,3}\s+FR\s+\d+\b", " ", t, flags=re.I)
    t = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\s+\d{1,2},\s+\d{4}",
        " ",
        t,
        flags=re.I,
    )
    t = re.sub(r"eCFR Title \d+ current as of \S+", " ", t, flags=re.I)
    return t


def official_key_facts(official: str) -> set[str]:
    """Distinctive official facts: numbers and content terms, after word-number normalization."""
    text = _normalize_words(_official_body(official or ""))
    # Mask § / 47 CFR cites so "97.301" / "1.913" are not treated as gold facts.
    text_for_nums = re.sub(r"(?:§\s*|47\s*cfr\s+)\d+\.\d+[a-z0-9().-]*", " ", text, flags=re.I)
    text_for_nums = re.sub(r"\b97\.\d+[a-z0-9().-]*", " ", text_for_nums)
    text_for_nums = re.sub(r"\b(?:19|20)\d{2}\b", " ", text_for_nums)
    facts: set[str] = set()
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", text_for_nums):
        n = m.group(0)
        if n.isdigit() and len(n) >= 5:
            continue  # FR page / docket numbers
        facts.add("num:" + n)
    for w in re.findall(r"[a-z]+", text):
        if w in _KEY_STOP:
            continue
        if len(w) < 5:  # short acronyms come from the upper-case scan below
            continue
        facts.add("t:" + _stem_token(w))
    # 2-3 letter official indicators (KT, AG, AE, J3E, R3E) from the raw body.
    raw = _official_body(official or "")
    for m in re.finditer(r"\b([A-Z]{2,3}\d?[A-Z]?)\b", raw):
        tok = m.group(1).lower()
        if tok in {"mhz", "khz", "ghz", "the", "for", "and", "itu", "cfr", "fcc", "ss"}:
            continue
        facts.add("t:" + tok)
    return facts


def relevant_official_text(official: str, claimed: str) -> str:
    """Official prose plus only the table rows the claimed text talks about.

    Rows count as relevant when their band label (ditto "Do" rows inherit the
    band above) or one of their ranges appears in the claimed text. Without
    tables this is the whole official text. Coverage of a 75 m answer is then
    measured against the 75 m rows, not the whole band plan (round 5).
    """
    lines = (official or "").splitlines()
    if not any(l.count("|") >= 3 for l in lines):
        return official or ""
    claim = _normalize_words(claimed or "")
    claim_ranges = {(round(a, 4), round(b, 4)) for a, b in
                    ((float(m.group("lo")), float(m.group("hi"))) for m in _RANGE.finditer(claim))}
    claim_bands = {re.sub(r"\s+", "", f"{m.group(1)}{m.group(2)}").lower() for m in _BAND_PAT.finditer(claim)}
    for gm in _BAND_GROUP_PAT.finditer(claim):
        claim_bands |= {f"{gm.group(1)}m", f"{gm.group(2)}m"}
    claim_classes = {_class_key(m.group(0)) for m in _CLASS_PAT.finditer(claim)} - {None}
    keep: list[str] = []
    band = None
    row_class = None
    for line in lines:
        if line.count("|") < 3:
            cm = _CLASS_PAT.search(line)
            if cm and re.search(r"\b(class|operator license|control operator)\b", line, re.I):
                row_class = _class_key(cm.group(0))
                if claim_classes and row_class not in claim_classes:
                    continue  # heading of a license class the answer does not discuss
            keep.append(line)
            continue
        if claim_classes and row_class and row_class not in claim_classes:
            continue
        cells = [c.strip() for c in line.split("|")]
        head = cells[0]
        if re.match(r"^do\.?$", head, re.I):
            row_band = band
        else:
            bm = _BAND_PAT.search(head)
            row_band = re.sub(r"\s+", "", f"{bm.group(1)}{bm.group(2)}").lower() if bm else None
            band = row_band
        if row_band is None:
            continue  # header rows ("Wavelength band | ITU Region 1", "HF | MHz")
        row_ranges = {(round(float(m.group("lo")), 4), round(float(m.group("hi")), 4))
                      for m in _RANGE.finditer(line)}
        if row_band in claim_bands or (row_ranges & claim_ranges):
            keep.append(line)
    return "\n".join(keep)


def official_key_fact_coverage(official: str, claimed: str) -> float:
    """Fraction of key facts of the relevant official text attested in the claimed text.

    A wording-only pass requires this to be at least KEY_FACT_COVERAGE_THRESHOLD
    (James 2026-11-20 18:00 America/New_York, round 4). Round 5: for official
    tables only the rows the answer talks about count (relevant_official_text).
    """
    whole = _coverage_of(relevant_official_text(official, claimed), claimed)
    focused = _focused_coverage(official, claimed)
    return max(whole, focused)


# Round 5b: a short, faithful paraphrase of one or two sub-paragraphs of a
# long section should not be held to the whole section.  Coverage is then
# measured on the official sentences the answer actually aligns to, but only
# when the answer is faithful: at least CLAIM_PRECISION_THRESHOLD of its own
# content words/numbers occur in the official text.  The 0.45 coverage
# threshold itself is unchanged.  Vague/over-long summaries (closed 97.513,
# 97.109, 97.21-i-c, 97.311 ...) have precision <= 0.35 and keep whole-section
# coverage.
CLAIM_PRECISION_THRESHOLD = 0.6


def claim_precision(official: str, claimed: str) -> float:
    off = _normalize_words(_official_body(official or ""))
    cl = _normalize_words(claimed or "")
    ct, ot = content_tokens(cl), content_tokens(off)
    num = re.compile(r"\b\d+(?:\.\d+)?\b")
    cn, on = set(num.findall(cl)), set(num.findall(off))
    total = len(ct) + len(cn)
    return (len(ct & ot) + len(cn & on)) / total if total else 0.0


def _focused_coverage(official: str, claimed: str) -> float:
    if not claimed or claim_precision(official, claimed) < CLAIM_PRECISION_THRESHOLD:
        return 0.0
    off = _normalize_words(_official_body(official))
    rows = [Sent(x, content_tokens(x), []) for x in split_sentences(off) if x.count("|") < 3]
    picked: list[str] = []
    for s in split_sentences(_normalize_words(claimed)):
        for c in re.split(r"[,;，；]", s):
            best, shared, _ = _align(Sent(c, content_tokens(c), []), rows)
            if best is not None and shared >= 2 and best.text not in picked:
                picked.append(best.text)
    return _coverage_of("\n".join(picked), claimed) if picked else 0.0


def _coverage_of(official: str, claimed: str) -> float:
    facts = official_key_facts(official)
    if not facts:
        return 0.0
    blob = _normalize_words(claimed or "")
    have = 0
    claimed_stems = {_stem_token(w) for w in re.findall(r"[a-z]+", blob)}
    claimed_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", blob))
    for f in facts:
        if f.startswith("num:"):
            if f.split(":", 1)[1] in claimed_nums:
                have += 1
        else:
            if f.split(":", 1)[1] in claimed_stems:
                have += 1
    return have / len(facts)


_CLASS_PAT = re.compile(
    r"\b(amateur\s+extra|extra\s+class|advanced\s+class|general\s+class|"
    r"technician(?:\s+class)?|novice(?:\s+class)?|advanced|general)\b",
    re.I,
)
_CLASS_KEY = {
    "amateur extra": "extra", "extra class": "extra",
    "advanced class": "advanced", "general class": "general",
    "technician class": "technician", "technician": "technician",
    "novice class": "novice", "novice": "novice",
    "advanced": "advanced", "general": "general",
}
_BAND_PAT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(m|cm|mm)\b", re.I)
_BAND_GROUP_PAT = re.compile(r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*m\b", re.I)


_REGIONS_PAT = re.compile(
    r"\b(?:itu\s+)?regions?\s*([123](?:\s*(?:,|and|&|or)\s*(?:region\s*)?[123])*)\b"
    r"|\(\s*r\s*([123])\s*\)",
    re.I,
)
_CLAUSE_END = re.compile(r";|\.\s|\n|。|；")


def _region_list(m: re.Match) -> list[str]:
    return sorted(set(re.findall(r"[123]", m.group(1) or m.group(2) or "")))


def _regions_for_range(blob: str, start: int, end: int) -> list[str]:
    """ITU region(s) a prose range belongs to.

    First a region right after the range ("7.175-7.200 MHz in Regions 1 and 3"),
    stopping at the next range or clause end. Otherwise the last region named
    earlier in the same clause ("in Region 2, the 40 m privileges are A and B"),
    unless that mention belongs to an earlier range.
    """
    after = blob[end:end + 48]
    for pat in (_RANGE, _CLAUSE_END):
        cut = pat.search(after)
        if cut:
            after = after[:cut.start()]
    lead = re.match(r"\s*(?:ghz|mhz|khz|hz)?\s*(?:\(|\bin\b|\bfor\b)?\s*", after, re.I)
    m = _REGIONS_PAT.match(after, lead.end() if lead else 0)
    if m:
        return _region_list(m)
    clause_start = 0
    for c in _CLAUSE_END.finditer(blob, 0, start):
        clause_start = c.end()
    clause = blob[clause_start:start]
    last = None
    for rm in _REGIONS_PAT.finditer(clause):
        last = rm
    if not last:
        return []
    # A mention directly after an earlier range belongs to that range.
    prev = None
    for pm in _RANGE.finditer(clause[: last.start()]):
        prev = pm
    if prev and re.fullmatch(r"\s*(?:ghz|mhz|khz|hz)?\s*(?:\(|in|for)?\s*(?:itu\s+)?",
                             clause[prev.end(): last.start()], re.I):
        return []
    return _region_list(last)


def _class_key(label: str) -> str | None:
    return _CLASS_KEY.get((label or "").lower().strip())


def _last_match_before(text: str, pos: int, pat: re.Pattern, max_dist: int) -> re.Match | None:
    last = None
    start = max(0, pos - max_dist)
    for m in pat.finditer(text[start:pos]):
        last = m
    return last


def _immediate_after(text: str, end: int, pat: re.Pattern, max_dist: int = 48) -> re.Match | None:
    window = text[end:end + max_dist]
    # Do not walk into the next numeric range.
    cut = _RANGE.search(window)
    if cut:
        window = window[:cut.start()]
    return pat.search(window)





def _band_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return re.sub(r"\s+", "", a.lower()) == re.sub(r"\s+", "", b.lower())


def _extract_table_allocations(official: str) -> list[dict]:
    """Band/region/class cells from official pipe tables, including empty '—' cells."""
    rows = []
    current_class = None
    pending_band = None
    last_unit = ""
    for raw in (official or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        cls_m = _CLASS_PAT.search(line)
        if cls_m and re.search(r"\b(class|operator license|control operator)\b", line, re.I):
            current_class = _class_key(cls_m.group(0))
            pending_band = None
        units = re.findall(r"\b(GHz|MHz|kHz|Hz)\b", line, re.I)
        if units and (
            re.search(r"wavelength band|\b(LF|MF|HF|VHF|UHF|SHF)\b", line, re.I)
            or re.match(r"^(LF|MF|HF|VHF|UHF|SHF)\s*\|", line, re.I)
            or (not re.search(r"\d-\d", line) and "|" in line)
        ):
            last_unit = units[0]
        if "|" not in line:
            continue
        if re.search(r"wavelength band|itu region|sharing requirements", line, re.I):
            continue
        if re.match(r"^(LF|MF|HF|VHF|UHF|SHF)\s*\|", line, re.I):
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 4:
            continue
        band = cells[0]
        if re.match(r"^do\.?$", band, re.I) and pending_band:
            band = pending_band
        elif re.search(r"\b\d", band):
            pending_band = band
        else:
            continue
        data = cells[1:]
        if data and re.match(r"^\(?[a-z0-9,.\s]+\)?\.?$", data[-1], re.I) and not re.search(r"\d-\d", data[-1]):
            if not re.search(r"\d", data[-1]) or re.match(r"^\([a-z0-9,.\s]+\)$", data[-1], re.I):
                data = data[:-1]
        regions = data[:3]
        while len(regions) < 3:
            regions.append("")
        for idx, cell in enumerate(regions[:3], start=1):
            if not cell or cell in {"—", "-", "–", ""}:
                rows.append({
                    "license_class": current_class,
                    "band": band,
                    "region": str(idx),
                    "empty": True,
                    "lo": None,
                    "hi": None,
                    "unit": last_unit.lower() if last_unit else "",
                })
                continue
            rm = _RANGE.search(cell)
            if not rm:
                continue
            unit = rm.group("unit") or last_unit
            lo, hi = float(rm.group("lo")), float(rm.group("hi"))
            rows.append({
                "license_class": current_class,
                "band": band,
                "region": str(idx),
                "empty": False,
                "lo": _si(lo, unit or None),
                "hi": _si(hi, unit or None),
                "unit": (unit or "raw").lower(),
                "raw_lo": lo,
                "raw_hi": hi,
            })
    return rows


def _extract_prose_allocations(text: str) -> list[dict]:
    """Ranges in prose, with the nearest class / band / region (not a later heading)."""
    found = []
    blob = text or ""
    for m in _RANGE.finditer(blob):
        lo, hi = float(m.group("lo")), float(m.group("hi"))
        if lo >= hi:
            continue
        start, end = m.start(), m.end()
        # Skip arithmetic "14.225 − 14.175 =" difference lines (lo>hi already skipped)
        around_l = blob[max(0, start - 12): start].lower()
        if re.search(r"(difference|wider|minus|equals|=)\s*$", around_l):
            continue
        unit = m.group("unit") or _nearby_freq_unit(blob, start)
        cls_m = _last_match_before(blob, start, _CLASS_PAT, 400)
        cls = _class_key(cls_m.group(0)) if cls_m else None
        # Immediate "(80 m)" or "(Region 2)" after the range is more specific
        # than a shared "75/80 m" heading.
        # Only a parenthetical "(80 m)" belongs to this range. A following
        # heading ("mhz; 75 m 3.600-3.800") is the next row, not this one.
        after_win = blob[end:end + 40]
        cut = _RANGE.search(after_win)
        if cut:
            after_win = after_win[:cut.start()]
        band_paren = re.search(
            r"^\s*(?:ghz|mhz|khz|hz)?\s*\(\s*(\d+(?:\.\d+)?)\s*(m|cm|mm)\s*\)",
            after_win,
            re.I,
        )
        group_after = _immediate_after(blob, end, _BAND_GROUP_PAT, 40)
        band = None
        band_ambiguous = False
        if band_paren:
            band = f"{band_paren.group(1)} {band_paren.group(2).lower()}"
        elif group_after:
            band_ambiguous = True
            band = f"{group_after.group(1)}/{group_after.group(2)} m"
        else:
            # Heading / group before this range, but not a parenthetical that
            # belongs to a previous range (e.g. "3.525-3.600 MHz (80 m) plus ...").
            paren_starts = set()
            for rm in _RANGE.finditer(blob[:start]):
                im = _immediate_after(blob, rm.end(), _BAND_PAT, 40)
                if im:
                    paren_starts.add(rm.end() + im.start())
            events = []
            lookback = max(0, start - 400)
            chunk = blob[lookback:start]
            group_spans = []
            for gm in _BAND_GROUP_PAT.finditer(chunk):
                events.append((lookback + gm.start(), "group", gm))
                group_spans.append((lookback + gm.start(), lookback + gm.end()))
            for bm in _BAND_PAT.finditer(chunk):
                abs_start = lookback + bm.start()
                if abs_start in paren_starts:
                    continue
                if any(s <= abs_start < e for s, e in group_spans):
                    continue  # "80 m" inside "75/80 m"
                events.append((abs_start, "band", bm))
            if events:
                events.sort()
                _, kind, ev = events[-1]
                if kind == "group":
                    band_ambiguous = True
                    band = f"{ev.group(1)}/{ev.group(2)} m"
                else:
                    band = f"{ev.group(1)} {ev.group(2).lower()}"
        regions = _regions_for_range(blob, start, end)
        region = regions[0] if len(regions) == 1 else None
        found.append({
            "license_class": cls,
            "band": band,
            "band_ambiguous": band_ambiguous,
            "region": region,
            "regions": regions,
            "lo": _si(lo, unit or None),
            "hi": _si(hi, unit or None),
            "unit": (unit or "raw").lower(),
            "raw_lo": lo,
            "raw_hi": hi,
            "span": (start, end),
        })
    return found


def _comparable_pair(ans: dict, off: dict) -> tuple[float, float, float, float] | None:
    if ans.get("lo") is None or off.get("lo") is None:
        return None
    a_lo, a_hi, o_lo, o_hi = ans["lo"], ans["hi"], off["lo"], off["hi"]
    if _close_pair(a_lo, a_hi, o_lo, o_hi):
        return a_lo, a_hi, o_lo, o_hi
    for scale in (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
        if _close_pair(a_lo, a_hi, o_lo * scale, o_hi * scale):
            return a_lo, a_hi, o_lo * scale, o_hi * scale
        if _close_pair(a_lo * scale, a_hi * scale, o_lo, o_hi):
            return a_lo * scale, a_hi * scale, o_lo, o_hi
    if "raw_lo" in ans and "raw_lo" in off and _close_pair(ans["raw_lo"], ans["raw_hi"], off["raw_lo"], off["raw_hi"]):
        return ans["raw_lo"], ans["raw_hi"], off["raw_lo"], off["raw_hi"]
    return a_lo, a_hi, o_lo, o_hi


def _alloc_range_equal(ans: dict, off: dict) -> bool:
    if off.get("empty"):
        return False
    pair = _comparable_pair(ans, off)
    if not pair:
        return False
    a_lo, a_hi, o_lo, o_hi = pair
    return _close_pair(a_lo, a_hi, o_lo, o_hi)


def _same_neighborhood(ans: dict, off: dict) -> bool:
    """True if the claimed range is the same allocation neighborhood as an official cell.

    Overlap counts, as does a small gap (adjacent segments of one amateur band,
    e.g. 14.025-14.150 and 14.175-14.350). A 100 kHz gap (80 m vs 75 m) does not.
    """
    if off.get("empty"):
        return False
    pair = _comparable_pair(ans, off)
    if not pair:
        return False
    a_lo, a_hi, o_lo, o_hi = pair
    # Overlap (or touch within 1 Hz). Adjacent split segments of one amateur
    # band (14.025-14.150 vs 14.175-14.350) must not bind to each other.
    eps = 1.0 if max(a_hi, o_hi) > 1e4 else 1e-6
    return min(a_hi, o_hi) >= max(a_lo, o_lo) - eps


def _empty_cell_neighborhood(empty: dict, official_allocs: list[dict], ans: dict) -> bool:
    """Use sibling (same class+band, other regions) ranges to place an empty official cell."""
    sibs = [
        o for o in official_allocs
        if not o.get("empty")
        and o.get("license_class") == empty.get("license_class")
        and _band_eq(o.get("band"), empty.get("band"))
    ]
    return any(_same_neighborhood(ans, s) for s in sibs)


def _bind_official_cells(ans: dict, official_allocs: list[dict]) -> list[dict]:
    """Bind a claimed range to official cells of the same class/region/band neighborhood.

    A number that merely appears somewhere else in the table is not a bind.
    """
    cands = list(official_allocs)
    if ans.get("license_class"):
        exact = [o for o in cands if o.get("license_class") == ans["license_class"]]
        if exact:
            cands = exact
        else:
            return []
    if ans.get("region"):
        cands = [o for o in cands if o.get("region") == ans["region"]]
    if ans.get("band") and not ans.get("band_ambiguous"):
        exact_b = [o for o in cands if _band_eq(o.get("band"), ans.get("band"))]
        if exact_b:
            cands = exact_b
    near = []
    for o in cands:
        if o.get("empty"):
            if _empty_cell_neighborhood(o, official_allocs, ans):
                near.append(o)
        elif _same_neighborhood(ans, o):
            near.append(o)
    return near



# ---------------------------------------------------------------------------
# Language lexicons (modal polarity, quantifiers, exceptions)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lexicon:
    """Small per-language lexicon.

    Deontic polarities: ``opt`` (not required / need not / 无须), ``pro``
    (prohibited), ``oblig`` (must / shall / 应当), ``perm`` (may / 可以).
    Patterns are applied in that order and each match masks its span, so
    "is not required to" is never also read as "required to".
    """

    optional: re.Pattern
    prohibit: re.Pattern
    oblige: re.Pattern
    permit: re.Pattern
    quantifier: re.Pattern  # restrictive / universal words: only, all, 仅, 所有
    exception: re.Pattern   # except, unless, 除...外, 但
    skip_after_modal: frozenset


EN = Lexicon(
    optional=re.compile(
        r"\b(?:is|are|be|being)\s+not\s+required(?:\s+to)?\b|\bnot\s+required(?:\s+to)?\b|"
        r"\bneed\s+not\b|\bneedn't\b|\bdo(?:es)?\s+not\s+(?:need|have)\s+to\b|"
        r"\b(?:is|are)\s+not\s+(?:necessary|mandatory|obligatory)\b|\b(?:is|are)\s+optional\b|"
        r"\bnot\s+obligated\s+to\b",
        re.I,
    ),
    prohibit=re.compile(
        r"\b(?:may|must|shall|can|will|should)\s+not\b|\bcannot\b|\bcan't\b|"
        r"\b(?:must|shall)\s+never\b|\bnor\s+(?:may|shall|must)\b|"
        r"\bno\s+(?:[^\s,;.]+\s+){0,10}?(?:may|shall|must|can)\b|"
        r"\b(?:is|are|be|being)\s+not\s+(?:permitted|allowed|authorized)\b|"
        r"\bnot\s+(?:permitted|allowed|authorized)\b|"
        r"\bprohibit(?:s|ed)?\b|\bforbid(?:s|den)?\b",
        re.I,
    ),
    oblige=re.compile(
        r"\b(?:must|shall)\b|\b(?:is|are|be)\s+required\b|\brequired\s+to\b|"
        r"\brequires?\s+that\b|\b(?:has|have)\s+to\b|\bis\s+obligated\s+to\b|"
        r"\b(?:is|are)\s+(?:mandatory|obligatory)\b",
        re.I,
    ),
    permit=re.compile(
        r"\bmay\b|\bcan\b|\b(?:is|are|be)\s+(?:permitted|allowed|authorized)\b|"
        r"\b(?:permits|allows|authorizes)\b",
        re.I,
    ),
    quantifier=re.compile(r"\b(only|solely|exclusively|all|every)\b", re.I),
    exception=re.compile(r"\b(except|unless|other than|provided that|but only)\b", re.I),
    skip_after_modal=frozenset(
        {"be", "been", "not", "also", "only", "then", "still", "never", "either",
         "both", "further", "otherwise", "have", "the", "a", "an", "to", "its",
         "their", "his", "her", "any", "each", "is", "are"}
    ),
)

ZH = Lexicon(
    optional=re.compile(r"无须|无需|毋须|不必|不需要|不需|不用|不要求|非必须"),
    prohibit=re.compile(r"不得|禁止|不准|严禁|不应当|不应|不可以|不可|不能|不允许|不许"),
    oblige=re.compile(r"应当|必须|(?<![相供对适反答])应(?![用答])|须|需要"),
    # 只能 / 仅能 / 仅可: exclusively permitted (also caught as a quantifier).
    permit=re.compile(r"只能|仅能|仅可|只可|只准|可以|允许|准许|有权|(?<![许认])可(?![能靠见])"),
    quantifier=re.compile(r"仅限|仅|只能|只|唯一|所有|全部|一律"),
    exception=re.compile(r"除[^，。；]{0,30}外|但是|但|除非"),
    skip_after_modal=frozenset(),
)

_CJK = re.compile(r"[\u4e00-\u9fff]")


def _lexicon_for(text: str) -> Lexicon:
    cjk = len(_CJK.findall(text or ""))
    return ZH if cjk >= 4 and cjk * 3 >= len(re.sub(r"\s+", "", text or "")) else EN


# Generic English function words. No domain words, no per-item lists.
_FUNC = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "that", "this",
    "with", "from", "by", "as", "is", "are", "be", "been", "being", "was", "were",
    "it", "its", "at", "if", "not", "no", "than", "then", "these", "those", "such",
    "which", "who", "whom", "whose", "when", "where", "what", "there", "their",
    "they", "them", "his", "her", "he", "she", "has", "have", "had", "will",
    "would", "should", "could", "do", "does", "did", "any", "each", "other",
    "into", "under", "over", "also", "only", "all", "every", "per", "but", "nor",
    "may", "must", "shall", "can", "cannot", "required", "requires", "require",
    "permitted", "prohibited", "allowed", "forbidden", "never", "both", "either",
    "solely", "exclusively", "section", "paragraph", "part", "rule", "rules",
    "cfr", "about", "after", "before", "during", "within", "without", "between",
}

_ZH_MODAL_CHARS = set("不得禁止准严应当必须需要可以允许有权许能无毋只仅")


def content_tokens(text: str) -> set[str]:
    """Stemmed content words (English) plus CJK bigrams without modal characters.

    Numbers are excluded on purpose: a changed number must not break alignment.
    """
    t = (text or "").lower()
    out = {_stem_token(w) for w in re.findall(r"[a-z][a-z'-]{2,}", t) if w not in _FUNC}
    for run in re.findall(r"[\u4e00-\u9fff]+", t):
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if not (set(bg) & _ZH_MODAL_CHARS):
                out.add(bg)
    return out


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;!?])\s+|\n+|(?<=[。；！？])", text or "")
    return [p.strip() for p in parts if p and p.strip()]


# ---------------------------------------------------------------------------
# Quantities (numbers bound to a unit / kind)
# ---------------------------------------------------------------------------

_EN_UNITS = [
    # (regex, kind, SI scale, canonical unit)
    (r"words?\s+per\s+minute|wpm", "wpm", 1.0, "wpm"),
    (r"years?\s+(?:old|of\s+age)", "age", 1.0, "year-old"),
    (r"seconds?|secs?", "time", 1.0, "second"),
    (r"minutes?|mins?", "time", 60.0, "minute"),
    (r"hours?|hrs?", "time", 3600.0, "hour"),
    (r"days?", "time", 86400.0, "day"),
    (r"weeks?", "time", 604800.0, "week"),
    (r"months?", "time", 2629800.0, "month"),
    (r"years?", "time", 31557600.0, "year"),
    (r"times", "times", 1.0, "times"),
    (r"kilowatts?|kw", "P", 1e3, "kw"),
    (r"milliwatts?|mw", "P", 1e-3, "mw"),
    (r"watts?|w", "P", 1.0, "w"),
    (r"ghz", "f", 1e9, "ghz"), (r"mhz", "f", 1e6, "mhz"), (r"khz", "f", 1e3, "khz"), (r"hz", "f", 1.0, "hz"),
    (r"kilometers?|kilometres?|km", "len", 1e3, "km"),
    (r"meters?|metres?|m", "len", 1.0, "m"),
    (r"cm", "len", 1e-2, "cm"), (r"mm", "len", 1e-3, "mm"),
    (r"feet|foot|ft", "len", 0.3048, "ft"), (r"miles?", "len", 1609.344, "mile"),
    (r"percent|%", "pct", 1.0, "pct"),
    (r"dbw|dbm|dbi|dbd|db", "dB", 1.0, "db"),
    (r"bauds?", "baud", 1.0, "baud"),
]
_EN_UNIT_RE = re.compile(
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:-\s*)?(?P<unit>"
    + "|".join(f"(?:{u[0]})" for u in _EN_UNITS)
    + r")(?![a-z])",
    re.I,
)
_EN_NOUN_RE = re.compile(r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s+(?P<noun>[a-z][a-z-]{2,})", re.I)

_ZH_UNITS = [
    ("周岁", "age", 1.0), ("岁", "age", 1.0),
    ("小时", "time", 3600.0), ("分钟", "time", 60.0), ("秒钟", "time", 1.0), ("秒", "time", 1.0),
    ("天", "time", 86400.0), ("日", "time", 86400.0), ("周", "time", 604800.0),
    ("星期", "time", 604800.0), ("个月", "time", 2629800.0), ("年", "time", 31557600.0),
    ("千瓦", "P", 1e3), ("毫瓦", "P", 1e-3), ("瓦特", "P", 1.0), ("瓦", "P", 1.0),
    ("吉赫兹", "f", 1e9), ("兆赫兹", "f", 1e6), ("千赫兹", "f", 1e3),
    ("吉赫", "f", 1e9), ("兆赫", "f", 1e6), ("千赫", "f", 1e3), ("赫兹", "f", 1.0),
    ("公里", "len", 1e3), ("千米", "len", 1e3), ("米", "len", 1.0),
    ("次", "times", 1.0), ("名", "n:人", 1.0), ("人", "n:人", 1.0),
]
_ZH_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_NUM = r"[零〇一二两三四五六七八九十百千万]+"
_ZH_UNIT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|" + _ZH_NUM + r")\s*(?P<unit>"
    + "|".join(re.escape(u) for u, _, _ in _ZH_UNITS)
    + r"|GHz|MHz|kHz|Hz|kW|W|km)",
)


def zh_number(s: str) -> float | None:
    """Parse 十, 二十, 一百二十, 两千 style numerals (up to 万)."""
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    total, section, digit = 0, 0, None
    for ch in s:
        if ch in _ZH_DIGIT:
            digit = _ZH_DIGIT[ch]
        elif ch in "十百千":
            mult = {"十": 10, "百": 100, "千": 1000}[ch]
            section += (digit if digit is not None else 1) * mult
            digit = None
        elif ch == "万":
            total += (section + (digit or 0)) * 10000
            section, digit = 0, None
        else:
            return None
    return float(total + section + (digit or 0))


@dataclass
class Quantity:
    value: float   # SI-scaled value
    kind: str      # time, P, f, len, age, times, wpm, pct, dB, baud, n:<noun>
    raw: str
    start: int
    unit: str = ""  # canonical unit as written (hour, minute, w, kw, 小时, ...)
    bound: str | None = None  # le / lt / ge / gt as written ("at least", "exceeding", 不超过 ...)
    absorbed: bool = False    # the bound phrase itself carries the negation ("must not exceed")
    clause_prohibits: bool = False  # its clause carries a prohibition ("No station may ... exceeding")
    end: int = 0


def _mask(text: str, pattern: str, flags: int = re.I) -> str:
    return re.sub(pattern, lambda m: " " * len(m.group(0)), text, flags=flags)


# Bound (direction) words bound to the quantity that follows / precedes them.
# (regex, direction, negation absorbed). Longest phrases first.
_EN_BOUND_BEFORE = [
    (r"not\s+to\s+exceed|(?:must|shall|may|will|can|does|do|should)\s+not\s+exceed|cannot\s+exceed|"
     r"not\s+exceed(?:ing)?|no\s+more\s+than|not\s+more\s+than|no\s+greater\s+than|"
     r"not\s+greater\s+than|no\s+longer\s+than|not\s+longer\s+than|no\s+older\s+than|"
     r"not\s+(?:above|over)", "le", True),
    (r"no\s+less\s+than|not\s+less\s+than|no\s+fewer\s+than|not\s+fewer\s+than|"
     r"no\s+younger\s+than|not\s+younger\s+than|not\s+(?:below|under)|no\s+shorter\s+than", "ge", True),
    (r"at\s+most|up\s+to|maximum(?:\s+of)?|limited\s+to|a\s+max(?:imum)?\s+of", "le", False),
    (r"at\s+least|minimum(?:\s+of)?|a\s+min(?:imum)?\s+of", "ge", False),
    (r"exceed(?:s|ing)?|more\s+than|greater\s+than|longer\s+than|older\s+than|above|over", "gt", False),
    (r"below|less\s+than|fewer\s+than|shorter\s+than|younger\s+than|under", "lt", False),
]
_EN_BOUND_AFTER = [
    # "every 10 minutes or more often" = interval <= 10 min (round 7)
    (r"or\s+more\s+(?:often|frequently)", "le"),
    (r"or\s+less\s+(?:often|frequently)", "ge"),
    (r"or\s+(?:more|older|greater|longer|over|above)", "ge"),
    (r"or\s+(?:less|fewer|younger|shorter|under|below)", "le"),
]
_ZH_BOUND_BEFORE = [
    (r"不得超过|不应超过|不能超过|不可超过|不超过|不大于|不高于|不多于|不长于", "le", True),
    (r"不得低于|不应低于|不能低于|不低于|不少于|不小于|不短于", "ge", True),
    (r"低于|少于|小于|短于|未满|不满|不足", "lt", False),
    (r"至多|最多|最高|最长", "le", False),
    (r"至少|最少|最低|最短|年满|满", "ge", False),
    (r"超过|高于|大于|多于|长于", "gt", False),
]
_ZH_BOUND_AFTER = [(r"以上|及以上", "ge"), (r"以下|以内|之内|及以下", "le")]
_EN_BOUND_RE = [(re.compile(rf"\b(?:{p})\s*$", re.I), d, a) for p, d, a in _EN_BOUND_BEFORE]
_ZH_BOUND_RE = [(re.compile(rf"(?:{p})$"), d, a) for p, d, a in _ZH_BOUND_BEFORE]


_INVERT = {"ge": "le", "le": "ge", "gt": "lt", "lt": "gt"}


def _bound_for(t: str, start: int, end: int) -> tuple[str | None, bool]:
    """Direction word attached to the quantity at t[start:end]."""
    after = t[end:end + 16]
    for pat, d in _EN_BOUND_AFTER:
        if re.match(rf"\s*,?\s*(?:{pat})\b", after, re.I):
            return d, False
    for pat, d in _ZH_BOUND_AFTER:
        if re.match(rf"\s*(?:{pat})", after):
            return d, False
    before = t[max(0, start - 40):start]
    before = re.split(r"[,;:.，；：。]|\d", before)[-1]  # same clause, no earlier number
    # Allow a few filler words between the bound and the number
    # ("at least every 10", "至少由3名", "exceeding a total of 1").
    en_fill = re.compile(r"(?:\s+(?:a|an|the|every|each|total|of|time|period|of\s+a|for|by|team|power)\b)*\s*$", re.I)
    trimmed = en_fill.sub("", before)
    # "at least every 10 minutes" bounds how often (interval <= 10 min), the
    # same as "at intervals not exceeding 10 minutes": a bound word followed by
    # every / each is about frequency, so the interval direction inverts.
    per = bool(re.search(r"\b(?:every|each)\b", before[len(trimmed):], re.I))
    for rx, d, a in _EN_BOUND_RE:
        if rx.search(trimmed):
            return (_INVERT[d] if per else d), a
    zh = re.sub(r"\s+", "", before)[-8:]
    for k in range(len(zh) + 1):
        seg = zh[: len(zh) - k]  # drop up to 8 trailing filler chars (由, 每次, 的 ...)
        if k > 5:
            break
        for rx, d, a in _ZH_BOUND_RE:
            if rx.search(seg):
                return d, a
    return None, False


def extract_quantities(text: str) -> list[Quantity]:
    """Numbers with a unit or counted noun. Ranges, citations and list markers are skipped."""
    t = _normalize_words(text or "")
    # once / twice / thrice are counts of times.
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s+([a-z]+)\s+and\s+a\s+half\b",
               lambda m: f"{float(m.group(1)) + 0.5:g} {m.group(2)}", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s+and\s+a\s+half\s+([a-z]+)",
               lambda m: f"{float(m.group(1)) + 0.5:g} {m.group(2)}", t)
    # Bare ages: "younger than 21", "21 or older" -> years (round 7).
    t = re.sub(r"\b(younger|older)\s+than\s+(\d+)\b(?!\s*(?:years?|yrs?)\b)", r"\1 than \2 years old", t)
    t = re.sub(r"\b(\d+)\s+or\s+(older|younger)\b", r"\1 years old or \2", t)
    t = re.sub(r"\byears?\s+or\s+older\b", "years old or older", t)
    t = re.sub(r"\btwice\b", "2 times", t)
    t = re.sub(r"\bthrice\b", "3 times", t)
    t = re.sub(r"\bonce\s+(?=(?:a|an|per|every|each|in)\b)", "1 times ", t)
    # Mask what is not a quantity: citations, ranges (handled by allocations),
    # list markers, dates, decimals that are section numbers.
    t = _mask(t, r"(?:§\s*|47\s*cfr\s+)?\b\d+\.\d+(?:\([a-z0-9]+\))+")
    t = _mask(t, r"§\s*\d+(?:\.\d+)?[a-z]?")
    t = _mask(t, r"\b97\.\d+[a-z]?\b(?!\s*(?:ghz|mhz|khz|hz)\b)")
    t = _mask(t, r"\d+(?:\.\d+)?\s*[-–—~至到]\s*\d+(?:\.\d+)?")
    t = _mask(t, r"\(\s*\d+\s*\)")
    t = _mask(t, r"\b(?:19|20)\d{2}\b(?!\s*(?:w|watts?|hz|khz|mhz|m)\b)")
    out: list[Quantity] = []
    taken: list[tuple[int, int]] = []
    for m in _EN_UNIT_RE.finditer(t):
        unit = m.group("unit").lower()
        for pat, kind, scale, canon in _EN_UNITS:
            if re.fullmatch(pat, unit, re.I):
                break
        num = float(m.group("num").replace(",", ""))
        out.append(Quantity(num * scale, kind, m.group(0).strip(), m.start(), canon))
        taken.append((m.start(), m.end()))
    for m in _ZH_UNIT_RE.finditer(t):
        if any(s <= m.start() < e for s, e in taken):
            continue
        num = zh_number(m.group("num"))
        if num is None:
            continue
        unit = m.group("unit")
        kind, scale, canon = "num", 1.0, unit.lower()
        for u, k, sc in _ZH_UNITS:
            if u == unit:
                kind, scale = k, sc
                break
        else:
            for pat, k, sc, cn in _EN_UNITS:
                if re.fullmatch(pat, unit, re.I):
                    kind, scale, canon = k, sc, cn
                    break
        out.append(Quantity(num * scale, kind, m.group(0), m.start(), canon))
        taken.append((m.start(), m.end()))
    for m in _EN_NOUN_RE.finditer(t):
        if any(s <= m.start() < e for s, e in taken):
            continue
        noun = m.group("noun").lower()
        if noun in _FUNC:
            continue
        num = float(m.group("num").replace(",", ""))
        stem = _stem_token(noun)
        out.append(Quantity(num, "n:" + stem, m.group(0), m.start(), stem))
    for q in out:
        q.end = q.start + len(q.raw)
        q.bound, q.absorbed = _bound_for(t, q.start, q.end)
        # Clause = text between ; : and Chinese ，；：。 — English commas also
        # separate list items ("on 5332, 5348, ... 5405 MHz ... exceeding"),
        # so they do not end the scope of "No station may".
        c0 = max([t.rfind(c, 0, q.start) for c in ";:，；：。"] + [-1]) + 1
        c1 = min([i for i in (t.find(c, q.end) for c in ";:，；：。") if i >= 0] + [len(t)])
        clause = t[c0:c1]
        q.clause_prohibits = any(m.polarity == "pro" for m in modal_clauses(clause))
    out.sort(key=lambda q: q.start)
    return out


def _qty_equal(a: float, b: float) -> bool:
    return abs(a - b) <= 0.005 * max(abs(a), abs(b), 1e-12)


_TYPED_KINDS = {"time", "P", "age", "times", "wpm", "pct", "dB", "baud"}


# ---------------------------------------------------------------------------
# Sentence alignment
# ---------------------------------------------------------------------------

@dataclass
class Sent:
    text: str
    tokens: set
    quantities: list


_ARITH = re.compile(r"[=×÷≈*]|\d\s*[-−–]\s*\d+(?:\.\d+)?\s*=|\bi\.e\.|\bequals?\b|\bapproximately\b|\d\s*/\s*\d")


_HYPOTHETICAL = re.compile(r"\bfor example\b|\be\.g\.|\bsuppose\b|\bassum(?:e|ing)\b|\bhypothetical|例如|假设|比如")
_CONDITIONAL = re.compile(r"\bif\b|如果")


def strip_arithmetic(sentence: str) -> str:
    """Drop worked-arithmetic clauses ("10 × 60 = 600 seconds") from a claimed sentence.

    Explanations convert units and show sums; those derived numbers are not
    claims about the rule and are checked by Python recomputation elsewhere.
    """
    if _HYPOTHETICAL.search(sentence or ""):
        return ""
    parts = re.split(r"(,(?!\d{3}\b)|[;(){}\[\]，；（）])", sentence or "")  # keep 8,760 whole
    return "".join(p for p in parts if not (_ARITH.search(p) or _CONDITIONAL.search(p)))


def _sent_rows(text: str, *, claimed: bool = False) -> list[Sent]:
    rows = []
    for s in split_sentences(text):
        if "|" in s:
            continue  # table rows are handled by allocation binding
        q_text = strip_arithmetic(s) if claimed else s
        rows.append(Sent(s, content_tokens(s), extract_quantities(q_text)))
    return rows


def _align(claim: Sent, official: list[Sent]) -> tuple[Sent | None, int, float]:
    best, best_shared, best_j = None, 0, 0.0
    for o in official:
        shared = len(claim.tokens & o.tokens)
        if not shared:
            continue
        j = shared / max(1, len(claim.tokens | o.tokens))
        if shared > best_shared or (shared == best_shared and j > best_j):
            best, best_shared, best_j = o, shared, j
    return best, best_shared, best_j


def _aligned(claim: Sent, shared: int) -> bool:
    """The claimed sentence is mostly drawn from one official sentence."""
    n = max(1, len(claim.tokens))
    return shared >= 3 and shared / n >= 0.5


# ---------------------------------------------------------------------------
# Generic checks
# ---------------------------------------------------------------------------

# Quantity kinds checked one by one. Frequencies and band lengths are checked
# by check_allocations (rows of the band tables), not here.
_NUMBER_KINDS = {"time", "P", "age", "times", "wpm", "pct", "dB", "baud", "len"}


def _checked_kind(kind: str) -> bool:
    return kind in _NUMBER_KINDS or kind.startswith("n:")


_FLIP = {"gt": "le", "ge": "lt", "lt": "ge", "le": "gt"}


def effective_bound(q: Quantity, sent: Sent) -> str | None:
    """Direction a quantity is allowed in: "No station may transmit ... exceeding 1.5 kW"
    allows <= 1.5 kW (le). A negation inside the bound phrase ("must not exceed")
    is already part of the direction and is not applied twice."""
    if q.bound is None:
        return None
    if q.clause_prohibits and not q.absorbed:
        return _FLIP[q.bound]
    return q.bound


def _family(bound: str | None) -> str | None:
    return None if bound is None else ("upper" if bound in {"le", "lt"} else "lower")


def _bound_reversed(q: Quantity, cs: Sent, matches: list[tuple[Quantity, Sent]]) -> Quantity | None:
    """An official quantity with the same value whose limit points the other way,
    when no same-value official quantity agrees with the claimed direction."""
    qf = _family(effective_bound(q, cs))
    if qf is None or not matches:
        return None
    fams = [(_family(effective_bound(p, o)), p) for p, o in matches]
    if any(f is None or f == qf for f, _ in fams):
        return None
    return fams[0][1]


def check_numbers(official: str, claimed: str) -> list[str]:
    """Each claimed quantity must match the official quantity of the same kind
    in the official sentence it is drawn from, value and limit direction
    (Bug 1 round 5; bound direction round 5b).

    * aligned sentence (claim mostly copies one official sentence): a quantity
      of a kind stated there must equal one of those values (same unit first,
      unit-converted for typed kinds), unless the same value is in another
      related official sentence;
    * paraphrase: a duration / power / age / count-of-times quantity must exist
      in the official text if an official sentence about the same subject
      (>= 2 shared content tokens) states that kind and unit;
    * when the value matches, its limit direction (at least / at most /
      exceeding / below / 不超过 / 年满 / 未满 ...) must not point the other way.
    """
    reasons: list[str] = []
    off_rows = _sent_rows(official)
    for cs in _sent_rows(claimed, claimed=True):
        qs = [q for q in cs.quantities if _checked_kind(q.kind)]
        if not qs:
            continue
        best, shared, _ = _align(cs, off_rows)
        partners = [o for o in off_rows if len(cs.tokens & o.tokens) >= 2]
        related = [o for o in off_rows if cs.tokens & o.tokens]
        aligned = best is not None and _aligned(cs, shared)
        for q in qs:
            def same(p: Quantity) -> bool:
                return p.kind == q.kind and _qty_equal(q.value, p.value)

            if aligned:
                peers = [p for p in best.quantities if p.kind == q.kind and p.unit == q.unit] or (
                    [p for p in best.quantities if p.kind == q.kind] if q.kind in _TYPED_KINDS else [])
                if peers:
                    matches = [(p, best) for p in best.quantities if same(p)]
                    if not matches:
                        # Same value in another official sentence on a shared term
                        # ("35 questions" in the element list vs the pass-mark sentence).
                        matches = [(p, o) for o in related for p in o.quantities if same(p)]
                    if matches:
                        rev = _bound_reversed(q, cs, matches)
                        if rev is not None:
                            reasons.append(
                                f"limit direction reversed: '{q.raw}' ({effective_bound(q, cs)}) vs "
                                f"official '{rev.raw}' ({effective_bound(rev, matches[0][1])})"
                            )
                        continue
                    reasons.append(
                        f"number contradicts official text: '{q.raw}' vs official "
                        f"'{peers[0].raw}' in the same sentence"
                    )
                    continue
            matches = [(p, o) for o in partners for p in o.quantities if same(p)]
            if matches:
                rev = _bound_reversed(q, cs, matches)
                if rev is not None:
                    reasons.append(
                        f"limit direction reversed: '{q.raw}' ({effective_bound(q, cs)}) vs "
                        f"official '{rev.raw}' ({effective_bound(rev, matches[0][1])})"
                    )
                continue
            if q.kind not in _TYPED_KINDS:
                continue
            subj = [o for o in partners
                    if any(p.kind == q.kind and p.unit == q.unit for p in o.quantities)]
            if not subj or any(same(p) for o in off_rows for p in o.quantities):
                continue
            peer = next(p for p in subj[0].quantities if p.kind == q.kind and p.unit == q.unit)
            reasons.append(
                f"number contradicts official text: '{q.raw}' vs official '{peer.raw}' "
                "for the same subject"
            )
    return reasons


# Antonym pairs for limits stated without a number ("must use the minimum power").
_ANTONYMS = [
    ("minimum", "maximum"), ("minimal", "maximal"), ("lowest", "highest"),
    ("smallest", "largest"), ("least", "most"),
    ("最小", "最大"), ("最低", "最高"), ("至少", "至多"), ("最少", "最多"), ("以上", "以下"),
]


def _has_word(text: str, w: str) -> bool:
    if _CJK.search(w):
        return w in text
    return re.search(rf"\b{re.escape(w)}\b", text, re.I) is not None


def check_antonyms(official: str, claimed: str) -> list[str]:
    """minimum vs maximum (最小 vs 最大 ...) in a claim drawn from one official sentence."""
    reasons: list[str] = []
    off_rows = _sent_rows(official)
    for cs in _sent_rows(claimed):
        best, shared, _ = _align(cs, off_rows)
        if best is None or not _aligned(cs, shared):
            continue
        for a, b in _ANTONYMS:
            for x, y in ((a, b), (b, a)):
                if (_has_word(cs.text, x) and not _has_word(cs.text, y)
                        and _has_word(best.text, y) and not _has_word(best.text, x)):
                    reasons.append(f"limit word reversed: '{x}' vs official '{y}'")
    return reasons


@dataclass
class Modal:
    polarity: str            # opt / pro / oblig / perm
    predicate: str | None    # main verb the modal governs, if found
    keys: frozenset = frozenset()  # predicate match keys (EN: verb stem; ZH: bigram candidates)


def _verb_stem(word: str) -> str:
    """transmitting / transmitted / transmits -> transmit; operating -> operat."""
    w = _stem_token(word.lower())
    if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "ls":
        w = w[:-1]
    if len(w) > 5 and w.endswith("e"):
        w = w[:-1]
    return w


def _pred_match(a: Modal, b: Modal) -> bool:
    if not a.keys or not b.keys:
        return False
    if a.keys & b.keys:
        return True
    # English stems: "operat" vs "operate", "notif" vs "notify".
    return any(len(x) >= 4 and len(y) >= 4 and (x.startswith(y) or y.startswith(x))
               for x in a.keys for y in b.keys if x.isascii() and y.isascii())


# Chinese adverbials between a modal and its verb: 在十日内 / 于…前 / 自…起 / 按照…规定.
_ZH_ADVERBIAL = re.compile(
    r"^(?:(?:在|于|自|从|至)[^，。；、,;]{0,12}?(?:以内|之内|之前|之后|以前|以后|期间|内|前|后|时|起|止|中)"
    r"|(?:按照|依照|根据|依据|按|依)[^，。；、,;]{0,12}?(?:规定|要求|标准|程序|办法)"
    r"|(?:及时|立即|尽快|如实|依法|统一|另行|再|先|也|均|都|亦))+"
)
_ZH_PREP = set("向对与给由经把将同和跟替为")


def _zh_predicate(after: str) -> tuple[str | None, frozenset]:
    tail = re.split(r"[，。；、,;：:！？]", after.strip(), maxsplit=1)[0][:16]
    m = _ZH_ADVERBIAL.match(tail)
    if m:
        tail = tail[m.end():]
    cjk = re.match(r"[\u4e00-\u9fff]+", tail)
    if not cjk or len(cjk.group(0)) < 2:
        return None, frozenset()
    run = cjk.group(0)
    if run[0] in _ZH_PREP:
        # 向主管部门报告: the verb is somewhere after the object; compare by bigrams.
        grams = frozenset(run[i:i + 2] for i in range(1, len(run) - 1))
        return run[-2:], grams
    return run[:2], frozenset({run[:2]})


def _en_predicate(text: str, start: int, end: int, lex: Lexicon) -> str | None:
    phrase = text[start:end].strip()
    after = text[end:end + 80]
    # Passive / gerund forms: "is prohibited from transmitting", "permitted to transmit",
    # "not required to notify".
    pm = re.match(r"\s*(?:from|to)\s+([A-Za-z][A-Za-z'-]*)", after)
    if pm and re.search(r"(permit(?:s|ted)?|allow(?:s|ed)?|authoriz(?:es|ed)|prohibit(?:s|ed)?|"
                        r"forbid(?:s|den)?|required(?:\s+to)?|obligated\s+to|not\s+required)$", phrase, re.I):
        return _verb_stem(pm.group(1))
    if re.search(r"(permit(?:s|ted)|allow(?:s|ed)|authoriz(?:es|ed)|prohibit(?:s|ed)?|forbid(?:s|den)?|"
                 r"requires?\s+that|required|necessary|mandatory|obligatory|optional)$", phrase, re.I):
        return None  # nominal / passive form without a verb: compared at sentence level
    for w in re.findall(r"[A-Za-z][A-Za-z'-]*", after)[:4]:
        wl = w.lower()
        if wl in lex.skip_after_modal or (wl.endswith("ly") and len(wl) > 5 and not wl.endswith("ply")):
            continue
        return _verb_stem(wl)
    return None


def modal_clauses(sent: str, lex: Lexicon | None = None) -> list[Modal]:
    lex = lex or _lexicon_for(sent)
    text = sent or ""
    found: list[tuple[int, int, str]] = []
    masked = text
    for pol, pat in (("opt", lex.optional), ("pro", lex.prohibit), ("oblig", lex.oblige), ("perm", lex.permit)):
        for m in pat.finditer(masked):
            found.append((m.start(), m.end(), pol))
        masked = pat.sub(lambda m: " " * len(m.group(0)), masked)
    out = []
    for start, end, pol in sorted(found):
        if lex is ZH:
            pred, keys = _zh_predicate(text[end:end + 40])
        else:
            pred = _en_predicate(text, start, end, lex)
            keys = frozenset({pred}) if pred else frozenset()
        out.append(Modal(pol, pred, keys))
    return out


# Pairs of deontic polarities that contradict each other on the same predicate.
# may vs "need not" is compatible (both leave the act optional).
_CONTRA_PAIRS = [{"pro", "perm"}, {"perm", "oblig"}, {"pro", "oblig"}, {"oblig", "opt"}, {"pro", "opt"}]
# Without a shared predicate only these are compared sentence-wide.
_SENTENCE_PAIRS = [{"pro", "perm"}, {"oblig", "opt"}]


def check_polarity(official: str, claimed: str) -> list[str]:
    """may vs must, permitted vs prohibited, obligation vs prohibition, sentence-aligned."""
    reasons: list[str] = []
    off = []
    for s in split_sentences(official):
        if "|" in s:
            continue
        lex = _lexicon_for(s)
        off.append((Sent(s, content_tokens(s), []), modal_clauses(s, lex), bool(lex.exception.search(s))))
    claims = []
    for s in split_sentences(claimed):
        lex = _lexicon_for(s)
        claims.append((Sent(s, content_tokens(s), []), modal_clauses(s, lex), bool(lex.exception.search(s))))
    off_sents = [o[0] for o in off]
    for cs, cmods, cexc in claims:
        if not cmods:
            continue
        best, shared, jacc = _align(cs, off_sents)
        contained = best is not None and shared >= 1 and shared == len(cs.tokens)
        if best is None or (shared < 2 and not contained):
            continue
        omods, oexc = next((m, e) for s, m, e in off if s is best)
        if not omods or not (jacc >= 0.2 or shared >= 6 or contained):
            continue
        # 1) Per predicate verb: same verb, different polarity.
        hit = False
        for cm in cmods:
            if not cm.predicate:
                continue
            same_pred = [om for om in omods if _pred_match(om, cm)]
            if not same_pred or any(om.polarity == cm.polarity for om in same_pred):
                continue
            if not any({om.polarity, cm.polarity} in _CONTRA_PAIRS for om in same_pred):
                continue
            if (cexc or oexc) and "pro" in {cm.polarity, same_pred[0].polarity}:
                continue  # "no X may ... except Y" vs "Y may ..." is a restatement
            # Another official sentence about the same thing with the claimed polarity.
            if any(
                len(cs.tokens & s.tokens) >= 3 and any(
                    _pred_match(om, cm) and om.polarity == cm.polarity for om in m)
                for s, m, _ in off
            ):
                continue
            reasons.append(
                f"{_POL_NAME[same_pred[0].polarity]} vs {_POL_NAME[cm.polarity]} polarity reversed "
                f"('{cm.predicate}')"
            )
            hit = True
            break
        if hit:
            continue
        # 2) Whole sentence: single polarity each, strongly aligned.
        cp = {m.polarity for m in cmods}
        op = {m.polarity for m in omods}
        if len(cp) != 1 or len(op) != 1 or cp == op:
            continue
        if cp | op not in _SENTENCE_PAIRS:
            # Without a shared predicate only permitted vs prohibited and required
            # vs not-required are compared. may vs must needs the same verb ("may
            # apply" vs "must be filed" is not a reversal); pro vs oblig is often a
            # restatement ("shall not operate within 1 km" vs "must stay 1 km away").
            continue
        if (cexc or oexc) and "pro" in cp | op:
            continue  # "no X may ... except Y" vs "Y may ..." is a restatement
        if not ((shared >= 3 and jacc >= 0.3) or (contained and jacc >= 0.25)):
            continue
        (opol,) = op
        complemented = any(
            other is not cs and {m.polarity for m in mods} == op and len(other.tokens & best.tokens) >= 3
            for other, mods, _ in claims
        )
        if complemented:
            continue
        (cpol,) = cp
        reasons.append(
            f"{_POL_NAME[opol]} vs {_POL_NAME[cpol]} polarity reversed "
            f"({', '.join(sorted(cs.tokens & best.tokens)[:4])})"
        )
    return reasons


_POL_NAME = {"pro": "prohibited", "oblig": "must/shall", "perm": "may/permitted", "opt": "not required"}


_NEGATED_QUANT = re.compile(r"\b(?:rather than|instead of|not|no|without)\b[^.;]*$|并非|不是|而不是", re.I)
_UNIVERSAL = re.compile(r"\b(?:each|every|all|any|no)\b|每|各|任何|凡", re.I)


_SHORT_FUNC = {"of", "to", "in", "or", "on", "by", "an", "as", "at", "be", "is", "it", "if",
               "no", "so", "up", "we", "us", "do", "me", "my", "he", "am", "go", "vs"}


def _short_terms(text: str) -> set[str]:
    """Two-letter terms (acronyms such as FH, DS, SS) that content_tokens skips."""
    return {w for w in re.findall(r"\b[a-z]{2}\b", (text or "").lower()) if w not in _SHORT_FUNC}


def check_quantifiers(official: str, claimed: str) -> list[str]:
    """An 'only'/'all' (仅/所有) claim whose scope is mostly absent from the official text."""
    reasons: list[str] = []
    off_tokens = content_tokens(official) | _short_terms(official)
    off_rows = [Sent(s, content_tokens(s), []) for s in split_sentences(official) if "|" not in s]
    for s in split_sentences(claimed):
        lex = _lexicon_for(s)
        for m in lex.quantifier.finditer(s):
            # Only a deontic "only" restricts the rule: a modal must sit in the
            # same clause ("may operate only when ..."). "The only number in the
            # source is ..." is a description, not a claim about the rule.
            if re.search(r"\b(?:the|its|their|his|her|an)\s*$", s[max(0, m.start() - 6):m.start()], re.I):
                continue
            c_start = max(s.rfind(":", 0, m.start()), s.rfind(";", 0, m.start()), s.rfind("：", 0, m.start())) + 1
            # A "because / since" clause is a reason, not the rule: its modal
            # does not govern the quantifier ("No X are required because all
            # limits are stated directly").
            for sub in re.finditer(r"\b(?:because|since|as)\b|因为|由于", s[:m.start()], re.I):
                c_start = max(c_start, sub.end())
            c_end_m = re.search(r"[:;：；]", s[m.end():])
            clause = s[c_start: m.end() + (c_end_m.start() if c_end_m else len(s))]
            if not modal_clauses(clause, lex):
                continue
            scope = re.split(r"[,;。，；]", s[m.end():m.end() + 140])[0]
            stoks = content_tokens(scope) | _short_terms(scope)
            if len(stoks) < 1:
                continue
            if _NEGATED_QUANT.search(s[max(0, m.start() - 30):m.start()]):
                continue  # "rather than requiring every applicant ..." / "并非所有"
            best, shared, _ = _align(Sent(s, content_tokens(s), []), off_rows)
            if best is not None and shared >= 3:
                # The official sentence restricts the same thing ("only" over the same terms).
                off_scope: set[str] = set()
                for om in _lexicon_for(best.text).quantifier.finditer(best.text):
                    osc = re.split(r"[,;。，；]", best.text[om.end():om.end() + 140])[0]
                    off_scope |= content_tokens(osc) | _short_terms(osc)
                if len(stoks & off_scope) * 2 >= len(stoks):
                    continue
                if m.group(0).lower() in {"all", "every", "所有", "全部", "一律"} and _UNIVERSAL.search(best.text):
                    continue
            invented = sorted(t for t in stoks if t not in off_tokens and len(t) >= 2)
            if len(invented) >= 3 or (len(invented) >= 2 and len(invented) * 2 >= len(stoks)):
                reasons.append(
                    f"only-claim not in official text ({m.group(0).lower()}: {', '.join(invented[:5])})"
                )
                break
    return reasons


def check_section(official_src: str, claimed: str) -> list[str]:
    """The answer is about a different rule: low coverage plus no shared distinctive facts."""
    facts = official_key_facts(official_src)
    if len(facts) < 8:
        return []
    coverage = official_key_fact_coverage(official_src, claimed)
    if coverage >= 0.20:
        return []
    # A short answer about one sub-rule whose own words come from the official
    # text ("Keeping a log is optional" vs "is not required to keep a log") is
    # on-section even though it covers little of a long section (round 7).
    if claim_precision(official_src, claimed) >= CLAIM_PRECISION_THRESHOLD:
        return []
    official_nums = {f.split(":", 1)[1] for f in facts if f.startswith("num:")}
    claimed_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claimed))
    distinctive = {n for n in official_nums if "." in n or (n.isdigit() and int(n) not in {1, 2, 3})}
    if distinctive and not (distinctive & claimed_nums):
        return ["answer appears to address a different section or rule"]
    # Official short indicators (acronyms / emission codes) none of which appear.
    acros = _official_acronyms(official_src)
    if acros and not any(re.search(rf"\b{re.escape(a)}\b", claimed, re.I) for a in acros):
        return ["answer appears to address a different section or rule"]
    # Reverse overlap: the answer's own terms are mostly foreign to the official text.
    official_stems = {f.split(":", 1)[1] for f in facts if f.startswith("t:")}
    claimed_stems = {_stem_token(w) for w in re.findall(r"[a-z]+", claimed.lower())
                     if w not in _KEY_STOP and len(w) >= 5}
    if len(claimed_stems) >= 3 and len(claimed_stems & official_stems) / len(claimed_stems) < 0.15:
        return ["answer appears to address a different section or rule"]
    return []


_ACRO_IGNORE = {"MHZ", "KHZ", "GHZ", "THE", "FOR", "AND", "ITU", "CFR", "FCC", "FR", "US",
                "LF", "MF", "HF", "VHF", "UHF", "SHF", "EHF", "DO", "PEP"}


def _official_acronyms(official_src: str) -> set[str]:
    body = _official_body(official_src or "")
    return {m.group(1) for m in re.finditer(r"\b([A-Z]{2,3}\d?[A-Z]?)\b", body)
            if m.group(1) not in _ACRO_IGNORE and not re.fullmatch(r"[IVX]+", m.group(1))}


def _check_claimed_table(official_allocs: list[dict], claimed: str) -> list[str]:
    if not any(l.count("|") >= 3 for l in claimed.splitlines()):
        return []
    reasons: list[str] = []
    for c in _extract_table_allocations(claimed):
        cands = [
            o for o in official_allocs
            if _band_eq(o.get("band"), c.get("band")) and o.get("region") == c.get("region")
            and (not c.get("license_class") or not o.get("license_class")
                 or o.get("license_class") == c.get("license_class"))
        ]
        where = f"{c.get('license_class') or ''} {c.get('band')} column {c.get('region')}".strip()
        if not cands:
            continue
        if c.get("empty"):
            if not any(o.get("empty") for o in cands):
                reasons.append(f"table cell {where} left empty but official cell has an allocation")
        elif not any(_alloc_range_equal(c, o) for o in cands):
            reasons.append(
                f"table cell {where} {c['raw_lo']:g}–{c['raw_hi']:g} contradicts the official cell"
            )
    return reasons


def check_allocations(official: str, claimed: str) -> list[str]:
    """Frequency ranges bound to the same license class / band / ITU region(s)."""
    reasons: list[str] = []
    official_allocs = _extract_table_allocations(official)
    # Table rows in the answer (e.g. a copied band plan) are compared cell by
    # cell; only the prose is read as free-text ranges (round 5b: the gold
    # table scored against itself must pass).
    prose = "\n".join(l for l in claimed.splitlines() if l.count("|") < 3)
    reasons += _check_claimed_table(official_allocs, claimed)
    answer_allocs = _extract_prose_allocations(prose)
    bound_spans = set()
    for ans in answer_allocs:
        regions = ans.get("regions") or [None]
        bad_regions = []
        any_bound = False
        for reg in regions:
            probe = dict(ans, region=reg)
            peers = _bind_official_cells(probe, official_allocs)
            if not peers:
                continue
            any_bound = True
            filled = [o for o in peers if not o.get("empty")]
            equals = [o for o in filled if _alloc_range_equal(probe, o)]
            empties = [o for o in peers if o.get("empty")]
            if reg is not None:
                if equals:
                    continue
            elif equals and len(equals) == len(filled) and not empties:
                # No region given: every bound region must agree.
                continue
            bad_regions.append((reg, bool(empties and not equals)))
        if any_bound:
            bound_spans.add(ans.get("span"))
        for reg, empty in bad_regions:
            where = f"{ans.get('license_class') or ''} {ans.get('band') or ''} region {reg or 'any'}"
            if empty:
                reasons.append(
                    f"frequency range {ans['raw_lo']:g}–{ans['raw_hi']:g} given for {where} "
                    "but official cell has no allocation"
                )
            else:
                reasons.append(
                    f"frequency range {ans['raw_lo']:g}–{ans['raw_hi']:g} contradicts the official "
                    f"{where} allocation"
                )
    off_r = _extract_ranges(official)
    for ans in answer_allocs:
        if ans.get("span") in bound_spans:
            continue
        rng = (ans["lo"], ans["hi"], "f" if ans.get("unit") not in {"", "raw"} else "raw")
        if off_r and not _range_matches(rng, off_r):
            lo, hi, uk = rng
            if uk in {"f", "raw"} and (uk == "f" or 0.1 <= hi <= 1e12):
                reasons.append(f"frequency range {lo:g}–{hi:g} is not in the official text")
    return reasons


def regulation_contradictions(
    official: str, answer: str, expl: str = "", *, lexical_match: bool = False
) -> list[str]:
    """Reasons the answer contradicts the official regulation text (empty if none).

    All checks always run, also for near-verbatim answers (``lexical_match``),
    because a copied answer with one number changed is the most common error.
    ``lexical_match`` only drops the different-section check, which cannot be
    right when the answer copies the official text.
    """
    official_src = official or ""
    official_n = _normalize_words(_official_body(official_src))
    claimed = _normalize_words(f"{answer or ''}\n{expl or ''}")
    reasons: list[str] = []
    if not lexical_match:
        reasons += check_section(official_src, claimed)
    reasons += check_numbers(official_n, claimed)
    reasons += check_antonyms(official_n, claimed)
    reasons += check_allocations(official_n, claimed)
    reasons += check_polarity(official_n, claimed)
    reasons += check_quantifiers(official_n, claimed)
    seen: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.append(r)
    return seen
