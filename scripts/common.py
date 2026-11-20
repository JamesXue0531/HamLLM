"""Shared utilities for the HamLLM pilot. Never log or write API keys."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path("/workspace/hamllm")
DATA = ROOT / "data"
SEEDS_PATH = DATA / "seeds" / "seeds.jsonl"
VERIFIED_DIR = DATA / "verified"
RAW_DIR = DATA / "raw"
REPORTS = ROOT / "reports"
LOG_DIR = ROOT / "logs"
RESULTS_PATH = ROOT / "RESULTS.md"

API_BASE = "https://api.deepseek.com"
MODELS = ("deepseek-flash", "deepseek-v4-pro")
MODEL_SHORT = {"deepseek-flash": "flash", "deepseek-v4-pro": "v4-pro"}
CROSS_OF = {"deepseek-flash": "deepseek-v4-pro", "deepseek-v4-pro": "deepseek-flash"}

# Official off-peak USD per 1M tokens (cache miss / output). Peak is 2x.
PRICES = {
    "deepseek-flash": {"input": 0.15, "output": 0.60},
    "deepseek-v4-pro": {"input": 0.66, "output": 1.98},
}
CNY_PER_USD = 7.15
CAP_CNY = 8.0

# 2026 mainland public holidays (official rest days, approximate full set).
CN_HOLIDAYS_2026 = {
    date(2026, 1, 1),
    date(2026, 2, 15), date(2026, 2, 16), date(2026, 2, 17),
    date(2026, 2, 18), date(2026, 2, 19), date(2026, 2, 20), date(2026, 2, 21),
    date(2026, 2, 22), date(2026, 2, 23),
    date(2026, 4, 4), date(2026, 4, 5), date(2026, 4, 6),
    date(2026, 5, 1), date(2026, 5, 2), date(2026, 5, 3), date(2026, 5, 4), date(2026, 5, 5),
    date(2026, 6, 19), date(2026, 6, 20), date(2026, 6, 21),
    date(2026, 9, 25), date(2026, 9, 26), date(2026, 9, 27),
    date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 3),
    date(2026, 10, 4), date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7),
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def is_peak(now: datetime | None = None) -> bool:
    now = now or utc_now()
    if now.weekday() >= 5:
        return False
    if now.date() in CN_HOLIDAYS_2026:
        return False
    h = now.hour + now.minute / 60 + now.second / 3600
    return (1.0 <= h < 4.0) or (6.0 <= h < 10.0)


def minutes_until_peak(now: datetime | None = None) -> float:
    """Minutes until the next peak window starts; inf if weekend/holiday remainder is long."""
    now = now or utc_now()
    if is_peak(now):
        return 0.0
    # Scan forward in 1-minute steps up to 3 days (cheap).
    from datetime import timedelta
    for i in range(1, 60 * 24 * 3):
        if is_peak(now + timedelta(minutes=i)):
            return float(i)
    return float("inf")


def require_offpeak(min_minutes: float = 5.0) -> None:
    if is_peak() or minutes_until_peak() < min_minutes:
        raise RuntimeError(
            f"Off-peak check failed: utc={utc_now().isoformat()} "
            f"peak={is_peak()} minutes_until_peak={minutes_until_peak():.1f}"
        )


def get_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    return key


def redact(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    text = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1[REDACTED]", text)
    return text


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class CostTracker:
    cap_cny: float = CAP_CNY
    input_tokens: dict[str, int] = field(default_factory=lambda: {m: 0 for m in MODELS})
    output_tokens: dict[str, int] = field(default_factory=lambda: {m: 0 for m in MODELS})
    calls: dict[str, int] = field(default_factory=lambda: {m: 0 for m in MODELS})
    stopped: bool = False
    stop_reason: str = ""

    def usd(self, model: str | None = None) -> float:
        models = [model] if model else list(MODELS)
        total = 0.0
        for m in models:
            p = PRICES[m]
            total += self.input_tokens[m] / 1e6 * p["input"]
            total += self.output_tokens[m] / 1e6 * p["output"]
        return total

    def cny(self, model: str | None = None) -> float:
        return self.usd(model) * CNY_PER_USD

    def remaining_cny(self) -> float:
        return self.cap_cny - self.cny()

    def add(self, model: str, usage: dict | None) -> None:
        if not usage:
            return
        inp = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        self.input_tokens[model] += inp
        self.output_tokens[model] += out
        self.calls[model] += 1

    def would_exceed(self, extra_cny: float = 0.15) -> bool:
        return self.cny() + extra_cny >= self.cap_cny

    def as_dict(self) -> dict:
        return {
            "cap_cny": self.cap_cny,
            "cny_per_usd": CNY_PER_USD,
            "usd_total": round(self.usd(), 6),
            "cny_total": round(self.cny(), 4),
            "per_model": {
                m: {
                    "calls": self.calls[m],
                    "input_tokens": self.input_tokens[m],
                    "output_tokens": self.output_tokens[m],
                    "usd": round(self.usd(m), 6),
                    "cny": round(self.cny(m), 4),
                }
                for m in MODELS
            },
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
        }


def extract_json_object(text: str) -> dict:
    if not text:
        raise ValueError("empty model output")
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("no JSON object in model output")


_UNIT_TO_SI = {
    "hz": ("f", 1.0),
    "khz": ("f", 1e3),
    "mhz": ("f", 1e6),
    "ghz": ("f", 1e9),
    "h": ("L", 1.0),
    "mh": ("L", 1e-3),
    "uh": ("L", 1e-6),
    "µh": ("L", 1e-6),
    "μh": ("L", 1e-6),
    "nh": ("L", 1e-9),
    "f": ("C", 1.0),
    "mf": ("C", 1e-3),
    "uf": ("C", 1e-6),
    "µf": ("C", 1e-6),
    "μf": ("C", 1e-6),
    "nf": ("C", 1e-9),
    "pf": ("C", 1e-12),
    "a": ("I", 1.0),
    "ma": ("I", 1e-3),
    "ua": ("I", 1e-6),
    "µa": ("I", 1e-6),
    "μa": ("I", 1e-6),
    "v": ("V", 1.0),
    "mv": ("V", 1e-3),
    "w": ("P", 1.0),
    "kw": ("P", 1e3),
    "mw": ("P", 1e-3),
    "ohm": ("R", 1.0),
    "ohms": ("R", 1.0),
    "ω": ("R", 1.0),
    "Ω": ("R", 1.0),
    "kohm": ("R", 1e3),
    "kohms": ("R", 1e3),
    "kω": ("R", 1e3),
    "kΩ": ("R", 1e3),
    "k": ("R", 1e3),  # used only after ohm-like context; handled carefully
    "db": ("dB", 1.0),
    "dbm": ("dBm", 1.0),
    "deg": ("phase", 1.0),
    "°": ("phase", 1.0),
}


_NUM_RE = re.compile(
    r"(?P<val>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*"
    r"(?P<unit>GHz|MHz|kHz|Hz|mH|uH|µH|μH|nH|H|pF|nF|uF|µF|μF|mF|F|mA|uA|µA|μA|A|"
    r"mV|V|kW|mW|W|kohms|kOhms|kΩ|kω|kohm|Ohms|ohms|Ohm|ohm|Ω|ω|dBm|dB|deg|°)?"
)


def parse_quantities(text: str) -> list[tuple[str, float]]:
    """Return list of (canonical_kind, si_value) found in text."""
    found = []
    if not text:
        return found
    for m in _NUM_RE.finditer(text):
        unit = (m.group("unit") or "").strip()
        if not unit:
            continue
        try:
            val = float(m.group("val"))
        except ValueError:
            continue
        key = unit.lower()
        if key not in _UNIT_TO_SI:
            continue
        kind, scale = _UNIT_TO_SI[key]
        found.append((kind, val * scale))
    return found


def closest_value(quantities: list[tuple[str, float]], kind: str, expected: float) -> float | None:
    cands = [v for k, v in quantities if k == kind]
    if not cands:
        # also accept unitless numbers near expected if kind is frequency and text had Hz implied
        return None
    return min(cands, key=lambda v: abs(v - expected) / max(abs(expected), 1e-18))


def within_tol(actual: float, expected: float, rel: float = 0.08, abs_tol: float | None = None) -> bool:
    if expected == 0:
        return abs(actual) <= (abs_tol or rel)
    return abs(actual - expected) / abs(expected) <= rel or (
        abs_tol is not None and abs(actual - expected) <= abs_tol
    )


def run_ngspice(netlist: str, timeout: int = 15) -> tuple[int, str]:
    """Run ngspice in batch mode. Returns (returncode, combined output)."""
    with tempfile.TemporaryDirectory() as td:
        cir = Path(td) / "net.cir"
        # Ensure a .end
        body = netlist.strip()
        if ".end" not in body.lower():
            body += "\n.end\n"
        cir.write_text(body, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["ngspice", "-b", "-o", str(Path(td) / "out.log"), str(cir)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124, "ngspice timeout"
        log = (Path(td) / "out.log").read_text(errors="replace") if (Path(td) / "out.log").exists() else ""
        out = (proc.stdout or "") + (proc.stderr or "") + "\n" + log
        return proc.returncode, out


def parse_spice_print_table(output: str) -> list[dict]:
    """Parse ngspice .print tables. AC values often appear as real,imag pairs."""
    rows = []
    # Form feeds restart the header; keep reading all numeric data lines.
    data_re = re.compile(
        r"^\s*(\d+)\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s+|\s*,\s*)([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?"
        r"(?:\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?"
        r"(?:\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?"
    )
    for line in output.splitlines():
        line = line.replace("\x0c", "").strip()
        m = data_re.match(line)
        if not m:
            continue
        idx = int(m.group(1))
        freq = float(m.group(2))
        a = float(m.group(3))
        b = float(m.group(4)) if m.group(4) is not None else None
        rec = {"index": idx, "frequency": freq}
        if b is not None:
            rec["real"] = a
            rec["imag"] = b
            rec["mag"] = math.hypot(a, b)
            rec["vdb"] = 20 * math.log10(rec["mag"]) if rec["mag"] > 0 else -999.0
        else:
            rec["mag"] = abs(a)
            rec["vdb"] = 20 * math.log10(rec["mag"]) if rec["mag"] > 0 else -999.0
        rows.append(rec)
    return rows


def find_peak_frequency(output: str, value_key_substr: str = "vdb") -> float | None:
    rows = parse_spice_print_table(output)
    if not rows:
        return None
    # pick a data column that looks like dB or magnitude
    keys = [k for k in rows[0] if k not in ("index", "frequency")]
    if not keys:
        return None
    key = next((k for k in keys if value_key_substr.lower() in k.lower()), keys[0])
    best = max(rows, key=lambda r: r.get(key, float("-inf")))
    return best.get("frequency")


def si_freq(hz: float) -> str:
    ah = abs(hz)
    if ah >= 1e9:
        return f"{hz/1e9:.4g} GHz"
    if ah >= 1e6:
        return f"{hz/1e6:.4g} MHz"
    if ah >= 1e3:
        return f"{hz/1e3:.4g} kHz"
    return f"{hz:.4g} Hz"


def si_henry(L: float) -> str:
    if L >= 1:
        return f"{L:.4g} H"
    if L >= 1e-3:
        return f"{L*1e3:.4g} mH"
    if L >= 1e-6:
        return f"{L*1e6:.4g} uH"
    return f"{L*1e9:.4g} nH"


def si_farad(C: float) -> str:
    if C >= 1e-6:
        return f"{C*1e6:.4g} uF"
    if C >= 1e-9:
        return f"{C*1e9:.4g} nF"
    return f"{C*1e12:.4g} pF"



_PART97_CITE_RE = re.compile(
    r"\b97\.\d+[a-z]?\b(?!\s*(?:GHz|MHz|kHz|Hz|mW|kW)\b)",
    re.I,
)


def _normalize_part97_haystack(text: str) -> str:
    """Lowercase official text and drop punctuation so 97.113(a) matches 97.113a."""
    s = (text or "").lower().replace("§", " ")
    s = s.replace("47 cfr", " ")
    s = re.sub(r"[()\[\],;:]", " ", s)
    return re.sub(r"\s+", " ", s)


def cited_part97_sections(text: str) -> list[str]:
    seen: list[str] = []
    for m in _PART97_CITE_RE.finditer(text or ""):
        c = m.group(0)
        if c not in seen:
            seen.append(c)
    return seen


def _citation_in_source(cite: str, haystack: str) -> bool:
    # Do not treat 97.3 as present just because 97.301 appears.
    return re.search(rf"(?<![\d.]){re.escape(cite.lower())}(?!\d)", haystack) is not None


def fabricated_part97_citations(seed: dict, *texts: str) -> list[str]:
    """Return 97.xxx citations in the texts that do not appear in the seed source."""
    haystack = _normalize_part97_haystack(
        " ".join(
            [
                str(seed.get("source_text") or ""),
                str(seed.get("gold_answer") or ""),
                str(seed.get("heading") or ""),
                str(seed.get("source_id") or ""),
            ]
        )
    )
    missing: list[str] = []
    for c in cited_part97_sections(" ".join(str(x or "") for x in texts)):
        if not _citation_in_source(c, haystack):
            missing.append(c)
    return missing


def text_overlap(a: str, b: str) -> float:
    def toks(s: str) -> set[str]:
        s = s.lower()
        s = re.sub(r"[^a-z0-9\u4e00-\u9fff.+-]+", " ", s)
        return {t for t in s.split() if len(t) > 1}
    A, B = toks(a), toks(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A)


def numeric_checks(seed: dict, text: str) -> tuple[str, list[str]]:
    gold = seed.get("gold_values") or {}
    if not gold:
        return "na", []
    if seed.get("type") == "fault" or seed.get("circuit_kind") == "fault":
        # Fault gold is a diagnosis; seed numbers are context only.
        return "na", []
    qs = parse_quantities(text)
    notes = []
    failed = 0
    checked = 0
    mapping = [
        ("f0_hz", "f", 0.08),
        ("Zin_ohm", "R", 0.12),
        ("L_h", "L", 0.12),
        ("C_f", "C", 0.15),
        ("Vb_v", "V", 0.12),
        ("Ve_v", "V", 0.12),
        ("Vc_v", "V", 0.12),
        ("Ic_a", "I", 0.15),
    ]
    # For voltages, multiple V values exist; use closest_value
    used_kinds_count = {}
    for key, kind, tol in mapping:
        if key not in gold:
            continue
        expected = float(gold[key])
        got = closest_value(qs, kind, expected)
        if got is None and kind == "I" and expected != 0:
            # maybe written as mA already parsed; or missing
            checked += 1
            failed += 1
            notes.append(f"{key}: not found (expected {expected})")
            continue
        if got is None:
            # optional if many voltages and parser missed units
            continue
        checked += 1
        if not within_tol(got, expected, rel=tol):
            failed += 1
            notes.append(f"{key}: got {got} expected {expected}")
        used_kinds_count[kind] = used_kinds_count.get(kind, 0) + 1
    if checked == 0:
        # qualitative gold only? if gold_values exist, require at least one number
        if any(k.endswith("_hz") or k.endswith("_a") or k.endswith("_v") or k.endswith("_ohm") for k in gold):
            return "fail", ["no comparable numeric quantities found"]
        return "na", []
    return ("pass" if failed == 0 else "fail"), notes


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


def gold_agrees(seed: dict, answer: str, explanation: str) -> bool:
    text = f"{answer}\n{explanation}"
    if seed.get("gold_values"):
        status, _ = numeric_checks(seed, text)
        if status == "pass":
            return True
        if status == "fail" and seed.get("category") == "circuit":
            return False
    gold = seed.get("gold_answer") or ""
    gold_body = re.sub(r"^[A-D]\.\s*", "", gold.strip())
    ov = text_overlap(gold_body, text)
    if ov >= 0.35:
        return True
    def cjk_ratio(a: str, b: str) -> float:
        A = {ch for ch in a if "\u4e00" <= ch <= "\u9fff"}
        B = {ch for ch in b if "\u4e00" <= ch <= "\u9fff"}
        if not A:
            return 0.0
        return len(A & B) / len(A)
    if cjk_ratio(answer, gold_body) >= 0.6 or cjk_ratio(gold_body, answer) >= 0.45:
        return True
    # Short answers like "4" or "3" or "1μV": most answer tokens appear in the gold.
    if text_overlap(answer, gold_body) >= 0.7:
        return True
    compact_gold = re.sub(r"\s+", "", gold_body.lower())
    compact_text = re.sub(r"\s+", "", text.lower())
    if len(compact_gold) >= 8 and compact_gold[:20] in compact_text:
        return True
    if len(compact_text) >= 6 and (compact_text[:24] in compact_gold or compact_gold in compact_text):
        return True
    m = re.match(r"^([A-D])\.", gold.strip())
    if m:
        letter = m.group(1)
        # Closed-book MC answers are often just the letter ("A" or "A.").
        if re.match(rf"^(?:选项\s*)?{letter}(?:\s*[.、．)）]|\s*$)", (answer or "").strip(), re.I):
            return True
        if ov >= 0.2 and re.search(
            rf"\b{letter}\b|选项\s*{letter}|正确答案\s*{letter}|故正确答案为\s*{letter}",
            text,
            re.I,
        ):
            return True
    # Distinctive numeric agreement (modulation index 3, 4 flip-flops, 1 uV, etc.)
    gnorm = _normalize_words(gold_body)
    anorm = _normalize_words(answer)
    gold_nums = re.findall(r"\d+(?:\.\d+)?", gnorm)
    ans_nums = re.findall(r"\d+(?:\.\d+)?", anorm)
    if ans_nums and gold_nums:
        if len(set(ans_nums)) == 1 and ans_nums[0] in gold_nums and len(set(gold_nums)) <= 4:
            return True
    # quantities with units
    gq = parse_quantities(gold_body)
    aq = parse_quantities(answer)
    if gq and aq:
        hits = 0
        for kind, ev in gq:
            got = closest_value(aq, kind, ev)
            if got is not None and within_tol(got, ev, rel=0.08):
                hits += 1
        if hits and hits >= max(1, len({k for k, _ in gq}) - 1):
            return True
    return ov >= 0.5



# --- Official scoring (shared by run_pilot, run_round2, run_fcc_part97) ---

REGULATION_GOLD_POLICY = (
    "James (2026-11-20 17:11 America/New_York; tightened 18:00 ET, round 4): "
    "For regulation / Part 97 items (open or closed book), a wording or form "
    "difference from the official gold text is not a fail. A wording-only pass "
    "requires positive evidence of agreement with the official text: at least "
    "KEY_FACT_COVERAGE_THRESHOLD of the gold's key facts (numbers, distinctive "
    "terms) must appear in the answer or explanation. Otherwise the gold aspect "
    "is unsure and the record is not verified. A real contradiction is a fail: "
    "a wrong number (including spelled-out numbers), age, power, or frequency "
    "or band bound to the same row/region/class/context; may vs must/shall; "
    "permitted vs prohibited; an 'only'/'all' universal claim not in the official "
    "text; or an answer to a different section. Fabricated 97.xxx citations still "
    "fail. Non-regulation items still require gold_agrees."
)

# Fraction of official key facts that must appear in the claimed text before a
# lexical mismatch may be treated as wording-only (and eligible to verify).
KEY_FACT_COVERAGE_THRESHOLD = 0.45


def is_regulation_seed(seed: dict) -> bool:
    if (seed.get("type") or "") == "regulation":
        return True
    if (seed.get("pool") or "") == "part97":
        return True
    sid = str(seed.get("id") or "")
    return sid.startswith("fcc-part97-") or str(seed.get("source_id") or "").startswith("97.")


def official_regulation_text(seed: dict) -> str:
    return "\n".join(
        [
            str(seed.get("heading") or ""),
            str(seed.get("source_text") or ""),
            str(seed.get("gold_answer") or ""),
        ]
    )


_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "that", "this",
    "with", "from", "by", "as", "is", "are", "be", "been", "being", "was", "were",
    "it", "its", "at", "if", "not", "no", "may", "must", "shall", "than", "then",
    "station", "amateur", "operator", "section", "part", "rule", "rules", "the",
}

_OUT_OF_SCOPE = re.compile(
    r"\b(advertising rates?|commercial broadcast|broadcast network|stock trade|"
    r"cellular telephone|cellphone|for[- ]profit telephone|tariff schedule)\b",
    re.I,
)

_PROHIBIT = re.compile(
    r"\b(must not|may not|shall not|is not permitted|are not permitted|"
    r"is prohibited|are prohibited|prohibited|is not authorized|"
    r"are not authorized|not authorized|forbidden|must never|nor shall|"
    r"is not allowed|are not allowed|not allowed|"
    r"no\b.{0,80}?\b(?:may|shall|can|is allowed|are allowed))\b",
    re.I,
)
_PERMIT = re.compile(
    r"\b(may(?!\s+not)|(?:is|are|will be|be) permitted|"
    r"is allowed|are allowed|is authorized|are authorized)\b",
    re.I,
)
_OBLIGE = re.compile(
    r"\b(must(?!\s+not)|shall(?!\s+not)|required to|requires that|requires|"
    r"is required|are required|has to|have to)\b",
    re.I,
)
_POLAR_EXCEPT = re.compile(r"\b(except|unless|other than|provided that)\b", re.I)

_CONSTRAINT = re.compile(
    r"(?P<kind>at\s+least|not\s+less\s+than|minimum(?:\s+of)?|at\s+most|"
    r"not\s+more\s+than|no\s+more\s+than|not\s+to\s+exceed|not\s+exceed|"
    r"maximum(?:\s+of)?|limited\s+to|must\s+be|shall\s+be|"
    r"not\s+younger\s+than|up\s+to|team\s+of(?:\s+at\s+least)?)\s+"
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>years?(?:\s+old)?|year\s+old|ves?|examiners?|kW|W|watts?|"
    r"GHz|MHz|kHz|Hz|dB|km|m|meters?)?",
    re.I,
)

_RANGE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*[-–—]\s*(?P<hi>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>GHz|MHz|kHz|Hz)?",
    re.I,
)

_AGE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?:years?(?:\s+of\s+age)?(?:\s+or\s+older)?|year\s+old)",
    re.I,
)


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", (text or "").lower())
    return {w for w in words if w not in _STOP}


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


def _extract_constraints(text: str) -> list[tuple[str, float, str]]:
    out = []
    for m in _CONSTRAINT.finditer(text or ""):
        kind = m.group("kind").lower()
        val = float(m.group("val"))
        unit = m.group("unit") or ""
        bucket = "min" if re.search(r"least|minimum|less than|younger|team", kind) else "max"
        if re.search(r"must\s+be|shall\s+be", kind) and "least" not in kind:
            bucket = "eq"
        out.append((bucket, _si(val, unit), _unit_kind(unit)))
    for m in _AGE.finditer(text or ""):
        out.append(("age", float(m.group("val")), "age"))
    return out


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


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;:\n])\s+", text or "")
    return [p.strip() for p in parts if p.strip()]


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
        if len(w) < 5 and w not in {"art", "pep", "vec", "fcc", "races", "mcw", "rtty", "kt", "ag", "ae"}:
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


def official_key_fact_coverage(official: str, claimed: str) -> float:
    """Fraction of official key facts attested in the claimed text.

    A wording-only pass requires this to be at least KEY_FACT_COVERAGE_THRESHOLD
    (James 2026-11-20 18:00 America/New_York, round 4).
    """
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


def _sentence_polarity(sent: str) -> str | None:
    """Return 'pro', 'perm', 'oblig', 'mixed', or None.

    Legal English "No VE may administer…" is a prohibition, not a permission.
    "may" (discretion) is distinct from "must"/"shall"/"requires" (obligation).
    A sentence that both forbids and allows is mixed and is not used as a witness.
    """
    if not sent:
        return None
    pro = bool(_PROHIBIT.search(sent))
    stripped = _PROHIBIT.sub(" ", sent)
    perm = bool(_PERMIT.search(stripped))
    oblig = bool(_OBLIGE.search(stripped))
    if pro and _POLAR_EXCEPT.search(sent):
        return "mixed"
    if pro and re.search(r"\bbut only\b", sent, re.I):
        return "mixed"
    kinds = [k for k, flag in (("pro", pro), ("perm", perm), ("oblig", oblig)) if flag]
    if len(kinds) > 1:
        return "mixed"
    if kinds:
        return kinds[0]
    return None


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
_REGION_PAT = re.compile(r"\b(?:itu\s+)?region\s*([123])\b|\(\s*r\s*([123])\s*\)", re.I)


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


def _current_license_class(text: str) -> str | None:
    last = None
    for m in _CLASS_PAT.finditer(text or ""):
        last = m
    return _class_key(last.group(0)) if last else None


def _current_band(text: str) -> str | None:
    m = _BAND_PAT.search(text or "")
    if m:
        return f"{m.group(1)} {m.group(2).lower()}"
    return None


def _current_region(text: str) -> str | None:
    m = _REGION_PAT.search(text or "")
    if not m:
        return None
    return m.group(1) or m.group(2)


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
        region = None
        reg_after = _immediate_after(blob, end, _REGION_PAT, 40)
        if reg_after:
            region = reg_after.group(1) or reg_after.group(2)
        else:
            # Last region before this range, but not before a previous range.
            pre = blob[max(0, start - 80): start]
            # If another range sits between the region word and this range, ignore.
            cut = list(_RANGE.finditer(pre))
            search_from = cut[-1].end() if cut else 0
            reg_b = None
            for rm in _REGION_PAT.finditer(pre[search_from:]):
                reg_b = rm
            if reg_b:
                region = reg_b.group(1) or reg_b.group(2)
        found.append({
            "license_class": cls,
            "band": band,
            "band_ambiguous": band_ambiguous,
            "region": region,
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


def regulation_contradictions(
    official: str, answer: str, expl: str = "", *, lexical_match: bool = False
) -> list[str]:
    """Return reasons if the answer contradicts official Part 97 / regulation text.

    Checks (James 2026-11-20 17:11, tightened 18:00 ET round 4): numbers (including
    spelled-out words) bound to the same row/region/class/context; ages; power;
    frequencies/bands; may vs must/shall; permitted vs prohibited; 'only'/'all'
    universal claims not in the official text; answering a different section.
    A wording or form difference alone is not a contradiction.
    """
    reasons: list[str] = []
    official_src = official or ""
    official = _normalize_words(_official_body(official_src))
    claimed = _normalize_words(f"{answer or ''}\n{expl or ''}")

    if _OUT_OF_SCOPE.search(claimed) and not _OUT_OF_SCOPE.search(official):
        reasons.append("answer is a different rule (out-of-scope subject)")

    # --- Key-fact / different-section check ---
    # Low coverage alone is not a fail (long official text vs a short on-topic
    # summary): that path is gold-unsure. Fail only when the answer also lacks
    # the official's distinctive numbers / markers, i.e. it is about another rule.
    facts = official_key_facts(official_src)
    coverage = official_key_fact_coverage(official_src, claimed)
    official_nums = {f.split(":", 1)[1] for f in facts if f.startswith("num:")}
    claimed_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claimed))
    distinctive_nums = {n for n in official_nums if "." in n or (n.isdigit() and int(n) not in {1, 2, 3})}
    missing_nums = bool(distinctive_nums) and not (distinctive_nums & claimed_nums)
    # Reverse overlap: is the answer even talking about this rule's terms?
    official_stems = {f.split(":", 1)[1] for f in facts if f.startswith("t:")}
    claimed_stems = {_stem_token(w) for w in re.findall(r"[a-z]+", claimed) if w not in _KEY_STOP and len(w) >= 5}
    if claimed_stems:
        reverse = len(claimed_stems & official_stems) / len(claimed_stems)
    else:
        reverse = 0.0
    official_markers = {
        f.split(":", 1)[1]
        for f in facts
        if f.startswith("t:") and f.split(":", 1)[1] in {"kt", "ag", "ae", "j3e", "r3e", "pep"}
    }
    claimed_blob = claimed
    missing_markers = bool(official_markers) and not any(
        re.search(r"\b" + re.escape(m) + r"\b", claimed_blob) for m in official_markers
    )
    if len(facts) >= 8 and coverage < 0.20 and missing_nums:
        reasons.append("answer appears to address a different section or rule")
    elif len(facts) >= 8 and coverage < 0.20 and missing_markers:
        # e.g. 97.119(f-g) upgrade indicators KT/AG/AE vs a 97.119(a) 10-minute ID summary.
        reasons.append("answer appears to address a different section or rule")

    # --- Constraint / age / power numbers (after word-number normalization) ---
    off_c = _extract_constraints(official)
    ans_c = _extract_constraints(claimed)
    official_vals: dict[str, list[float]] = {}
    official_norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", official)
    for kind, si in parse_quantities(official_norm):
        official_vals.setdefault(kind, []).append(float(si))
    for bucket, val, uk in off_c:
        official_vals.setdefault(uk, []).append(val)

    def _official_has(val: float, uk: str) -> bool:
        for ov in official_vals.get(uk, []):
            if uk in {"age", "count"}:
                if abs(val - ov) < 0.5:
                    return True
            elif abs(val - ov) / max(abs(ov), 1e-12) <= 0.08:
                return True
        if uk in {"age", "count"}:
            if re.search(rf"\b{int(round(val))}\b", official):
                return True
        return False

    for bucket, val, uk in ans_c:
        if uk == "num":
            continue
        if _official_has(val, uk):
            continue
        peers = [v for b, v, k in off_c if k == uk and (b == bucket or bucket == "age" or k == "age")]
        if not peers:
            peers = [v for b, v, k in off_c if k == uk]
        if peers and all(
            (abs(val - ov) >= 0.5) if uk in {"age", "count"} else (abs(val - ov) / max(abs(ov), 1e-12) > 0.08)
            for ov in peers
        ):
            reasons.append(f"official {uk} {peers[0]:g} contradicted by {val:g}")

    # --- Frequency / band ranges bound to the same class / band / region ---
    official_allocs = _extract_table_allocations(official)
    answer_allocs = _extract_prose_allocations(claimed)
    bound_spans = set()
    for ans in answer_allocs:
        peers = _bind_official_cells(ans, official_allocs)
        if not peers:
            continue
        bound_spans.add(ans.get("span"))
        filled = [o for o in peers if not o.get("empty")]
        equals = [o for o in filled if _alloc_range_equal(ans, o)]
        empties = [o for o in peers if o.get("empty")]
        if ans.get("region"):
            if equals:
                continue
        else:
            # No region tag: pass only if every official cell this range binds
            # to agrees (same allocation in all ITU regions). A match to one
            # region is not enough when another region's official cell differs
            # or is empty (General 75 m R2 vs R3).
            if equals and len(equals) == len(filled) and not empties:
                continue
        # Context-matched official cell(s) disagree, or official cell is empty.
        if empties and not equals:
            reasons.append(
                f"frequency range {ans['raw_lo']:g}–{ans['raw_hi']:g} given for "
                f"{ans.get('license_class') or ''} {ans.get('band') or ''} region "
                f"{ans.get('region') or ''} but official cell has no allocation"
            )
        else:
            reasons.append(
                f"frequency range {ans['raw_lo']:g}–{ans['raw_hi']:g} contradicts the official "
                f"{ans.get('license_class') or ''} {ans.get('band') or ''} region "
                f"{ans.get('region') or ''} allocation"
            )

    # Unbound ranges: still fail if the range is not in the official text at all.
    off_r = _extract_ranges(official)
    for ans in answer_allocs:
        if ans.get("span") in bound_spans:
            continue
        rng = (ans["lo"], ans["hi"], "f" if ans.get("unit") not in {"", "raw"} else "raw")
        if off_r and not _range_matches(rng, off_r):
            lo, hi, uk = rng
            if uk in {"f", "raw"} and (uk == "f" or 0.1 <= hi <= 1e12):
                reasons.append(f"frequency range {lo:g}–{hi:g} is not in the official text")

    # --- Permission / obligation polarity ---
    _POLAR_WEAK = {
        "amateur", "station", "operator", "section", "part", "rule", "rules",
        "control", "transmit", "transmissions", "communications", "frequency",
        "band", "such", "other", "authorized", "operation", "license", "person",
        "grant", "service", "radio", "emission", "emissions", "using", "only",
        "under", "this", "that", "where", "when", "which", "shall", "must",
    }
    official_pol = []
    for osent in _sentences(official):
        pol = _sentence_polarity(osent)
        if pol not in {"pro", "perm", "oblig"}:
            continue
        official_pol.append((osent, pol, _content_tokens(osent) - _POLAR_WEAK))
    for asent in _sentences(claimed):
        apol = _sentence_polarity(asent)
        if apol not in {"pro", "perm", "oblig"}:
            continue
        if _POLAR_EXCEPT.search(asent):
            continue
        atoks = _content_tokens(asent) - _POLAR_WEAK
        if not atoks:
            continue
        best = None
        best_score = 0
        for osent, opol, otoks in official_pol:
            if not otoks:
                continue
            shared = otoks & atoks
            score = len(shared)
            jacc = score / max(1, len(otoks | atoks))
            if best is None or score > best_score or (score == best_score and jacc > best[0]):
                best_score = score
                best = (jacc, osent, opol, shared)
        if not best or best_score < 2:
            strong = atoks & {
                "music", "encryption", "pecuniary", "business", "obscenity",
                "indecent", "unidentified", "payment", "manager", "session",
            }
            if not strong:
                continue
            for osent, opol, otoks in official_pol:
                if strong & otoks and opol != apol:
                    reasons.append(
                        "permission/obligation polarity reversed (" + ", ".join(sorted(strong & otoks)) + ")"
                    )
                    break
            continue
        jacc, osent, opol, shared = best
        if opol != apol and (jacc >= 0.28 or best_score >= 3):
            complement = False
            # may vs must is not "complementary".
            if {opol, apol} != {"perm", "oblig"}:
                for other in _sentences(claimed):
                    if other == asent:
                        continue
                    if _sentence_polarity(other) != opol:
                        continue
                    other_toks = _content_tokens(other) - _POLAR_WEAK
                    if len(shared & other_toks) >= 2:
                        complement = True
                        break
            if not complement:
                pair = {opol, apol}
                if pair == {"perm", "oblig"}:
                    # Explicit may vs must/shall/requires, not "is authorized" vs "requires".
                    def _has_may(sent: str) -> bool:
                        return bool(re.search(r"\bmay(?!\s+not)\b", sent, re.I))
                    def _has_must(sent: str) -> bool:
                        return bool(
                            re.search(r"\b(?:must|shall)(?!\s+not)\b|\brequires that\b|\brequired to\b", sent, re.I)
                        )
                    if not ((_has_may(osent) and _has_must(asent)) or (_has_must(osent) and _has_may(asent))):
                        continue
                    def _modal_complements(sent: str) -> set[str]:
                        return set(
                            re.findall(
                                r"\b(?:may|must|shall)(?!\s+not)\s+(?:be\s+)?([a-z]+)",
                                sent.lower(),
                            )
                        ) - {"be", "been", "a", "an", "the"}
                    oc, ac = _modal_complements(osent), _modal_complements(asent)
                    if oc & ac:
                        label = "may vs must/shall polarity reversed"
                    elif not lexical_match and best_score >= 3:
                        # Wording-only path: "may be selected" vs "requires that ... be managed".
                        label = "may vs must/shall polarity reversed"
                    else:
                        continue
                elif pair == {"pro", "perm"}:
                    # Need a distinctive shared predicate, not generic "bands/carrier/spectrum".
                    strong = shared & {
                        "music", "encryption", "pecuniary", "business", "obscenity",
                        "indecent", "unidentified", "payment", "interference",
                        "harmful", "cause",
                    }
                    generic_long = {
                        "kilometer", "spectrum", "frequency", "megahertz", "kilohertz",
                        "paragraph", "authorized", "operation", "stations",
                    }
                    distinctive = ({w for w in shared if len(w) >= 8} | strong) - generic_long
                    if not distinctive and lexical_match:
                        continue
                    if not distinctive and not strong and best_score < 4:
                        continue
                    label = "permitted/prohibited polarity reversed"
                else:
                    # pro vs oblig is often a complementary restatement
                    # ("shall not operate within 1 km" vs "must stay 1 km away").
                    continue
                reasons.append(
                    label + (f" ({', '.join(sorted(shared)[:4])})" if shared else "")
                )

    # --- 'only' / 'all' universal claims not in the official text ---
    off_toks = _content_tokens(official)
    _ONLY_WEAK = _POLAR_WEAK | {
        "cannot", "operated", "persons", "requires", "conditions", "imposes",
        "including", "additional", "frequencies", "authorization", "direction",
        "manner", "privileges", "obscure", "operational", "where", "because",
        "against", "unauthorized", "protected", "control", "point", "link",
    }
    for m in re.finditer(r"\bonly\b(.{0,140})", claimed, re.I):
        window = m.group(1)
        toks = _content_tokens(window) - _ONLY_WEAK
        # Acronyms like FH, DS (case as written in the raw window before normalize;
        # claimed is already lowercased, so look at distinctive 2-letter tokens).
        acros = {a for a in re.findall(r"\b[a-z]{2}\b", window) if a not in {"ss", "ve", "of", "to", "in", "or", "be", "is", "on", "by", "an", "it"}}
        invented = {t for t in toks if t not in off_toks and len(t) >= 6}
        invented |= {a for a in acros if a not in official and a not in {"ss", "ve", "vec", "fcc", "of", "to"}}
        # frequency hopping / direct sequence style phrases
        if re.search(r"frequency hopping|direct sequence", window, re.I) and not re.search(
            r"frequency hopping|direct sequence", official, re.I
        ):
            reasons.append("only-claim (frequency hopping / direct sequence) is not in the official text")
        elif invented and any(len(x) >= 2 and x in {"fh", "ds"} or (len(x) >= 6 and x not in _ONLY_WEAK) for x in invented):
            distinctive = [x for x in sorted(invented) if x in {"fh", "ds"} or len(x) >= 6][:5]
            if distinctive:
                reasons.append("only-claim not in official text (" + ", ".join(distinctive) + ")")

    # Exclusive "only during a declared emergency" when official also authorizes drills/tests.
    if re.search(r"\b(drills?|tests?)\b", official, re.I) and not re.search(r"\b(drills?|tests?)\b", claimed, re.I):
        if re.search(
            r"\bonly\b.{0,80}\b(declared|emergency)\b|"
            r"\bwhen a .{0,50}emergency has been declared\b|"
            r"\bduring a declared (civil )?emergency\b",
            claimed,
            re.I,
        ):
            reasons.append(
                "exclusive emergency-only claim contradicts official drill/test authorization"
            )

    # Universal all-bands interference duty vs official secondary-to-primary.
    if re.search(
        r"\b(all|every|any)\b.{0,80}\b(bands?|frequenc)|not allocated exclusive use of any frequency band|"
        r"share(?:s)? (?:every|all|each) band|must share bands with other services",
        claimed,
        re.I,
    ) and re.search(r"\baccept(?:ing)? interference\b", claimed, re.I):
        if re.search(r"\bsecondary service\b", official, re.I) and not re.search(r"\bsecondary\b", claimed, re.I):
            reasons.append(
                "universal interference-acceptance claim; official duty is secondary-to-primary"
            )

    # Dedup
    seen: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.append(r)
    return seen



def score_record(
    seed: dict,
    answer: str,
    expl: str,
    question: str = "",
    judge: dict | None = None,
    judge_error: str | None = None,
    *,
    spice_status: str = "na",
    spice_notes: str = "",
) -> dict:
    """Shared official verdict used by every assemble() script.

    Covers gold_match, the Part 97 gold policy, strict_check, Python
    recomputation, fabricated 97.xxx citations, judge_error, and
    compute_script_verdict. reasons and audit_reasons are built once here.
    """
    from strict_check import strict_check  # local import avoids a cycle

    answer = str(answer or "")
    expl = str(expl or "")
    question = str(question or "")
    agrees = gold_agrees(seed, answer, expl)
    py_status, py_notes = numeric_checks(seed, answer + "\n" + expl)
    strict = strict_check(seed, answer, expl)
    fake_cites = fabricated_part97_citations(seed, answer, expl, question)
    fab = bool((judge or {}).get("fabrication", False)) or bool(fake_cites)

    reasons: list[str] = []
    audit: list[str] = []
    recompute_fail = (
        bool(strict.get("explanation_error"))
        or bool(strict.get("final_error"))
        or py_status == "fail"
        or spice_status == "fail"
    )
    gold_policy = "n/a"
    gold_unsure = False
    contradictions: list[str] = []

    if is_regulation_seed(seed):
        official = official_regulation_text(seed)
        contradictions = regulation_contradictions(
            official, answer, expl, lexical_match=bool(agrees)
        )
        if agrees:
            # A lexical match can still have a hard number / region / polarity
            # contradiction. "only-claim" and "different section" hits in an
            # explanation that already restates the official text are too noisy.
            contradictions = [
                c for c in contradictions
                if "only-claim" not in c
                and "different section or rule" not in c
                # Power figures in a close restatement may mix PEP / ERP / band
                # limits; do not treat "a number of kind P appears elsewhere" as
                # a contradiction when the answer already lexically matches.
                and not c.startswith("official P ")
            ]
        if agrees and not contradictions:
            gold_policy = "lexical_match"
            audit.append("gold_match ok")
        elif contradictions:
            gold_policy = "contradiction"
            recompute_fail = True
            reasons.append("official text contradicted: " + "; ".join(contradictions))
            audit.append("official text contradicted: " + "; ".join(contradictions))
            if not agrees:
                audit.append("gold_match lexical mismatch (not the fail reason alone)")
        else:
            coverage = official_key_fact_coverage(official, f"{answer or ''}\n{expl or ''}")
            steps = judge_step_list(judge if isinstance(judge, dict) else None)
            n = 0
            n_fail = n_unsure = 0
            for s in steps:
                raw = s.get("verdict")
                if raw is None or (isinstance(raw, str) and not str(raw).strip()):
                    v = "unsure"
                else:
                    v = str(raw).strip().lower()
                    if v not in {"pass", "fail", "unsure"}:
                        v = "unsure"
                n += 1
                if v == "fail":
                    n_fail += 1
                elif v == "unsure":
                    n_unsure += 1
            if coverage < KEY_FACT_COVERAGE_THRESHOLD:
                gold_policy = "unsure"
                gold_unsure = True
                audit.append(
                    f"gold lexical mismatch; key-fact coverage {coverage:.2f} "
                    f"< {KEY_FACT_COVERAGE_THRESHOLD} threshold, no positive evidence of "
                    "agreement -> unsure (James 2026-11-20 18:00 America/New_York, round 4)"
                )
            elif n > 0 and n_fail == 0 and n_unsure == 0:
                gold_policy = "wording_only"
                audit.append(
                    f"gold wording or form differs; key-fact coverage {coverage:.2f} "
                    f">= {KEY_FACT_COVERAGE_THRESHOLD}; no official-text contradiction "
                    "(James 2026-11-20 17:11 / 18:00 America/New_York policy)"
                )
            else:
                gold_policy = "unsure"
                gold_unsure = True
                audit.append(
                    "gold lexical mismatch; cannot tell wording-only from contradiction "
                    "-> unsure (James 2026-11-20 17:11 policy)"
                )
    else:
        if agrees:
            audit.append("gold_match ok")
        else:
            recompute_fail = True
            reasons.append("gold_match failed")
            audit.append("gold_match failed")

    if fake_cites:
        cite_reason = "fabricated 97.xxx citations: " + ", ".join(fake_cites)
        reasons.append(cite_reason)
        audit.append(cite_reason)
    else:
        audit.append("no fabricated 97.xxx citations")

    if strict.get("failed_reasons"):
        reasons.extend(list(strict.get("failed_reasons") or []))
        audit.extend(list(strict.get("failed_reasons") or []))
    else:
        audit.append("strict_check ok")

    if py_status == "fail":
        notes = list(py_notes or []) + ["python numeric fail"]
        reasons.extend(notes)
        audit.extend(notes)
    else:
        audit.append(f"python={py_status}")

    if spice_status == "fail":
        reasons.append(spice_notes or "spice fail")
        audit.append(spice_notes or "spice fail")
    elif spice_status != "na":
        audit.append(f"spice={spice_status}")

    if judge_error:
        audit.append(f"judge_error: {judge_error}")

    computed = compute_script_verdict(
        judge, recompute_fail=recompute_fail, recompute_reasons=reasons, fabrication=fab
    )
    verdict = computed["verdict"]
    verified = computed["verified"]
    # Missing or unusable judge output is not a pass (rule (b) / verdict-fix).
    if judge_error and verdict == "pass":
        verdict = "unsure"
        verified = False
    if gold_unsure and verdict == "pass":
        verdict = "unsure"
        verified = False
    audit.append(f"steps_state={computed['steps_state']}")
    audit.append(f"script_verdict={verdict}")

    return {
        "agrees": agrees,
        "gold_policy": gold_policy,
        "contradictions": contradictions,
        "key_fact_coverage": (
            official_key_fact_coverage(
                official_regulation_text(seed), f"{answer or ''}\n{expl or ''}"
            )
            if is_regulation_seed(seed)
            else None
        ),
        "python": py_status,
        "python_notes": list(py_notes or []),
        "spice_status": spice_status,
        "spice_notes": spice_notes or "",
        "fake_cites": fake_cites,
        "fabrication": fab,
        "strict": strict,
        "reasons": reasons,
        "audit_reasons": audit,
        "computed": computed,
        "verdict": verdict,
        "verified": bool(verified),
        "steps_state": computed["steps_state"],
        "model_overall_ignored": computed["model_overall_ignored"],
        "script_reasons": computed["reasons"]
        + (["gold aspect unsure"] if gold_unsure and "gold aspect unsure" not in computed["reasons"] else []),
    }


def judge_step_list(judge: dict | None) -> list[dict]:
    """Per-step objects only; ignore overall model fields."""
    steps = (judge or {}).get("steps") or []
    if not isinstance(steps, list):
        return []
    return [s for s in steps if isinstance(s, dict)]


def compute_script_verdict(
    judge: dict | None = None,
    *,
    recompute_fail: bool = False,
    recompute_reasons: list[str] | None = None,
    fabrication: bool = False,
) -> dict:
    """Compute the official verdict from per-step judge JSON and local checks.

    Ignores any overall fields the model wrote (`verdict`, `final_correct`,
    top-level `explanation_error`). Returns pass only if there is at least
    one usable step, every step is pass, recomputation / unit-magnitude
    checks succeeded, and the record is not marked as fabrication.

    Missing, empty, truncated, or unusable judge output (None, {},
    empty/non-list steps, no parseable steps) is unsure, not verified.
    A step with a missing or blank verdict is treated as unsure, not skipped.
    Fabrication forces fail.
    """
    ignored = {
        "verdict": (judge or {}).get("verdict") if isinstance(judge, dict) else None,
        "final_correct": (judge or {}).get("final_correct") if isinstance(judge, dict) else None,
        "explanation_error": (judge or {}).get("explanation_error") if isinstance(judge, dict) else None,
    }
    step_verdicts: list[str] = []
    step_fail_reasons: list[str] = []
    for s in judge_step_list(judge if isinstance(judge, dict) else None):
        raw = s.get("verdict")
        if raw is None or (isinstance(raw, str) and not str(raw).strip()):
            v = "unsure"
        else:
            v = str(raw).strip().lower()
            if v not in {"pass", "fail", "unsure"}:
                v = "unsure"
        step_verdicts.append(v)
        if v != "pass":
            label = s.get("step") or s.get("text") or "step"
            note = s.get("reason") or s.get("notes") or v
            step_fail_reasons.append(f"{label}: {note}")

    n = len(step_verdicts)
    if n == 0:
        steps_state = "unsure"
    elif any(v == "fail" for v in step_verdicts):
        steps_state = "fail"
    elif any(v == "unsure" for v in step_verdicts):
        steps_state = "unsure"
    else:
        steps_state = "pass"

    reasons: list[str] = []
    if n == 0:
        reasons.append("no usable judge steps")
    elif steps_state in {"fail", "unsure"}:
        reasons.extend(step_fail_reasons or [f"judge steps {steps_state}"])
    if recompute_fail:
        reasons.extend(list(recompute_reasons or ["recompute/unit check failed"]))
    if fabrication:
        reasons.append("fabrication")

    if recompute_fail or fabrication or steps_state == "fail":
        verdict = "fail"
    elif steps_state == "unsure" or n == 0:
        verdict = "unsure"
    else:
        verdict = "pass"

    return {
        "verdict": verdict,
        "verified": verdict == "pass",
        "steps_state": steps_state,
        "n_steps": n,
        "model_overall_ignored": ignored,
        "reasons": reasons,
    }
