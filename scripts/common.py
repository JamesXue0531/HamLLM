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
    r"mV|V|mW|W|kohms|kOhms|kΩ|kω|kohm|Ohms|ohms|Ohm|ohm|Ω|ω|dBm|dB|deg|°)?"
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



_PART97_CITE_RE = re.compile(r"\b97\.\d+[a-z]?\b", re.I)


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
