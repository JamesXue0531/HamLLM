"""Strict numeric/step checker for HamLLM explanations.

Extracts numeric claims and equality-chain steps, recomputes them in Python,
and (for circuits) cross-checks final values with seed ngspice gold.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict, field

from common import closest_value, parse_quantities, within_tol

PI = math.pi

# Relative tolerance for intermediate arithmetic; a bit tighter than final answers.
STEP_REL = 0.05
STEP_ABS_V = 0.08  # volts
STEP_ABS_I = 2e-5  # 0.02 mA


@dataclass
class StepResult:
    text: str
    claimed: float | None = None
    expected: float | None = None
    unit: str | None = None
    ok: bool | None = None
    reason: str = ""


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _strip_trailing_words(expr: str) -> str:
    s = expr.strip().strip(".,;:。；，")
    # cut off trailing clauses that start with and/or/we/then/so
    s = re.split(r"\s+(?:and|or|we|then|so|which|that|with|for|gives?|get)\b", s, maxsplit=1, flags=re.I)[0]
    # leading filler in parentheticals: "(width 146 - 144"
    s = re.sub(r"^(?:width|of|is|be)\s+", "", s, flags=re.I)
    s = s.strip().strip(".,;:。；，")
    # Drop leftover closing parens from a split like "20 MHz)", but keep
    # balanced ones in "1/(2*pi*sqrt(L*C))".
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].rstrip().strip(".,;:。；，")
    return s


def normalize_math(expr: str) -> str:
    """Turn a human math snippet into a Python expression, or '' if unusable."""
    s = _strip_trailing_words(expr)
    s = s.replace("...", "").replace("…", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.replace("×", "*").replace("·", "*")
    s = s.replace("−", "-").replace("—", "-").replace("–", "-")
    s = s.replace("π", "pi").replace("Π", "pi")
    s = s.replace("²", "**2").replace("³", "**3")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("（", "(").replace("）", ")")
    # 10^-7.5 before touching sqrt, so exponents stay intact
    s = re.sub(
        r"(?<![\w.])10\s*(?:\*\*|\^)\s*\{?\s*([+-]?\d+(?:\.\d+)?)\s*\}?",
        r"(10**(\1))",
        s,
    )
    s = s.replace("^", "**")
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*([0-9eE.+/*()-]+)", r"sqrt(\1)", s)
    # 2pi (with or without *)
    s = re.sub(r"\b2\s*\*?\s*pi\b", "(2*pi)", s)
    s = re.sub(r"\bpi\b", "pi", s)
    # implicit multiplication: 2pi, )sqrt, pi(, )(
    s = re.sub(r"(pi|\)|\d)\s*(sqrt|pi|\()", r"\1*\2", s)
    s = re.sub(r"(pi|\))\s*(sqrt|pi|\()", r"\1*\2", s)
    s = re.sub(
        r"\s*(GHz|MHz|kHz|Hz|mH|uH|µH|μH|nH|H|pF|nF|uF|µF|μF|F|mA|uA|µA|μA|A|mV|V|kW|mW|uW|µW|μW|W|kΩ|kOhm|kohm|Ω|ohm|ohms|deg|°|s)\s*\.?$",
        "",
        s,
        flags=re.I,
    )
    tmp = re.sub(r"sqrt|pi", "", s)
    tmp = re.sub(r"[eE][+-]?\d+", "", tmp)
    if re.search(r"[A-Za-z\u4e00-\u9fff]", tmp):
        return ""
    s = re.sub(r"\s+", "", s)
    if not s or not re.search(r"\d", s):
        return ""
    if not re.fullmatch(r"[0-9eE+\-*/().]+", s.replace("sqrt", "").replace("pi", "")):
        return ""
    return s


_UNIT_SCALE = {
    "ghz": ("f", 1e9), "mhz": ("f", 1e6), "khz": ("f", 1e3), "hz": ("f", 1.0),
    "h": ("L", 1.0), "mh": ("L", 1e-3), "uh": ("L", 1e-6), "µh": ("L", 1e-6),
    "μh": ("L", 1e-6), "nh": ("L", 1e-9),
    "f": ("C", 1.0), "uf": ("C", 1e-6), "µf": ("C", 1e-6), "μf": ("C", 1e-6),
    "nf": ("C", 1e-9), "pf": ("C", 1e-12),
    "a": ("I", 1.0), "ma": ("I", 1e-3), "ua": ("I", 1e-6), "µa": ("I", 1e-6), "μa": ("I", 1e-6),
    "v": ("V", 1.0), "mv": ("V", 1e-3),
    "ohm": ("R", 1.0), "ohms": ("R", 1.0), "ω": ("R", 1.0), "Ω": ("R", 1.0),
    "kohm": ("R", 1e3), "kohms": ("R", 1e3), "kω": ("R", 1e3), "kΩ": ("R", 1e3),
    "k": ("R", 1e3),
    "w": ("P", 1.0), "mw": ("P", 1e-3), "uw": ("P", 1e-6), "µw": ("P", 1e-6),
    "μw": ("P", 1e-6), "kw": ("P", 1e3),
    "s": ("t", 1.0), "ms": ("t", 1e-3), "us": ("t", 1e-6), "µs": ("t", 1e-6),
    "μs": ("t", 1e-6), "ns": ("t", 1e-9),
}


def split_value_unit(snippet: str) -> tuple[str, float]:
    """Return (expr_without_unit, scale_to_SI)."""
    m = re.search(
        r"(?P<body>.*?)(?:\s*(?P<unit>GHz|MHz|kHz|Hz|mH|uH|µH|μH|nH|H|pF|nF|uF|µF|μF|F|mA|uA|µA|μA|A|mV|V|kW|mW|uW|µW|μW|W|kΩ|kOhm|kohm|Ω|ohm|ohms|deg|°|s)\b)?\s*[.,;:。；，]?\s*$",
        snippet.strip(),
        re.I | re.S,
    )
    if not m:
        return snippet, 1.0
    unit = (m.group("unit") or "").strip()
    scale = 1.0
    if unit:
        rec = _UNIT_SCALE.get(unit.lower())
        if rec:
            scale = rec[1]
    return (m.group("body") or snippet), scale


def safe_eval(expr: str) -> float | None:
    py = normalize_math(expr)
    if not py:
        return None
    try:
        val = eval(py, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi})  # noqa: S307
    except Exception:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def eval_snippet(snippet: str) -> tuple[float | None, float]:
    body, scale = split_value_unit(snippet)
    val = safe_eval(body)
    if val is None:
        # plain number?
        val = _to_float(re.sub(r"[^0-9eE.+-]", "", body)) if re.fullmatch(r"\s*[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*", body) else None
        if val is None:
            val = safe_eval(body)
    if val is None:
        return None, scale
    return val * scale, scale


def split_eq_chain(text: str) -> list[str]:
    parts = re.split(r"(?:=|≈|≃|≅)", text)
    out = []
    for p in parts:
        p = p.strip(" ;,。；")
        if p:
            out.append(p)
    return out


def _kind_of_value(snippet: str, value: float) -> str:
    _, scale = split_value_unit(_strip_trailing_words(snippet))
    unit = ""
    m = re.search(
        r"(GHz|MHz|kHz|Hz|mH|uH|µH|μH|nH|H|pF|nF|uF|µF|μF|F|mA|uA|µA|μA|A|mV|V|kW|mW|uW|µW|μW|W|kΩ|kOhm|kohm|Ω|ohm|ohms|s)\b",
        snippet,
        re.I,
    )
    if m:
        rec = _UNIT_SCALE.get(m.group(1).lower())
        return rec[0] if rec else "num"
    # formulas like 1/(2pi sqrt(LC)) are frequencies when the magnitude is typical
    return "num"



def _sentence_chunks(text: str) -> list[str]:
    """Split on Chinese/semicolon/newline, or period only when it ends a sentence."""
    parts = []
    buf = []
    i = 0
    while i < len(text):
        ch = text[i]
        buf.append(ch)
        if ch in "。；;\n":
            parts.append("".join(buf))
            buf = []
        elif ch == ".":
            nxt = text[i+1] if i+1 < len(text) else ""
            prev = text[i-1] if i else ""
            # decimal point if prev and next are digits; keep ellipsis (...)
            if prev.isdigit() and nxt.isdigit():
                pass
            elif nxt == "." or prev == ".":
                pass
            else:
                parts.append("".join(buf))
                buf = []
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts

def check_equality_chain(sentence: str) -> list[StepResult]:
    """Compare consecutive evaluable sides of = / ≈ chains.

    'and' starts a new chain so 'L = 10 uH = 10e-6 H and C = 100 pF = ...'
    is two chains, not one.
    """
    results: list[StepResult] = []
    # New chain at "and <var> =" / "we get <var> =" / "gives <var> =".
    # Allow a few words before the equals so "and minimum age = 18"
    # is not glued to "team size = 3".
    text = re.sub(
        r"\s*(?:,\s*)?(?:and|we get|we have|gives?|then|so|therefore|hence)\s+"
        r"(?=(?:[A-Za-z][A-Za-z0-9_]*\s+){0,4}[A-Za-z][A-Za-z0-9_]*\s*[≈=])",
        "\n",
        sentence,
        flags=re.I,
    )
    # A new numeric claim after ", and" / "; and" / ", if" (no required variable):
    # "1/1.64 ≈ 0.6098, and 1.64 × 0.6098 ≈ 1" and
    # "min(...) = 1.0 kW, and if full output is 2.0 kW, ... = 1.5 kW".
    text = re.sub(r"\s*[,;，；]\s*(?:and\s+)?if\s+", "\n", text, flags=re.I)
    text = re.sub(r"\s*[,;，；]\s+and\s+", "\n", text, flags=re.I)
    # New band/clause after a closed parenthesis: "0.02 GHz = 20 MHz), 10.45-10.50 GHz ..."
    # must not become one equality chain (20 MHz vs 0.05 GHz).
    text = re.sub(r"\)\s*[,;，；]\s*", ")\n", text)
    # Also start a new chain after a comma/semicolon before a new variable assignment:
    # "Vb = 1.90 V, Ve = 1.22 V" and "C = 100e-12 F, LC = 10e-6 * 100e-12".
    text = re.sub(
        r"\s*[,;，；]\s*(?=[A-Za-z\u4e00-\u9fff][A-Za-z0-9_]*\s*[≈=])",
        "\n",
        text,
    )
    # Contrastive alternatives and "so ..." recaps start a new chain.
    text = re.sub(
        r"\s*(?:，?也可能为|，或者?|或者?|，或|,?\s+so\s+|,?\s+or\s+)\s*",
        "\n",
        text,
        flags=re.I,
    )
    # Split on sentence end, but NEVER on a decimal point (2.84, 5.033).
    for chunk in _sentence_chunks(text):
        if not re.search(r"\d", chunk) or not re.search(r"=|≈|≃|≅", chunk):
            continue
        parts = split_eq_chain(chunk)
        if len(parts) < 2:
            continue
        values: list[tuple[str, float | None, str, float]] = []
        for p in parts:
            val, scale = eval_snippet(_strip_trailing_words(p))
            kind = _kind_of_value(p, val or 0)
            values.append((p, val, kind, scale or 1.0))
        last = None
        for i, (txt, val, kind, scale) in enumerate(values):
            if val is None:
                continue
            if last is None:
                last = i
                continue
            prev_txt, prev_val, prev_kind, prev_scale = values[last]
            last = i
            if prev_val is None:
                continue
            # Do not compare different physical dimensions (10 uH vs 100 pF).
            if prev_kind != "num" and kind != "num" and prev_kind != kind:
                continue
            # Relative compare only; tiny abs slack for float noise, not 0.08 V on farads.
            abs_tol = max(1e-18, abs(prev_val) * 1e-9)
            scaled_ok = within_tol(val, prev_val, rel=STEP_REL, abs_tol=abs_tol)
            # "4.437/151 ≈ 0.02938 mA": the left side is a bare expression whose
            # inputs were already in milliamps; accept if the unscaled numbers match.
            u1 = prev_val / (prev_scale or 1.0)
            u2 = val / (scale or 1.0)
            unscaled_ok = within_tol(u2, u1, rel=STEP_REL, abs_tol=max(1e-18, abs(u1) * 1e-9))
            if scaled_ok or unscaled_ok:
                ok = True
            elif "num" in (prev_kind, kind) and prev_kind != kind:
                # "VBE=0.7 V ... BF=100": not the same quantity
                continue
            else:
                ok = False
            results.append(
                StepResult(
                    text=f"{prev_txt.strip()}  =>  {txt.strip()}",
                    claimed=val,
                    expected=prev_val,
                    ok=ok,
                    reason="" if ok else f"step values differ: {prev_val:.6g} vs {val:.6g}",
                )
            )
    return results


_BELOW_RE = re.compile(
    r"(?:about|approximately|around|roughly|稍[微稍]?|大约|约)?\s*"
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mV|V)\s+"
    r"(?:below|under|less than|低于|低于)\s+(?:the\s+)?(?:base|Vb|基极)",
    re.I,
)
_VBE_RE = re.compile(
    r"VBE\s*[≈≃≅=]\s*(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mV|V)\b",
    re.I,
)
_DROP_RE = re.compile(
    r"(?:base[\-\s]*emitter|VBE|be\s+drop|发射结).{0,20}?(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mV|V)",
    re.I,
)


def check_vbe_claims(text: str, seed: dict) -> list[StepResult]:
    results = []
    # Fault writeups often state the abnormal VBE under the fault; do not
    # compare those to the healthy-bias gold VBE.
    if seed.get("circuit_kind") == "fault" or seed.get("type") == "fault":
        return results
    gold = seed.get("gold_values") or {}
    # expected VBE from gold Vb-Ve or conventional 0.7
    expected = 0.7
    if gold.get("Vb_v") is not None and gold.get("Ve_v") is not None:
        expected = float(gold["Vb_v"]) - float(gold["Ve_v"])
    for rx, label in ((_BELOW_RE, "below-base"), (_VBE_RE, "VBE"), (_DROP_RE, "BE-drop")):
        for m in rx.finditer(text):
            prefix = text[max(0, m.start() - 12):m.start()]
            # "Ve + VBE ≈ 1.85" or "Ve = Vb − VBE ≈ 2.34 − 0.7 = 1.64 V":
            # the number is Ve, not a VBE claim.
            if re.search(r"[+\-−–—]\s*$", prefix):
                continue
            if re.search(r"[=≈≃≅].*[=≈≃≅]", m.group(0)):
                continue
            val = float(m.group("val"))
            unit = (m.group("unit") or "V").lower()
            if unit == "mv":
                val /= 1000.0
            ok = within_tol(val, expected, rel=0.15, abs_tol=0.12)
            results.append(
                StepResult(
                    text=m.group(0),
                    claimed=val,
                    expected=expected,
                    unit="V",
                    ok=ok,
                    reason="" if ok else f"{label} claim {val:.3g} V vs expected {expected:.3g} V",
                )
            )
    return results


def check_final_against_gold(seed: dict, answer: str, explanation: str) -> list[StepResult]:
    gold = seed.get("gold_values") or {}
    if not gold:
        return []
    text = f"{answer}\n{explanation}"
    qs = parse_quantities(text)
    mapping = [
        ("f0_hz", "f", 0.08, "Hz"),
        ("Zin_ohm", "R", 0.12, "ohm"),
        ("L_h", "L", 0.12, "H"),
        ("C_f", "C", 0.15, "F"),
        ("C2_f", "C", 0.15, "F"),
        ("Vb_v", "V", 0.12, "V"),
        ("Ve_v", "V", 0.12, "V"),
        ("Vc_v", "V", 0.12, "V"),
        ("Ic_a", "I", 0.15, "A"),
    ]
    out = []
    for key, kind, tol, unit in mapping:
        if key not in gold:
            continue
        expected = float(gold[key])
        got = closest_value(qs, kind, expected)
        if got is None:
            # final missing is not an explanation-step error if not claimed
            continue
        ok = within_tol(got, expected, rel=tol, abs_tol=0.15 if kind == "V" else None)
        out.append(
            StepResult(
                text=f"final {key}",
                claimed=got,
                expected=expected,
                unit=unit,
                ok=ok,
                reason="" if ok else f"final {key} {got:.6g} vs gold {expected:.6g}",
            )
        )
    return out


def check_formula_substitution(seed: dict, text: str) -> list[StepResult]:
    """For LC/oscillator seeds, recompute f0 from stated L,C (or gold L,C) and compare claims."""
    gold = seed.get("gold_values") or {}
    kind = seed.get("circuit_kind")
    results = []
    if kind in {"lc_filter", "oscillator"} and gold.get("L_h") and (gold.get("Ceq_f") or gold.get("C_f")):
        L = float(gold["L_h"])
        C = float(gold.get("Ceq_f") or gold["C_f"])
        if kind == "oscillator" and gold.get("C_f") and gold.get("C2_f") and not gold.get("Ceq_f"):
            C = (gold["C_f"] * gold["C2_f"]) / (gold["C_f"] + gold["C2_f"])
        f_th = 1.0 / (2 * math.pi * math.sqrt(L * C))
        # any frequency claims in the explanation/answer
        freqs = [v for k, v in parse_quantities(text) if k == "f"]
        for fr in freqs:
            # skip obviously unrelated tiny/huge
            if fr < 1e3 or fr > 1e11:
                continue
            ok = within_tol(fr, f_th, rel=0.08)
            results.append(
                StepResult(
                    text=f"claimed frequency {fr:g} Hz",
                    claimed=fr,
                    expected=f_th,
                    unit="Hz",
                    ok=ok,
                    reason="" if ok else f"frequency {fr:.6g} vs closed-form {f_th:.6g}",
                )
            )
    if kind == "bias" and gold.get("Vb_v"):
        # Thevenin unloaded divider if we can read Vcc, Rb1, Rb2 from source
        src = seed.get("source_text") or ""
        m = re.search(
            r"Vcc\s*=\s*([0-9.]+)\s*V.*?Rb1\s*=\s*([0-9.eE+]+)\s*(?:ohm|Ω)?.*?Rb2\s*=\s*([0-9.eE+]+)",
            src,
            re.I | re.S,
        )
        if m:
            Vcc, Rb1, Rb2 = float(m.group(1)), float(m.group(2)), float(m.group(3))
            vth = Vcc * Rb2 / (Rb1 + Rb2)
            # claims of unloaded divider equal to Vcc*Rb2/(Rb1+Rb2)
            # already covered by equality chains; also flag if they say Vb equals unloaded Vth as the final Vb when loading matters
    return results


def strict_check(seed: dict, answer: str, explanation: str) -> dict:
    text = f"{answer or ''}\n{explanation or ''}"
    steps: list[StepResult] = []
    steps.extend(check_equality_chain(text))
    steps.extend(check_vbe_claims(text, seed))
    steps.extend(check_formula_substitution(seed, text))
    finals = check_final_against_gold(seed, answer or "", explanation or "")
    steps.extend(finals)
    # de-duplicate identical failing texts
    seen = set()
    uniq: list[StepResult] = []
    for s in steps:
        key = (s.text, s.claimed, s.expected, s.ok)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    failed = [s for s in uniq if s.ok is False]
    explanation_error = any(s.ok is False for s in uniq if not (s.text or "").startswith("final "))
    # A final-only mismatch is an answer error, also counted
    final_error = any(s.ok is False and (s.text or "").startswith("final ") for s in uniq)
    return {
        "steps": [asdict(s) for s in uniq],
        "n_steps": len(uniq),
        "n_failed": len(failed),
        "explanation_error": bool(explanation_error),
        "final_error": bool(final_error),
        "failed_reasons": [s.reason or s.text for s in failed],
    }
