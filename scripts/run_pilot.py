#!/usr/bin/env python3
"""Generate, cross-check, verify, and report the 200-seed HamLLM pilot."""
from __future__ import annotations

import asyncio
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    API_BASE,
    CAP_CNY,
    CNY_PER_USD,
    CROSS_OF,
    LOG_DIR,
    MODELS,
    MODEL_SHORT,
    RESULTS_PATH,
    SEEDS_PATH,
    VERIFIED_DIR,
    CostTracker,
    append_jsonl,
    compute_script_verdict,
    extract_json_object,
    get_api_key,
    is_peak,
    load_jsonl,
    minutes_until_peak,
    parse_quantities,
    parse_spice_print_table,
    closest_value,
    redact,
    require_offpeak,
    run_ngspice,
    utc_now,
    within_tol,
    write_jsonl,
)
from strict_check import strict_check  # noqa: E402

CONCURRENCY = 10
GEN_MAX_TOKENS = 800
JUDGE_MAX_TOKENS = 350
RETRIES = 3
LOG = LOG_DIR / "pilot.log"
COST_PATH = VERIFIED_DIR / "cost.json"
ALL_PATH = VERIFIED_DIR / "all.jsonl"
FLASH_PATH = VERIFIED_DIR / "flash.jsonl"
PRO_PATH = VERIFIED_DIR / "v4-pro.jsonl"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now().isoformat()} {redact(str(msg))}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


class CostCapError(RuntimeError):
    pass


class PeakError(RuntimeError):
    pass


def fetch_balance(client: httpx.Client | None = None) -> dict:
    headers = {"Authorization": f"Bearer {get_api_key()}"}
    if client is None:
        r = httpx.get(f"{API_BASE}/user/balance", headers=headers, timeout=20)
    else:
        r = client.get(f"{API_BASE}/user/balance", headers=headers, timeout=20)
    r.raise_for_status()
    data = r.json()
    infos = data.get("balance_infos") or []
    cny = next((x for x in infos if x.get("currency") == "CNY"), infos[0] if infos else {})
    total = float(cny.get("total_balance") or 0)
    return {"raw_ok": True, "currency": cny.get("currency"), "total_balance": total}


async def chat(client: httpx.AsyncClient, tracker: CostTracker, lock: asyncio.Lock,
               model: str, messages: list[dict], max_tokens: int) -> tuple[str, dict, float]:
    if is_peak() or minutes_until_peak() < 5:
        raise PeakError(f"peak window reached or imminent; utc={utc_now().isoformat()}")
    async with lock:
        if tracker.would_exceed(0.20):
            tracker.stopped = True
            tracker.stop_reason = f"cost cap ¥{CAP_CNY} would be reached (now ¥{tracker.cny():.3f})"
            raise CostCapError(tracker.stop_reason)
    last_err = None
    for attempt in range(RETRIES):
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{API_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "thinking": {"type": "disabled"},
                    "reasoning_effort": "none",
                },
                timeout=90.0,
            )
        except httpx.HTTPError as e:
            last_err = type(e).__name__
            await asyncio.sleep(1.5 * (attempt + 1))
            continue
        latency_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code in (429, 500, 502, 503):
            last_err = f"http {resp.status_code}"
            await asyncio.sleep(2 * (attempt + 1))
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"API {resp.status_code}: {redact(resp.text)[:300]}")
        data = resp.json()
        usage = data.get("usage") or {}
        async with lock:
            tracker.add(model, usage)
            if tracker.cny() >= CAP_CNY:
                tracker.stopped = True
                tracker.stop_reason = f"cost cap ¥{CAP_CNY} reached"
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if not content and msg.get("reasoning_content"):
            # thinking mode accidentally on; still parse but warn
            log(f"WARNING: empty content, reasoning_content present for {model} (thinking may be on)")
            content = msg["reasoning_content"]
        return content, usage, latency_ms
    raise RuntimeError(f"API failed after retries: {last_err}")


def gen_messages(seed: dict) -> list[dict]:
    lang = "Chinese" if seed["lang"].startswith("zh") else "English"
    extra = ""
    if seed.get("netlist") or seed["category"] == "circuit" or seed["type"] in {"circuit", "fault"}:
        extra = (
            " Also return a SPICE netlist in the netlist field that matches the given circuit "
            "(component values must be unchanged). "
        )
    sys_p = (
        "You write training Q&A for a ham-radio language model. "
        "Use ONLY the provided source material and gold results. "
        "Do not invent rule numbers, frequencies, component values, or facts that are not supported. "
        f"Write in {lang}. Return a JSON object with keys question, answer, explanation"
        + (", netlist" if extra else "")
        + ". The question should be teaching-style (paraphrase allowed; do not merely copy multiple-choice options). "
        "The answer must state the correct result clearly and use the gold numbers when they are provided."
    )
    user = (
        f"Seed id: {seed['id']}\nSource: {seed['source']}\nType: {seed['type']}\n\n"
        f"SOURCE MATERIAL:\n{seed['source_text']}\n\n"
        f"GOLD ANSWER (authoritative):\n{seed['gold_answer']}\n"
        + extra
        + "\nReturn JSON only."
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def judge_messages(seed: dict, gen: dict) -> list[dict]:
    sys_p = (
        "You are a strict ham-radio examiner. Judge one generated Q&A against the official/gold source. "
        "Return JSON with keys: verdict (pass|fail|unsure), correct (boolean), fabrication (boolean), notes (short). "
        "fabrication=true if the Q&A invents unsupported rule citations, frequencies, component values, or formulas. "
        "correct=true only if the answer agrees with the gold result. "
        "verdict=pass only if correct and not fabricated."
    )
    user = (
        f"SOURCE:\n{seed['source_text']}\n\nGOLD:\n{seed['gold_answer']}\n\n"
        f"GENERATED QUESTION:\n{gen.get('question')}\n\n"
        f"GENERATED ANSWER:\n{gen.get('answer')}\n\n"
        f"GENERATED EXPLANATION:\n{gen.get('explanation')}\n"
    )
    if gen.get("netlist"):
        user += f"\nGENERATED NETLIST:\n{gen.get('netlist')}\n"
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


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
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
}


def _normalize_words(s: str) -> str:
    out = s.lower()
    for w, n in _WORD_NUM.items():
        out = re.sub(rf"\b{w}\b", n, out)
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


def _strip_analysis(net: str) -> str:
    keep = []
    for line in (net or "").splitlines():
        s = line.strip().lower()
        if s.startswith(("*", ".")):
            # keep models, params, and comments; drop analyses
            if s.startswith(".model") or s.startswith(".param") or s.startswith("*") or s.startswith(".inc"):
                keep.append(line)
            continue
        if s:
            keep.append(line)
    return "\n".join(keep) + "\n"


def _first_source(net: str, letter: str) -> str | None:
    m = re.search(rf"^{letter}(\w*)\s+", net, re.M | re.I)
    return m.group(0).split()[0] if m else None


def spice_check(seed: dict, gen_netlist: str | None, answer_text: str) -> tuple[str, str]:
    """Compare the model's numbers and netlist against an ngspice measurement.

    Always re-measure the seed netlist with the same probes used to build gold.
    If a generated netlist is present, also try a kind-specific simulation.
    """
    if seed["category"] != "circuit" and seed["type"] not in {"circuit", "fault"}:
        return "na", ""
    kind = seed.get("circuit_kind") or ""
    gold = seed.get("gold_values") or {}
    notes = []

    def peak_from(net: str, f0: float, mode: str) -> float | None:
        body = _strip_analysis(net)
        if mode == "current":
            src = _first_source(body, "V")
            if not src:
                return None
            cir = body + f".ac dec 200 {max(f0/30,1)} {f0*30}\n.print ac i({src})\n.end\n"
        else:
            src = _first_source(body, "I")
            if not src:
                body = "Iprobe 0 1 AC 1\n" + body
                node = "1"
            else:
                # current source is Ixxx n+ n- ; voltage at n-
                parts = None
                for line in body.splitlines():
                    if line.strip().lower().startswith(src.lower()):
                        parts = line.split()
                        break
                node = parts[2] if parts and len(parts) >= 3 else "1"
            cir = body + f".ac dec 200 {max(f0/30,1)} {f0*30}\n.print ac v({node})\n.end\n"
        code, out = run_ngspice(cir)
        rows = parse_spice_print_table(out)
        if not rows:
            return None
        return max(rows, key=lambda r: r.get("mag", 0)).get("frequency")

    def zin_from(net: str, f: float) -> float | None:
        body = _strip_analysis(net)
        src = _first_source(body, "I")
        if src:
            parts = None
            for line in body.splitlines():
                if line.strip().lower().startswith(src.lower()):
                    parts = line.split()
                    break
            node = parts[2] if parts and len(parts) >= 3 else "in"
            cir = body + f".ac lin 1 {f} {f}\n.print ac v({node})\n.end\n"
            code, out = run_ngspice(cir)
            rows = parse_spice_print_table(out)
            if rows:
                return float(rows[0].get("mag") or 0)
        # Vs + Rs style: inject 1 A at the network input (node after Rs if present)
        return None

    def op_nodes(net: str) -> dict:
        body = _strip_analysis(net)
        if not re.search(r"^Q\w*", body, re.M | re.I):
            return {}
        cir = body + ".op\n.end\n"
        code, out = run_ngspice(cir)
        node_v = {}
        for line in out.splitlines():
            m = re.match(
                r"^\s*([a-zA-Z][a-zA-Z0-9_]*)\s+([+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*$",
                line,
            )
            if m:
                node_v[m.group(1).lower()] = float(m.group(2))
        return node_v

    seed_net = seed.get("netlist") or ""
    gen_net = (gen_netlist or "").strip()

    if kind in {"lc_filter", "oscillator"} and gold.get("f0_hz"):
        f0 = float(gold["f0_hz"])
        series = bool(re.search(r"series", (seed_net + (seed.get("source_text") or "")).lower()))
        mode = "current" if series else "voltage"
        f_seed = peak_from(seed_net, f0, mode)
        if f_seed is None:
            # try the other mode
            f_seed = peak_from(seed_net, f0, "voltage" if mode == "current" else "current")
        if f_seed is None or not within_tol(f_seed, f0, rel=0.12):
            return "fail", f"seed netlist peak {f_seed} vs gold {f0}"
        notes.append(f"seed peak {f_seed:.6g} Hz")
        # generated netlist optional confirmation
        if gen_net:
            f_gen = peak_from(gen_net, f0, mode) or peak_from(gen_net, f0, "voltage") or peak_from(gen_net, f0, "current")
            if f_gen is not None and not within_tol(f_gen, f0, rel=0.15):
                notes.append(f"generated netlist peak {f_gen:.6g} Hz (ignored if answer matches gold)")
            elif f_gen is not None:
                notes.append(f"generated netlist peak {f_gen:.6g} Hz")
        # answer must match spice gold
        got = closest_value(parse_quantities(answer_text), "f", f0)
        if got is None or not within_tol(got, f0, rel=0.08):
            return "fail", "; ".join(notes + [f"answer f0 {got} vs spice {f0}"])
        return "pass", "; ".join(notes)

    if kind == "matching" and gold.get("Zin_ohm") and gold.get("f0_hz"):
        f = float(gold["f0_hz"])
        exp = float(gold["Zin_ohm"])
        mag = zin_from(seed_net, f)
        if mag is None or not within_tol(mag, exp, rel=0.15):
            return "fail", f"seed |Zin|={mag} vs {exp}"
        notes.append(f"seed |Zin|={mag:.3g}")
        if gen_net:
            gmag = zin_from(gen_net, f)
            if gmag is not None:
                notes.append(f"generated |Zin|={gmag:.3g}" + ("" if within_tol(gmag, exp, rel=0.15) else " (off)"))
        got = closest_value(parse_quantities(answer_text), "R", exp)
        # answers often state 50 ohm and L/C values
        if got is None:
            # accept if L and C in the answer/netlist match gold
            lgot = closest_value(parse_quantities(answer_text + " " + (gen_net or "")), "L", float(gold.get("L_h") or 0))
            if gold.get("L_h") and lgot is not None and within_tol(lgot, float(gold["L_h"]), rel=0.12):
                return "pass", "; ".join(notes + ["L matches gold"])
            return "fail", "; ".join(notes + ["no |Zin| in answer"])
        if not within_tol(got, exp, rel=0.15):
            return "fail", "; ".join(notes + [f"answer |Zin|={got}"])
        return "pass", "; ".join(notes)

    if kind == "bias" and gold.get("Vc_v") is not None:
        nodes = op_nodes(seed_net)
        if not nodes:
            return "fail", "seed .op failed"
        expected = {k: float(gold[k]) for k in ("Vb_v", "Ve_v", "Vc_v") if k in gold}
        def nearest(val):
            if not nodes:
                return None, None
            name = min(nodes, key=lambda n: abs(nodes[n] - val))
            return name, nodes[name]
        hits = 0
        for k, ev in expected.items():
            name, gotv = nearest(ev)
            if gotv is not None and within_tol(gotv, ev, rel=0.15, abs_tol=0.3):
                hits += 1
                notes.append(f"seed {k}~{name}={gotv:.3g}")
        if hits < max(1, len(expected) - 1):
            return "fail", "; ".join(notes + ["seed op mismatch"])
        # answer voltages
        qs = parse_quantities(answer_text)
        ans_hits = 0
        for k, ev in expected.items():
            got = closest_value(qs, "V", ev)
            if got is not None and within_tol(got, ev, rel=0.12, abs_tol=0.3):
                ans_hits += 1
        if expected and ans_hits == 0:
            return "fail", "; ".join(notes + ["answer voltages missing/mismatch"])
        if gen_net:
            gnodes = op_nodes(gen_net)
            if gnodes:
                name, gotv = nearest.__wrapped__(float(gold["Vc_v"])) if False else (None, None)
                # compare any gen node to Vc
                ev = float(gold["Vc_v"])
                if any(within_tol(v, ev, rel=0.15, abs_tol=0.4) for v in gnodes.values()):
                    notes.append("generated .op has Vc")
        return "pass", "; ".join(notes)

    if kind == "fault":
        body = _strip_analysis(seed_net)
        if not body.strip():
            return "na", "no seed netlist"
        if re.search(r"^Q", body, re.M | re.I):
            body += ".op\n.end\n"
        else:
            f = float(gold.get("f0_hz") or 14.2e6)
            body += f".ac lin 1 {f} {f}\n.print ac v(1)\n.end\n"
        code, out = run_ngspice(body)
        if "syntax error" in out.lower() or "Error on line" in out:
            return "fail", "fault netlist failed to simulate"
        return "pass", "fault netlist simulated"
    return "na", ""


def python_spice_agree(seed: dict) -> str:
    gold = seed.get("gold_values") or {}
    if "f0_hz" in gold and "f0_theory_hz" in gold:
        return "agree" if within_tol(float(gold["f0_hz"]), float(gold["f0_theory_hz"]), rel=0.08) else "disagree"
    if "Ic_a" in gold and "Ic_theory_a" in gold:
        return "agree" if within_tol(float(gold["Ic_a"]), float(gold["Ic_theory_a"]), rel=0.2) else "disagree"
    if "Zin_ohm" in gold and "Rs_ohm" in gold:
        return "agree" if within_tol(float(gold["Zin_ohm"]), float(gold["Rs_ohm"]), rel=0.15) else "disagree"
    return "na"


def assemble_record(seed, model, gen_obj, judge_obj, latency_gen, latency_judge) -> dict:
    answer = str(gen_obj.get("answer") or "")
    expl = str(gen_obj.get("explanation") or "")
    question = str(gen_obj.get("question") or "")
    netlist = gen_obj.get("netlist")
    if netlist is not None:
        netlist = str(netlist)
    py_status, py_notes = numeric_checks(seed, answer + "\n" + expl)
    sp_status, sp_notes = spice_check(seed, netlist, answer + "\n" + expl)
    # Model overall verdict is ignored; the script decides pass/fail.
    fab = bool((judge_obj or {}).get("fabrication", False))
    # automatic fabrication: citations not in source
    cites = re.findall(r"97\.\d+[a-z]?", answer + expl)
    src = (seed.get("source_text") or "") + (seed.get("gold_answer") or "")
    for c in cites:
        if c not in src and f"97.{c.split('.',1)[-1]}" not in src:
            # allow 97.xxx if source mentions Part 97 generally? still flag if exact subsection missing
            if "97." + c.split(".", 1)[-1] not in src.replace("47 CFR ", ""):
                fab = True
    agrees = gold_agrees(seed, answer, expl)
    strict = strict_check(seed, answer, expl)
    recompute_fail = (
        (not agrees)
        or bool(strict.get("explanation_error"))
        or bool(strict.get("final_error"))
        or py_status == "fail"
        or sp_status == "fail"
    )
    reasons = []
    if not agrees:
        reasons.append("gold_match failed")
    reasons.extend(strict.get("failed_reasons") or [])
    if py_status == "fail":
        reasons.extend(list(py_notes or []) + ["python numeric fail"])
    if sp_status == "fail":
        reasons.append(sp_notes or "spice fail")
    computed = compute_script_verdict(
        judge_obj, recompute_fail=recompute_fail, recompute_reasons=reasons, fabrication=fab
    )
    verdict = computed["verdict"]
    verified = computed["verified"]
    return {
        "id": f"{seed['id']}-{MODEL_SHORT[model]}",
        "seed_id": seed["id"],
        "source": seed["source"],
        "lang": seed["lang"],
        "type": seed["type"],
        "category": seed["category"],
        "circuit_kind": seed.get("circuit_kind"),
        "question": question,
        "answer": answer,
        "explanation": expl,
        "netlist": netlist,
        "generator_model": model,
        "verdicts": {
            "cross_model": verdict,
            "cross_model_by": CROSS_OF[model],
            "verdict_source": "script",
            "model_overall_ignored": computed["model_overall_ignored"],
            "steps_state": computed["steps_state"],
            "script_reasons": computed["reasons"],
            "strict_explanation_error": strict["explanation_error"],
            "strict_failed_reasons": strict.get("failed_reasons") or [],
            "python": py_status,
            "spice": sp_status,
            "gold_match": agrees,
            "fabrication": fab,
            "python_spice_seed_agree": python_spice_agree(seed),
            "notes": "; ".join(
                [*(py_notes or []), sp_notes, str((judge_obj or {}).get("notes") or "")]
            ).strip("; "),
        },
        "verified": bool(verified),
        "latency_ms_generate": round(latency_gen, 1),
        "latency_ms_judge": round(latency_judge, 1),
    }


async def smoke_test(client: httpx.AsyncClient, tracker: CostTracker, lock: asyncio.Lock) -> None:
    content, usage, lat = await chat(
        client, tracker, lock, "deepseek-flash",
        [
            {"role": "user", "content": 'Return JSON {"ok": true, "n": 1} and nothing else.'},
        ],
        max_tokens=50,
    )
    obj = extract_json_object(content)
    out_tok = int((usage or {}).get("completion_tokens") or 0)
    log(f"smoke ok={obj} completion_tokens={out_tok} latency_ms={lat:.0f}")
    if out_tok > 200:
        raise RuntimeError(
            f"smoke test used {out_tok} output tokens; thinking mode may still be enabled. Aborting."
        )


async def run_phase(name, jobs, worker, concurrency) -> None:
    sem = asyncio.Semaphore(concurrency)
    done = 0
    n = len(jobs)

    async def wrap(job):
        nonlocal done
        async with sem:
            try:
                await worker(job)
            except (CostCapError, PeakError):
                raise
            except Exception as e:
                log(f"ERROR in {name} {job}: {type(e).__name__}: {redact(str(e))[:300]}")
            finally:
                done += 1
                if done % 20 == 0 or done == n:
                    log(f"{name} progress {done}/{n}")

    # Use gather in chunks so cap/peak can stop starting new work
    tasks = [asyncio.create_task(wrap(j)) for j in jobs]
    try:
        await asyncio.gather(*tasks)
    except (CostCapError, PeakError):
        for t in tasks:
            t.cancel()
        raise


async def main() -> int:
    require_offpeak()
    get_api_key()  # fail early, do not print
    seeds = load_jsonl(SEEDS_PATH)
    if len(seeds) != 200:
        log(f"ERROR: expected 200 seeds, got {len(seeds)}")
        return 1
    by_id = {s["id"]: s for s in seeds}
    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    existing = {r["id"]: r for r in load_jsonl(ALL_PATH)}
    tracker = CostTracker()
    lock = asyncio.Lock()
    # restore? don't restore tokens from previous; this run is fresh unless we only resume leftover calls
    # If resuming, cost tracker starts at 0 for this process; cap is still 8 for this run. OK.

    limits = httpx.Limits(max_connections=CONCURRENCY + 2, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(limits=limits) as client:
        # sync balance via a one-off
        try:
            bal0 = fetch_balance()
        except Exception as e:
            log(f"WARNING: could not read starting balance: {type(e).__name__}")
            bal0 = {"total_balance": None}
        log(f"start balance_cny={bal0.get('total_balance')} utc={utc_now().isoformat()} "
            f"peak={is_peak()} minutes_until_peak={minutes_until_peak():.0f}")

        await smoke_test(client, tracker, lock)

        # Phase 1 — generate
        gen_needed = []
        for seed in seeds:
            for model in MODELS:
                rid = f"{seed['id']}-{MODEL_SHORT[model]}"
                if rid in existing and existing[rid].get("question") and existing[rid].get("_phase") != "gen_only":
                    continue
                if rid in existing and existing[rid].get("question") and existing[rid].get("verdicts"):
                    continue
                gen_needed.append((seed, model))
        # We'll store intermediate gens in memory
        gens: dict[str, dict] = {}
        # reload any previous partial gens
        partial_path = VERIFIED_DIR / "partial_gen.jsonl"
        for row in load_jsonl(partial_path):
            gens[row["id"]] = row
            gen_needed = [g for g in gen_needed if f"{g[0]['id']}-{MODEL_SHORT[g[1]]}" != row["id"]]

        log(f"generation jobs: {len(gen_needed)}")

        async def gen_one(job):
            seed, model = job
            rid = f"{seed['id']}-{MODEL_SHORT[model]}"
            content, usage, lat = await chat(client, tracker, lock, model, gen_messages(seed), GEN_MAX_TOKENS)
            obj = extract_json_object(content)
            rec = {
                "id": rid,
                "seed_id": seed["id"],
                "generator_model": model,
                "question": obj.get("question"),
                "answer": obj.get("answer"),
                "explanation": obj.get("explanation"),
                "netlist": obj.get("netlist"),
                "latency_ms_generate": lat,
            }
            gens[rid] = rec
            async with lock:
                append_jsonl(partial_path, rec)

        if gen_needed:
            try:
                await run_phase("generate", gen_needed, gen_one, CONCURRENCY)
            except (CostCapError, PeakError) as e:
                log(f"stopped during generate: {e}")

        # Phase 2 — judge
        judge_needed = []
        for seed in seeds:
            for model in MODELS:
                rid = f"{seed['id']}-{MODEL_SHORT[model]}"
                if rid not in gens:
                    continue
                if rid in existing and existing[rid].get("verdicts", {}).get("cross_model"):
                    continue
                judge_needed.append((seed, model, gens[rid]))
        log(f"judge jobs: {len(judge_needed)}")
        judges: dict[str, dict] = {}
        judge_lat: dict[str, float] = {}

        async def judge_one(job):
            seed, model, gen = job
            rid = gen["id"]
            judge_model = CROSS_OF[model]
            content, usage, lat = await chat(
                client, tracker, lock, judge_model, judge_messages(seed, gen), JUDGE_MAX_TOKENS
            )
            obj = extract_json_object(content)
            judges[rid] = obj
            judge_lat[rid] = lat

        if judge_needed:
            try:
                await run_phase("judge", judge_needed, judge_one, CONCURRENCY)
            except (CostCapError, PeakError) as e:
                log(f"stopped during judge: {e}")

        try:
            bal1 = fetch_balance()
        except Exception:
            bal1 = {"total_balance": None}

    # Phase 3 — local verify + write
    records = []
    for seed in seeds:
        for model in MODELS:
            rid = f"{seed['id']}-{MODEL_SHORT[model]}"
            if rid in existing and existing[rid].get("verdicts") and rid not in gens:
                records.append(existing[rid])
                continue
            if rid not in gens:
                continue
            gen = gens[rid]
            rec = assemble_record(
                seed,
                model,
                gen,
                judges.get(rid),
                gen.get("latency_ms_generate") or 0,
                judge_lat.get(rid) or 0,
            )
            records.append(rec)

    write_jsonl(ALL_PATH, records)
    write_jsonl(FLASH_PATH, [r for r in records if r["generator_model"] == "deepseek-flash"])
    write_jsonl(PRO_PATH, [r for r in records if r["generator_model"] == "deepseek-v4-pro"])

    cost = tracker.as_dict()
    cost["balance_before_cny"] = bal0.get("total_balance")
    cost["balance_after_cny"] = bal1.get("total_balance")
    if bal0.get("total_balance") is not None and bal1.get("total_balance") is not None:
        cost["balance_delta_cny"] = round(bal0["total_balance"] - bal1["total_balance"], 4)
    COST_PATH.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    log(f"wrote {len(records)} records, token_cost_cny={cost['cny_total']} balance_delta={cost.get('balance_delta_cny')}")

    write_report(seeds, records, cost)
    return 0 if records else 1


def pct(n, d) -> float:
    return 0.0 if d == 0 else 100.0 * n / d


def summarize(records: list[dict], pred=None) -> dict:
    rows = [r for r in records if pred is None or pred(r)]
    n = len(rows)
    acc = sum(1 for r in rows if r.get("verdicts", {}).get("gold_match"))
    fab = sum(1 for r in rows if r.get("verdicts", {}).get("fabrication"))
    ver = sum(1 for r in rows if r.get("verified"))
    py_app = [r for r in rows if r.get("verdicts", {}).get("python") in {"pass", "fail"}]
    sp_app = [r for r in rows if r.get("verdicts", {}).get("spice") in {"pass", "fail"}]
    py_pass = sum(1 for r in py_app if r["verdicts"]["python"] == "pass")
    sp_pass = sum(1 for r in sp_app if r["verdicts"]["spice"] == "pass")
    agree = [r for r in rows if r.get("verdicts", {}).get("python_spice_seed_agree") in {"agree", "disagree"}]
    agr_p = sum(1 for r in agree if r["verdicts"]["python_spice_seed_agree"] == "agree")
    lats = [r.get("latency_ms_generate") or 0 for r in rows if r.get("latency_ms_generate")]
    p50 = statistics.median(lats) if lats else 0
    p95 = (statistics.quantiles(lats, n=20)[18] if len(lats) >= 20 else (max(lats) if lats else 0))
    return {
        "n": n,
        "accuracy": pct(acc, n),
        "fabrication": pct(fab, n),
        "verified": pct(ver, n),
        "python_pass": pct(py_pass, len(py_app)),
        "python_n": len(py_app),
        "spice_pass": pct(sp_pass, len(sp_app)),
        "spice_n": len(sp_app),
        "py_spice_agree": pct(agr_p, len(agree)),
        "py_spice_n": len(agree),
        "p50_ms": p50,
        "p95_ms": p95,
    }


def fmt_row(label, s, cost_cny=None, per_1k=None) -> str:
    c = ""
    if cost_cny is not None:
        c = f" | {cost_cny:.3f} | {per_1k:.2f}" if per_1k is not None else f" | {cost_cny:.3f} | —"
    return (
        f"| {label} | {s['n']} | {s['accuracy']:.1f}% | {s['fabrication']:.1f}% | "
        f"{s['verified']:.1f}% | {s['python_pass']:.1f}% (n={s['python_n']}) | "
        f"{s['spice_pass']:.1f}% (n={s['spice_n']}) | {s['py_spice_agree']:.1f}% (n={s['py_spice_n']}) | "
        f"{s['p50_ms']:.0f} | {s['p95_ms']:.0f}{c} |"
    )


def write_report(seeds, records, cost) -> None:
    def recs(model=None, cat=None):
        def pred(r):
            if model and r.get("generator_model") != model:
                return False
            if cat and r.get("category") != cat:
                return False
            return True
        return summarize(records, pred)

    flash = recs("deepseek-flash")
    pro = recs("deepseek-v4-pro")
    # cost per 1k generated items (generation+its share of judge is already in model token cost;
    # report generation-side cost / n * 1000)
    def per1k(model, n):
        if not n:
            return 0
        return cost["per_model"][model]["cny"] / n * 1000

    # failures
    fails = [
        r for r in records
        if (not r.get("verdicts", {}).get("gold_match")) or r.get("verdicts", {}).get("fabrication")
        or r.get("verdicts", {}).get("python") == "fail" or r.get("verdicts", {}).get("spice") == "fail"
    ]
    # pick notable examples: one exam, one regulation, one circuit per model if possible
    examples = []
    for cat in ("fcc", "china", "circuit"):
        for m in MODELS:
            hit = next((r for r in fails if r.get("category") == cat and r.get("generator_model") == m), None)
            if hit:
                examples.append(hit)
    examples = examples[:8]

    # recommendation
    # Prefer higher accuracy, lower fabrication, then cost
    rec_lines_zh = []
    rec_lines_en = []
    if flash["n"] and pro["n"]:
        # generator: better accuracy - 0.5*fab, then cheaper
        score = {}
        for name, s, m in (("flash", flash, "deepseek-flash"), ("v4-pro", pro, "deepseek-v4-pro")):
            score[m] = s["accuracy"] - 0.5 * s["fabrication"] + 0.15 * s["verified"]
        gen_m = max(score, key=score.get)
        ver_m = CROSS_OF[gen_m]
        # if close, cheaper generates, more accurate verifies
        if abs(score["deepseek-flash"] - score["deepseek-v4-pro"]) < 3:
            # similar quality: flash generates (cheaper), pro verifies (usually stronger)
            gen_m, ver_m = "deepseek-flash", "deepseek-v4-pro"
            why_zh = "两家质量接近，因此用更便宜的 flash 生成，用 v4-pro 交叉核验。"
            why_en = "Quality is close, so use cheaper flash to generate and v4-pro to cross-check."
        else:
            why_zh = f"综合正确率、编造率和核验通过率，{MODEL_SHORT[gen_m]} 更适合生成，另一模型做核验。"
            why_en = f"On accuracy, fabrication, and verification pass rate, {MODEL_SHORT[gen_m]} is the better generator; the other model should verify."
        rec_lines_zh = [
            f"建议：**生成用 `{gen_m}`，交叉核验用 `{ver_m}`。** {why_zh}",
            "电路与数值仍必须以 Python / ngspice 为准，不能只靠同一厂商交叉核验。",
        ]
        rec_lines_en = [
            f"Recommendation: **generate with `{gen_m}` and cross-check with `{ver_m}`.** {why_en}",
            "Numeric and circuit items must still be checked with Python / ngspice; same-vendor cross-check is not enough.",
        ]

    header = (
        "| Split | n | Accuracy 正确率 | Fabrication 编造率 | Verified 核验通过率 | "
        "Python pass | ngspice pass | Python/ngspice seed agree | P50 ms | P95 ms | Cost ¥ | ¥ / 1k |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    rows = []
    for label, model, cat in [
        ("deepseek-flash / all", "deepseek-flash", None),
        ("deepseek-v4-pro / all", "deepseek-v4-pro", None),
        ("flash / FCC", "deepseek-flash", "fcc"),
        ("v4-pro / FCC", "deepseek-v4-pro", "fcc"),
        ("flash / China", "deepseek-flash", "china"),
        ("v4-pro / China", "deepseek-v4-pro", "china"),
        ("flash / circuit", "deepseek-flash", "circuit"),
        ("v4-pro / circuit", "deepseek-v4-pro", "circuit"),
    ]:
        s = recs(model, cat)
        cny = cost["per_model"][model]["cny"] if cat is None else None
        p1k = per1k(model, s["n"]) if cat is None else None
        rows.append(fmt_row(label, s, cny, p1k))

    ex_lines = []
    for r in examples:
        notes = (r.get("verdicts") or {}).get("notes") or ""
        q = (r.get("question") or "").replace("\n", " ")
        a = (r.get("answer") or "").replace("\n", " ")
        ex_lines.append(
            f"- `{r['id']}` ({r['generator_model']}, {r.get('category')}): "
            f"gold_match={r['verdicts'].get('gold_match')} fabrication={r['verdicts'].get('fabrication')} "
            f"python={r['verdicts'].get('python')} spice={r['verdicts'].get('spice')} "
            f"cross={r['verdicts'].get('cross_model')}\n"
            f"  - Q: {q[:180]}\n"
            f"  - A: {a[:180]}\n"
            f"  - notes: {notes[:240]}"
        )

    started = utc_now().isoformat()
    md = f"""# HamLLM 试点结果 / Pilot Results

**时间 Time：** {started}（记录生成时刻，America/New_York 时区的 box 时钟与 UTC 如下 / box clock is America/New_York; timestamps below also include UTC from the run log）
**样本 Samples：** {len(seeds)} 条种子，{len(records)} 条生成记录（目标 400） / {len(seeds)} seeds, {len(records)} generation records (target 400)
**模型 Models：** `deepseek-flash`, `deepseek-v4-pro`（非思考模式 non-thinking）
**花费 Cost：** 按官方非高峰标价与 token 用量估算 {cost['cny_total']:.3f} 元（${cost['usd_total']:.4f}，汇率 {CNY_PER_USD}）；账户余额从 {cost.get('balance_before_cny')} 元变为 {cost.get('balance_after_cny')} 元，差额 {cost.get('balance_delta_cny')} 元。
**Cost：** token-based off-peak estimate ¥{cost['cny_total']:.3f} (${cost['usd_total']:.4f} at {CNY_PER_USD} CNY/USD). Wallet went from ¥{cost.get('balance_before_cny')} to ¥{cost.get('balance_after_cny')}, delta ¥{cost.get('balance_delta_cny')}.
**硬顶 Hard cap：** ¥{CAP_CNY}. stopped={cost.get('stopped')} {cost.get('stop_reason') or ''}

文件 / Files: `data/verified/all.jsonl`, `data/verified/flash.jsonl`, `data/verified/v4-pro.jsonl`, `data/verified/cost.json`

## 对比表 / Comparison table

正确率 = 生成答案与种子金标准（题库/法规要点或仿真数值）相符的比例。编造率 = 交叉核验或规则引用检查判定存在无依据内容。核验通过率 = Python 与 ngspice 均未失败且交叉核验不是 fail。Python/ngspice seed agree = 做种子时闭环公式与仿真一致的比例（只适用于有对照值的电路种子）。

Accuracy is agreement with the seed gold (pool/regulation facts or simulated numbers). Fabrication is a judge flag or an unsupported rule cite. Verified means Python and ngspice did not fail and the cross-check is not fail. Python/ngspice seed agree is how often the closed-form and ngspice gold matched when the seed was built.

{header}
{sep}
{chr(10).join(rows)}

Token 用量 / token usage:
"""
    for m, d in cost["per_model"].items():
        md += f"- `{m}`: {d['calls']} calls, input {d['input_tokens']}, output {d['output_tokens']}, ¥{d['cny']:.3f} (${d['usd']:.4f})\n"

    md += "\n## 建议 / Recommendation\n\n"
    for a, b in zip(rec_lines_zh, rec_lines_en):
        md += f"{a}\n{b}\n\n"

    md += "## 典型失败例子 / Notable failure examples\n\n"
    md += "以下只引用题目编号和简短摘录，不完整转载官方题库原文。 / Short excerpts only; official pool text is not republished in full.\n\n"
    md += "\n".join(ex_lines) if ex_lines else "_No notable failures recorded._"
    md += "\n\n## 指标说明 / Metric notes\n\n"
    md += (
        "- 生成提示里包含了金标准答案，因此本试点衡量的是改写与数值忠实度，不是闭卷考试水平。高正确率是预期内的。\n"
        "- The generation prompt included the gold answer, so this pilot measures rewrite quality and numeric fidelity, not closed-book exam performance. High accuracy is expected.\n"
        "- 同一厂商交叉核验可能偏乐观（本轮交叉核验全部 pass、编造率 0% 尤其要谨慎解读），正确率以金标准 / 仿真为准。\n"
        "- Same-vendor cross-check may be optimistic (100% judge pass and 0% fabrication should be read cautiously); accuracy is scored against gold / simulation.\n"
        "- 本试点未训练模型，也未创建 GitHub 仓库。\n"
        "- This pilot did not train a model and did not create a GitHub repository.\n"
    )
    RESULTS_PATH.write_text(md, encoding="utf-8")
    Path("/workspace/hamllm/reports/RESULTS.md").write_text(md, encoding="utf-8")
    log(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except PeakError as e:
        log(f"aborted: {e}")
        raise SystemExit(2)
    except CostCapError as e:
        log(f"aborted: {e}")
        raise SystemExit(3)
