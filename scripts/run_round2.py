#!/usr/bin/env python3
"""HamLLM pilot round 2: flash generates, v4-pro judges step-by-step, strict local checks.

Open-book: all 200 seeds (gold given).
Closed-book: 50 seeds (gold withheld from the generator).
Hard cap ¥4. Off-peak only. Non-thinking. Never log the API key.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402  (checkout this script lives in)
from model_contradiction import RUNNER_DEFAULT_CAP_CNY, install_runner_client  # noqa: E402
from common import (  # noqa: E402
    API_BASE,
    CNY_PER_USD,
    LOG_DIR,
    RESULTS_PATH,
    SEEDS_PATH,
    CostTracker,
    append_jsonl,
    compute_script_verdict,
    extract_json_object,
    get_api_key,
    is_peak,
    load_jsonl,
    minutes_until_peak,
    redact,
    require_offpeak,
    si_farad,
    si_freq,
    si_henry,
    utc_now,
    write_jsonl,
)
from strict_check import strict_check  # noqa: E402

GEN_MODEL = "deepseek-flash"
JUDGE_MODEL = "deepseek-v4-pro"
CONCURRENCY = 8
GEN_MAX_TOKENS = 2000
JUDGE_MAX_TOKENS = 1200
RETRIES = 3
CAP_CNY = 4.0

R2_DIR = ROOT / "data/verified/round2"
OPEN_PATH = R2_DIR / "open.jsonl"
CLOSED_PATH = R2_DIR / "closed.jsonl"
COST_PATH = R2_DIR / "cost.json"
PARTIAL_PATH = R2_DIR / "partial.jsonl"
JUDGE_PARTIAL_PATH = R2_DIR / "partial_judges.jsonl"
COST_RUNNING_PATH = R2_DIR / "cost_running.json"
START_BAL_PATH = R2_DIR / "start_balance.json"
LOG = LOG_DIR / "round2.log"
CLOSED_IDS_PATH = R2_DIR / "closed_seed_ids.json"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now().isoformat()} {redact(str(msg))}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def job_label(job) -> str:
    try:
        if isinstance(job, tuple) and job:
            mode = job[0]
            seed = job[1] if len(job) > 1 and isinstance(job[1], dict) else {}
            return f"{mode}:{seed.get('id', '?')}"
        if isinstance(job, dict):
            return str(job.get("id") or job)
        return str(job)
    except Exception:
        return "?"


def _repair_truncated_json(text: str) -> dict | None:
    """Best-effort close of a truncated JSON object (common when max_tokens cuts output)."""
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    s = text[start:]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    def scan(src: str):
        in_str = False
        escape = False
        last_safe = None
        i, n = 0, len(src)
        while i < n:
            ch = src[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch.isspace():
                i += 1
                continue
            if ch == "{":
                pass
            elif ch == "[":
                pass
            elif ch in "}]":
                last_safe = i + 1
            elif ch == ",":
                last_safe = i
            elif ch in "tfn":
                matched = False
                for lit in ("true", "false", "null"):
                    if src.startswith(lit, i):
                        i += len(lit)
                        last_safe = i
                        matched = True
                        break
                if not matched:
                    break
                continue
            elif ch == "-" or ch.isdigit():
                j = i + 1
                while j < n and src[j] in "0123456789.eE+-":
                    j += 1
                if j == n:
                    break
                last_safe = j
                i = j
                continue
            i += 1
        return last_safe

    last_safe = scan(s)
    if last_safe is None:
        return None
    chunk = s[:last_safe].rstrip()
    if chunk.endswith(","):
        chunk = chunk[:-1]
    in_str = False
    escape = False
    stack: list[str] = []
    for ch in chunk:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack and stack[-1] == ch:
            stack.pop()
    if in_str:
        chunk += '"'
        # unfinished string was likely an incomplete key or value; drop back to last safe comma
        # already truncated at last_safe, so just close the string and objects
    chunk += "".join(reversed(stack))
    try:
        obj = json.loads(chunk)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def extract_json_lenient(text: str) -> dict:
    try:
        return extract_json_object(text)
    except (ValueError, json.JSONDecodeError):
        pass
    raw = (text or "").strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    repaired = re.sub(r",\s*([}\]])", r"\1", raw)
    start = repaired.find("{")
    end = repaired.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(repaired[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    obj = _repair_truncated_json(raw)
    if obj is not None:
        return obj
    raise ValueError("no JSON object in model output")


def save_running_cost(tracker: CostTracker) -> None:
    COST_RUNNING_PATH.write_text(json.dumps(tracker.as_dict(), indent=2), encoding="utf-8")


def load_running_cost(tracker: CostTracker) -> None:
    if not COST_RUNNING_PATH.exists():
        return
    try:
        data = json.loads(COST_RUNNING_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    per = data.get("per_model") or {}
    for m, row in per.items():
        if m not in tracker.input_tokens:
            continue
        tracker.input_tokens[m] = int(row.get("input_tokens") or 0)
        tracker.output_tokens[m] = int(row.get("output_tokens") or 0)
        tracker.calls[m] = int(row.get("calls") or 0)
    log(f"resumed cost tracker at ¥{tracker.cny():.4f} from {COST_RUNNING_PATH.name}")


class CostCapError(RuntimeError):
    pass


class PeakError(RuntimeError):
    pass


def fetch_balance() -> dict:
    r = httpx.get(
        f"{API_BASE}/user/balance",
        headers={"Authorization": f"Bearer {get_api_key()}"},
        timeout=20,
    )
    r.raise_for_status()
    data = r.json()
    infos = data.get("balance_infos") or []
    cny = next((x for x in infos if x.get("currency") == "CNY"), infos[0] if infos else {})
    return {"currency": cny.get("currency"), "total_balance": float(cny.get("total_balance") or 0)}


async def chat(client: httpx.AsyncClient, tracker: CostTracker, lock: asyncio.Lock,
               model: str, messages: list[dict], max_tokens: int) -> tuple[str, dict, float]:
    if is_peak() or minutes_until_peak() < 5:
        raise PeakError(f"peak window reached; utc={utc_now().isoformat()}")
    async with lock:
        if tracker.would_exceed(0.20):
            tracker.stopped = True
            tracker.stop_reason = f"cost cap ¥{tracker.cap_cny} would be reached (now ¥{tracker.cny():.3f})"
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
            save_running_cost(tracker)
            if tracker.cny() >= tracker.cap_cny:
                tracker.stopped = True
                tracker.stop_reason = f"cost cap ¥{tracker.cap_cny} reached"
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if not content and msg.get("reasoning_content"):
            log(f"WARNING: empty content, reasoning_content present for {model}")
            content = msg["reasoning_content"]
        return content, usage, latency_ms
    raise RuntimeError(f"API failed after retries: {last_err}")


async def chat_json(client, tracker, lock, model, messages, max_tokens):
    last_err = None
    last_content = ""
    last_usage = {}
    last_lat = 0.0
    for attempt in range(RETRIES):
        content, usage, lat = await chat(client, tracker, lock, model, messages, max_tokens)
        last_content, last_usage, last_lat = content, usage, lat
        try:
            return extract_json_lenient(content), usage, lat
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            log(f"JSON parse fail attempt {attempt+1}/{RETRIES}: {redact(str(e)[:160])} "
                f"snippet={redact((content or '')[:220])}")
            await asyncio.sleep(0.4 * (attempt + 1))
    raise ValueError(
        f"no JSON after retries: {last_err}; snippet={redact((last_content or '')[:220])}"
    )


def strip_gold_from_exam(source_text: str) -> str:
    text = re.sub(r"\nCorrect choice:.*", "", source_text, flags=re.S)
    text = re.sub(r"\n正确答案：.*", "", text, flags=re.S)
    return text.strip()


def closed_book_material(seed: dict) -> str:
    """Source shown to the generator with gold results removed."""
    kind = seed.get("circuit_kind")
    g = seed.get("gold_values") or {}
    if seed["type"] == "exam":
        return strip_gold_from_exam(seed["source_text"])
    if seed["type"] == "regulation":
        # Ask a knowledge question; do not paste the gold summary.
        lang_hint = "中文" if seed["lang"].startswith("zh") else "English"
        return (
            f"Answer this amateur-radio regulation question from knowledge, in {lang_hint}. "
            f"Do not invent section numbers.\n"
            f"Write a teaching-style question and the correct answer.\n"
            f"Topic/id: {seed.get('source_id')} — {seed.get('source', '')}\n"
            f"The official gold answer is withheld. Cover the same point the official rule tests."
        )
    # circuits / faults: give components and the asked quantity, not computed gold
    if kind == "lc_filter":
        typ = "series" if "series" in (seed.get("source_text") or "").lower() else "parallel"
        return (
            f"A {typ} LC circuit has L={si_henry(float(g['L_h']))}, C={si_farad(float(g['C_f']))}. "
            f"Compute the resonant frequency f0=1/(2*pi*sqrt(L*C)). "
            f"Show every arithmetic substitution. Return a matching SPICE netlist."
        )
    if kind == "matching":
        return (
            f"Design a matching network from Rs={g.get('Rs_ohm')} ohm to RL={g.get('RL_ohm')} ohm "
            f"at f={si_freq(float(g['f0_hz']))}. Use a low-pass L-section or pi-section as appropriate. "
            f"Compute L, C, and expected |Zin|. Show every step. Return a SPICE netlist."
        )
    if kind == "bias":
        src = seed.get("source_text") or ""
        # Keep the component list; drop computed operating-point numbers.
        src = re.split(r"Closed-form|ngspice|\.op \(model", src, maxsplit=1)[0].strip()
        src = re.sub(r"Use the ngspice values as gold\.?", "", src).strip()
        return (
            f"{src}\nCompute Vb, Ve, Vc, and Ic. Show the Thevenin steps and every numeric substitution. "
            f"Do not assume a precomputed answer. Return a SPICE netlist."
        )
    if kind == "oscillator":
        src = seed.get("source_text") or ""
        src = re.split(r"Closed-form|ngspice tank peak", src, maxsplit=1)[0].strip()
        return f"{src}\nCompute f0 and show every arithmetic step. Return a SPICE netlist."
    if kind == "fault":
        # Fault prompts describe the symptom; that is the question. Do not add the diagnosis.
        return (
            "Diagnose the fault from the symptoms only. The correct diagnosis is withheld.\n"
            + seed["source_text"]
        )
    return strip_gold_from_exam(seed.get("source_text") or "")


def open_book_messages(seed: dict) -> list[dict]:
    lang = "Chinese" if seed["lang"].startswith("zh") else "English"
    extra = (
        " Also return a SPICE netlist in `netlist` (component values unchanged)."
        if seed["category"] == "circuit" or seed["type"] in {"circuit", "fault"}
        else ""
    )
    sys_p = (
        "You write training Q&A for a ham-radio language model. "
        "Use ONLY the provided source and gold results. Do not invent rule numbers or values. "
        f"Write in {lang}. Return JSON with keys question, answer, explanation"
        + (", netlist" if extra else "")
        + ". Paraphrase; do not merely copy multiple-choice options. "
        "In the explanation, show EVERY numeric substitution and intermediate result "
        "(unit conversions, products, square roots, voltages). The gold numbers are authoritative. Keep the JSON complete and compact; do not truncate."
    )
    user = (
        f"Seed: {seed['id']}\nSource: {seed['source']}\n\n"
        f"SOURCE MATERIAL:\n{seed['source_text']}\n\n"
        f"GOLD ANSWER (authoritative):\n{seed['gold_answer']}\n"
        + extra
        + "\nReturn JSON only."
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def closed_book_messages(seed: dict) -> list[dict]:
    lang = "Chinese" if seed["lang"].startswith("zh") else "English"
    extra = (
        " Also return a SPICE netlist in `netlist`."
        if seed["category"] == "circuit" or seed["type"] in {"circuit", "fault"}
        else ""
    )
    sys_p = (
        "You write training Q&A for a ham-radio language model. "
        "The official final answer is withheld; you must compute or recall it yourself. "
        "Do not invent unsupported rule numbers. "
        f"Write in {lang}. Return JSON with keys question, answer, explanation"
        + (", netlist" if extra else "")
        + ". In the explanation, show EVERY numeric substitution and intermediate result. Keep the JSON complete and compact; do not truncate."
    )
    user = (
        f"Seed: {seed['id']}\nType: {seed['type']}\n\n"
        f"MATERIAL (gold answer withheld):\n{closed_book_material(seed)}\n"
        + extra
        + "\nReturn JSON only."
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def judge_messages(seed: dict, gen: dict) -> list[dict]:
    sys_p = (
        "You are a strict ham-radio examiner. Check EVERY reasoning step, not just the final answer. "
        "Recompute intermediate arithmetic. Flag a step as fail if a substitution, conversion, "
        "square root, voltage drop, or formula is wrong, even if the final answer is right. "
        "Return compact JSON only (do NOT write an overall verdict or final_correct; "
        "the script will compute those from your steps): "
        '{"fabrication":bool,'
        '"steps":[{"step":"<=8 word label","verdict":"pass|fail","reason":"<=8 words"}],'
        '"notes":"<=20 words"}. '
        "At most 8 steps. Do not paste long equations or repeat the whole explanation. Finish the JSON."
    )
    gold_vals = seed.get("gold_values") or {}
    user = (
        f"GOLD ANSWER: {seed['gold_answer']}\n"
        f"GOLD VALUES: {json.dumps(gold_vals, ensure_ascii=False)}\n\n"
        f"QUESTION: {gen.get('question')}\n"
        f"ANSWER: {gen.get('answer')}\n"
        f"EXPLANATION: {gen.get('explanation')}\n"
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def pick_closed_seeds(seeds: list[dict], n: int = 50) -> list[dict]:
    rng = random.Random(20261120)
    must_ids = {"ckt-lc_filter-01", "ckt-bias-17"}
    must = [s for s in seeds if s["id"] in must_ids]
    fcc = [s for s in seeds if s["category"] == "fcc" and s["id"] not in must_ids]
    china = [s for s in seeds if s["category"] == "china" and s["id"] not in must_ids]
    ckt = [s for s in seeds if s["category"] == "circuit" and s["id"] not in must_ids]
    rng.shuffle(fcc)
    rng.shuffle(china)
    rng.shuffle(ckt)
    picked = must + fcc[:20] + china[:10] + ckt[:18]
    # If short, fill from leftovers
    have = {s["id"] for s in picked}
    rest = [s for s in seeds if s["id"] not in have]
    rng.shuffle(rest)
    picked += rest[: max(0, n - len(picked))]
    return picked[:n]


from common import score_record  # noqa: E402


def assemble(seed: dict, gen: dict, judge: dict | None, mode: str,
             lat_g: float, lat_j: float) -> dict:
    answer = str(gen.get("answer") or "")
    expl = str(gen.get("explanation") or "")
    # Model overall fields are kept for audit only; they do not decide the verdict.
    judge_expl_err = bool((judge or {}).get("explanation_error", False))
    steps = (judge or {}).get("steps") or []
    scored = score_record(
        seed, answer, expl, str(gen.get("question") or ""), judge,
    )
    agrees = scored["agrees"]
    py, py_notes = scored["python"], scored["python_notes"]
    fab = scored["fabrication"]
    strict = scored["strict"]
    computed = scored["computed"]
    verdict = scored["verdict"]
    verified = scored["verified"]
    return {
        "id": f"{seed['id']}-flash-{mode}",
        "seed_id": seed["id"],
        "source": seed["source"],
        "lang": seed["lang"],
        "type": seed["type"],
        "category": seed["category"],
        "circuit_kind": seed.get("circuit_kind"),
        "mode": mode,
        "question": gen.get("question") or "",
        "answer": answer,
        "explanation": expl,
        "netlist": gen.get("netlist"),
        "generator_model": GEN_MODEL,
        "judge_model": JUDGE_MODEL,
        "verdicts": {
            "cross_model": verdict,
            "cross_model_by": JUDGE_MODEL,
            "verdict_source": "script",
            "model_overall_ignored": computed["model_overall_ignored"],
            "steps_state": computed["steps_state"],
            "script_reasons": scored["script_reasons"],
            "audit_reasons": scored["audit_reasons"],
            "model_check": scored.get("model_contradiction"),
            "fabricated_citations": scored["fake_cites"],
            "gold_policy": scored["gold_policy"],
            "judge_final_correct": (judge or {}).get("final_correct"),
            "judge_explanation_error": judge_expl_err,
            "judge_steps": steps,
            "python": py,
            "gold_match": agrees,
            "fabrication": fab,
            "strict_explanation_error": strict["explanation_error"],
            "strict_final_error": strict["final_error"],
            "strict_failed_reasons": strict["failed_reasons"],
            "strict_steps": strict["steps"],
            "notes": "; ".join(
                [*(py_notes or []), str((judge or {}).get("notes") or "")]
            ).strip("; "),
        },
        "verified": bool(verified),
        "latency_ms_generate": round(lat_g, 1),
        "latency_ms_judge": round(lat_j, 1),
    }


async def run_jobs(name, jobs, worker, concurrency) -> None:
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
                log(f"ERROR in {name} {job_label(job)}: "
                    f"{type(e).__name__}: {redact(str(e))[:300]}")
            finally:
                done += 1
                if done % 20 == 0 or done == n:
                    log(f"{name} progress {done}/{n}")

    tasks = [asyncio.create_task(wrap(j)) for j in jobs]
    try:
        await asyncio.gather(*tasks)
    except (CostCapError, PeakError):
        for t in tasks:
            t.cancel()
        raise


async def main() -> int:
    require_offpeak()
    get_api_key()
    # Round 7: the model contradiction check is mandatory for regulation records.
    install_runner_client(cap_cny=RUNNER_DEFAULT_CAP_CNY, log_dir=R2_DIR / "model_check")
    seeds = load_jsonl(SEEDS_PATH)
    if len(seeds) != 200:
        log(f"ERROR: expected 200 seeds, got {len(seeds)}")
        return 1
    by_id = {s["id"]: s for s in seeds}
    R2_DIR.mkdir(parents=True, exist_ok=True)
    closed_seeds = pick_closed_seeds(seeds, 50)
    CLOSED_IDS_PATH.write_text(
        json.dumps([s["id"] for s in closed_seeds], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log(f"closed-book seeds: {len(closed_seeds)} including "
        f"{'ckt-lc_filter-01' in [s['id'] for s in closed_seeds]}, "
        f"{'ckt-bias-17' in [s['id'] for s in closed_seeds]}")

    tracker = CostTracker(cap_cny=CAP_CNY)
    load_running_cost(tracker)
    lock = asyncio.Lock()
    # resume support
    gens: dict[str, dict] = {}
    for row in load_jsonl(PARTIAL_PATH):
        gens[row["id"]] = row

    if START_BAL_PATH.exists():
        try:
            bal0 = json.loads(START_BAL_PATH.read_text(encoding="utf-8"))
            log(f"reusing saved start balance_cny={bal0.get('total_balance')}")
        except (OSError, json.JSONDecodeError):
            bal0 = None
    else:
        bal0 = None
    if not bal0 or bal0.get("total_balance") is None:
        try:
            bal0 = fetch_balance()
            START_BAL_PATH.write_text(json.dumps(bal0, indent=2), encoding="utf-8")
        except Exception as e:
            log(f"WARNING: starting balance failed: {type(e).__name__}")
            bal0 = {"total_balance": None}
    log(f"start balance_cny={bal0.get('total_balance')} cap={CAP_CNY} "
        f"peak={is_peak()} minutes_until_peak={minutes_until_peak():.0f} "
        f"spent_so_far=¥{tracker.cny():.4f}")

    limits = httpx.Limits(max_connections=CONCURRENCY + 2, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(limits=limits) as client:
        # smoke (skip on resume once thinking-off was already confirmed)
        if not gens:
            content, usage, lat = await chat(
                client, tracker, lock, GEN_MODEL,
                [{"role": "user", "content": 'Return JSON {"ok": true, "n": 2} and nothing else.'}],
                50,
            )
            obj = extract_json_lenient(content)
            out_tok = int((usage or {}).get("completion_tokens") or 0)
            log(f"smoke ok={obj} completion_tokens={out_tok} latency_ms={lat:.0f}")
            if out_tok > 200:
                raise RuntimeError(f"smoke used {out_tok} output tokens; thinking may be on")
        else:
            log(f"skip smoke; resuming with {len(gens)} saved generations")

        # jobs: prioritize known seeds, then closed-book, then remaining open-book
        open_jobs = [("open", s) for s in seeds]
        closed_jobs = [("closed", s) for s in closed_seeds]

        def prio(item):
            mode, s = item
            if s["id"] in {"ckt-lc_filter-01", "ckt-bias-17"}:
                return (0, 0 if mode == "open" else 1, s["id"])
            if mode == "closed":
                return (1, 0, s["id"])
            return (2, 0, s["id"])

        all_gen = sorted(open_jobs + closed_jobs, key=prio)
        needed = []
        for mode, s in all_gen:
            rid = f"{s['id']}-flash-{mode}"
            if rid in gens and gens[rid].get("answer"):
                continue
            needed.append((mode, s))
        log(f"generation jobs: {len(needed)}")

        async def gen_one(job):
            mode, seed = job
            rid = f"{seed['id']}-flash-{mode}"
            msgs = open_book_messages(seed) if mode == "open" else closed_book_messages(seed)
            obj, usage, lat = await chat_json(client, tracker, lock, GEN_MODEL, msgs, GEN_MAX_TOKENS)
            rec = {
                "id": rid,
                "seed_id": seed["id"],
                "mode": mode,
                "generator_model": GEN_MODEL,
                "question": obj.get("question"),
                "answer": obj.get("answer"),
                "explanation": obj.get("explanation"),
                "netlist": obj.get("netlist"),
                "latency_ms_generate": lat,
            }
            gens[rid] = rec
            async with lock:
                append_jsonl(PARTIAL_PATH, rec)

        try:
            if needed:
                await run_jobs("generate", needed, gen_one, CONCURRENCY)
        except (CostCapError, PeakError) as e:
            log(f"stopped during generate: {e}")

        # judges
        judges: dict[str, dict] = {}
        judge_lat: dict[str, float] = {}
        for row in load_jsonl(JUDGE_PARTIAL_PATH):
            if row.get("id") and row.get("judge"):
                judges[row["id"]] = row["judge"]
                judge_lat[row["id"]] = row.get("latency_ms_judge") or 0
        already = {r["id"] for r in load_jsonl(OPEN_PATH) + load_jsonl(CLOSED_PATH) if r.get("verdicts", {}).get("cross_model")}
        judge_needed = []
        for mode, s in all_gen:
            rid = f"{s['id']}-flash-{mode}"
            if rid not in gens or not gens[rid].get("answer"):
                continue
            if rid in judges or rid in already:
                continue
            judge_needed.append((mode, s, gens[rid]))
        log(f"judge jobs: {len(judge_needed)} (already {len(judges)})")

        async def judge_one(job):
            mode, seed, gen = job
            obj, usage, lat = await chat_json(
                client, tracker, lock, JUDGE_MODEL, judge_messages(seed, gen), JUDGE_MAX_TOKENS
            )
            judges[gen["id"]] = obj
            judge_lat[gen["id"]] = lat
            async with lock:
                append_jsonl(JUDGE_PARTIAL_PATH, {"id": gen["id"], "judge": obj, "latency_ms_judge": lat})

        try:
            if judge_needed:
                await run_jobs("judge", judge_needed, judge_one, CONCURRENCY)
        except (CostCapError, PeakError) as e:
            log(f"stopped during judge: {e}")

        try:
            bal1 = fetch_balance()
        except Exception:
            bal1 = {"total_balance": None}

    # assemble
    open_recs, closed_recs = [], []
    for mode, s in all_gen:
        rid = f"{s['id']}-flash-{mode}"
        if rid not in gens:
            continue
        rec = assemble(
            s, gens[rid], judges.get(rid), mode,
            gens[rid].get("latency_ms_generate") or 0,
            judge_lat.get(rid) or 0,
        )
        (open_recs if mode == "open" else closed_recs).append(rec)

    write_jsonl(OPEN_PATH, open_recs)
    write_jsonl(CLOSED_PATH, closed_recs)
    cost = tracker.as_dict()
    cost["balance_before_cny"] = bal0.get("total_balance")
    cost["balance_after_cny"] = bal1.get("total_balance")
    if bal0.get("total_balance") is not None and bal1.get("total_balance") is not None:
        cost["balance_delta_cny"] = round(bal0["total_balance"] - bal1["total_balance"], 4)
    COST_PATH.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    log(f"wrote open={len(open_recs)} closed={len(closed_recs)} "
        f"token_cny={cost['cny_total']} balance_delta={cost.get('balance_delta_cny')}")

    # Historical confirmation on round-1 known cases
    r1 = {r["id"]: r for r in load_jsonl(ROOT / "data/verified/all.jsonl")}
    hist = {}
    for hid in ("ckt-lc_filter-01-v4-pro", "ckt-bias-17-v4-pro",
                "ckt-lc_filter-01-flash", "ckt-bias-17-flash"):
        if hid in r1:
            seed = by_id[r1[hid]["seed_id"]]
            hist[hid] = strict_check(seed, r1[hid]["answer"], r1[hid]["explanation"])
    (R2_DIR / "historical_strict.json").write_text(
        json.dumps(hist, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for hid, h in hist.items():
        log(f"historical {hid}: explanation_error={h['explanation_error']} failed={h['failed_reasons']}")

    write_results(seeds, open_recs, closed_recs, cost, hist, bal0, bal1)
    return 0


def pct(n, d) -> float:
    return 0.0 if d == 0 else 100.0 * n / d


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    acc = sum(1 for r in rows if r.get("verdicts", {}).get("gold_match"))
    fab = sum(1 for r in rows if r.get("verdicts", {}).get("fabrication"))
    ver = sum(1 for r in rows if r.get("verified"))
    expl = sum(1 for r in rows if r.get("verdicts", {}).get("strict_explanation_error"))
    judge_expl = sum(1 for r in rows if r.get("verdicts", {}).get("judge_explanation_error"))
    lats = [r.get("latency_ms_generate") or 0 for r in rows if r.get("latency_ms_generate")]
    p50 = statistics.median(lats) if lats else 0
    p95 = (statistics.quantiles(lats, n=20)[18] if len(lats) >= 20 else (max(lats) if lats else 0))
    return {
        "n": n,
        "accuracy": pct(acc, n),
        "fabrication": pct(fab, n),
        "verified": pct(ver, n),
        "expl_err": pct(expl, n),
        "expl_n": expl,
        "judge_expl_err": pct(judge_expl, n),
        "p50_ms": p50,
        "p95_ms": p95,
    }


def fmt(label, s, cost=None, per1k=None) -> str:
    c = ""
    if cost is not None:
        c = f" | {cost:.3f} | {per1k:.2f}" if per1k is not None else f" | {cost:.3f} | —"
    return (
        f"| {label} | {s['n']} | {s['accuracy']:.1f}% | {s['expl_err']:.1f}% ({s['expl_n']}) | "
        f"{s['judge_expl_err']:.1f}% | {s['verified']:.1f}% | {s['fabrication']:.1f}% | "
        f"{s['p50_ms']:.0f} | {s['p95_ms']:.0f}{c} |"
    )


def write_results(seeds, open_recs, closed_recs, cost, hist, bal0, bal1) -> None:
    # Keep the existing Round 1 RESULTS content and append / refresh Round 2.
    old = RESULTS_PATH.read_text(encoding="utf-8") if RESULTS_PATH.exists() else ""
    # Strip a previous round-2 section if re-running
    marker = "\n## 第二轮 / Round 2"
    if marker in old:
        old = old.split(marker)[0].rstrip() + "\n"

    def recs(rows, cat=None):
        if cat is None:
            return summarize(rows)
        return summarize([r for r in rows if r.get("category") == cat])

    flash_cost = cost.get("per_model", {}).get(GEN_MODEL, {}).get("cny", 0)
    pro_cost = cost.get("per_model", {}).get(JUDGE_MODEL, {}).get("cny", 0)

    # historical confirmation narrative
    lc = hist.get("ckt-lc_filter-01-v4-pro") or {}
    bias = hist.get("ckt-bias-17-v4-pro") or {}
    hist_zh = (
        f"- `ckt-lc_filter-01-v4-pro`（第一轮已知“笔误”）：严格重算 **{'抓住了 explanation error' if lc.get('explanation_error') else '未判错'}**。"
        f"{' 失败步骤：' + '; '.join(lc.get('failed_reasons') or []) if lc.get('failed_reasons') else ' 逐步验算表明 10^-7.5 = √(10^-15) ≈ 3.162e-8，再用 1/(2π×该值) 得到 5.033 MHz，算术正确；上一轮的“笔误”是评委误报。'}\n"
        f"- `ckt-bias-17-v4-pro`（“发射极比基极低约 0.45 V”）：严格重算 **{'抓住了' if bias.get('explanation_error') else '未抓住'}**。"
        f"{' 失败步骤：' + '; '.join(bias.get('failed_reasons') or []) if bias.get('failed_reasons') else ''}\n"
    )
    hist_en = (
        f"- `ckt-lc_filter-01-v4-pro` (the previously reported explanation slip): the strict checker "
        f"**{'flagged an explanation error' if lc.get('explanation_error') else 'did not flag an error'}**. "
        f"{'Failed steps: ' + '; '.join(lc.get('failed_reasons') or []) + '. ' if lc.get('failed_reasons') else 'Recomputation shows 10^-7.5 = √(10^-15) ≈ 3.162e-8, and 1/(2π×that) is 5.033 MHz, so the arithmetic is correct; the earlier “typo” was a false alarm from the loose judge. '}\n"
        f"- `ckt-bias-17-v4-pro` (“about 0.45 V below the base”): the strict checker "
        f"**{'caught it' if bias.get('explanation_error') else 'did not catch it'}**. "
        f"{'Failed steps: ' + '; '.join(bias.get('failed_reasons') or []) if bias.get('failed_reasons') else ''}\n"
    )

    # notable new errors
    expl_fail = [r for r in open_recs + closed_recs if r.get("verdicts", {}).get("strict_explanation_error") or r.get("verdicts", {}).get("strict_final_error") or not r.get("verdicts", {}).get("gold_match")]
    ex_lines = []
    for r in expl_fail[:10]:
        reasons = r["verdicts"].get("strict_failed_reasons") or []
        q = (r.get("question") or "").replace("\n", " ")
        a = (r.get("answer") or "").replace("\n", " ")
        ex_lines.append(
            f"- `{r['id']}` ({r.get('mode')}, {r.get('category')}): gold_match={r['verdicts'].get('gold_match')} "
            f"strict_expl_err={r['verdicts'].get('strict_explanation_error')} "
            f"judge={r['verdicts'].get('cross_model')} judge_expl_err={r['verdicts'].get('judge_explanation_error')}\n"
            f"  - A: {a[:180]}\n"
            f"  - strict: {'; '.join(reasons)[:240] or '(none)'}"
        )

    header = (
        "| Split | n | Accuracy 正确率 | Strict expl. error 逐步验算错误率 | "
        "Judge expl. error 评委逐步错误率 | Verified 核验通过率 | Fabrication 编造率 | P50 ms | P95 ms | Cost ¥ | ¥ / 1k |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows_md = [
        fmt("open-book / all", recs(open_recs), cost["cny_total"], cost["cny_total"] / max(len(open_recs)+len(closed_recs),1) * 1000),
        fmt("open-book / FCC", recs(open_recs, "fcc")),
        fmt("open-book / China", recs(open_recs, "china")),
        fmt("open-book / circuit", recs(open_recs, "circuit")),
        fmt("closed-book / all", recs(closed_recs)),
        fmt("closed-book / FCC", recs(closed_recs, "fcc")),
        fmt("closed-book / China", recs(closed_recs, "china")),
        fmt("closed-book / circuit", recs(closed_recs, "circuit")),
    ]

    bal_before = cost.get("balance_before_cny")
    bal_after = cost.get("balance_after_cny")
    delta = cost.get("balance_delta_cny")
    now = utc_now().isoformat()

    section = f"""
## 第二轮 / Round 2

**时间 Time：** API 跑批记录于 {now}（America/New_York 时钟；UTC 见日志）。生成模型 `deepseek-flash`，核验模型 `deepseek-v4-pro`，非思考、非高峰，硬顶 ¥{CAP_CNY}。
**Time:** Run timestamp {now} (box clock America/New_York; UTC in the log). Generator `deepseek-flash`, judge `deepseek-v4-pro`, non-thinking, off-peak, hard cap ¥{CAP_CNY}.
**样本：** 同一 200 条种子开卷重生成；另取 50 条闭卷（不向生成模型提供金标准，包含 `ckt-lc_filter-01` 与 `ckt-bias-17`）。
**Samples:** The same 200 seeds were regenerated open-book; 50 seeds were also run closed-book (gold withheld from the generator), including `ckt-lc_filter-01` and `ckt-bias-17`.
**花费 Cost：** token 估算 ¥{cost['cny_total']:.3f}（${cost['usd_total']:.4f}，汇率 {CNY_PER_USD}）。钱包 {bal_before} → {bal_after} 元，差额 {delta} 元。stopped={cost.get('stopped')} {cost.get('stop_reason') or ''}
**Cost:** token estimate ¥{cost['cny_total']:.3f} (${cost['usd_total']:.4f} at {CNY_PER_USD} CNY/USD). Wallet {bal_before} → {bal_after} CNY, debit {delta}. stopped={cost.get('stopped')} {cost.get('stop_reason') or ''}

文件 / Files: `data/verified/round2/open.jsonl`, `data/verified/round2/closed.jsonl`, `data/verified/round2/cost.json`

开卷正确率仍可能偏高，因为提示里给了金标准；闭卷正确率才是 flash 的真实答题水平。逐步验算错误率统计的是讲解中的中间步骤（即使最终答案对也会记错）。
Open-book accuracy can still be high because gold is in the prompt; closed-book accuracy is flash's real answering skill. The strict explanation-error rate counts intermediate-step mistakes even when the final answer is right.

{header}
{sep}
{chr(10).join(rows_md)}

Token 用量 / token usage:
- `{GEN_MODEL}`: {cost['per_model'][GEN_MODEL]['calls']} calls, in {cost['per_model'][GEN_MODEL]['input_tokens']}, out {cost['per_model'][GEN_MODEL]['output_tokens']}, ¥{flash_cost:.3f}
- `{JUDGE_MODEL}`: {cost['per_model'][JUDGE_MODEL]['calls']} calls, in {cost['per_model'][JUDGE_MODEL]['input_tokens']}, out {cost['per_model'][JUDGE_MODEL]['output_tokens']}, ¥{pro_cost:.3f}

### 已知问题是否被抓住 / Did the strict checker catch the known cases?

对第一轮保存的讲解做本地严格重算（不再调用 API）/ Local recomputation of the saved Round-1 explanations (no new API calls):

{hist_zh}
{hist_en}

### 本轮抓住的逐步错误 / Step errors caught this round

以下只摘录，不完整转载官方题库。 / Short excerpts only; official pool text is not republished in full.

{chr(10).join(ex_lines) if ex_lines else "_No strict or gold mismatches recorded._"}
"""
    RESULTS_PATH.write_text(old + section, encoding="utf-8")
    (ROOT / "reports/RESULTS.md").write_text(old + section, encoding="utf-8")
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
