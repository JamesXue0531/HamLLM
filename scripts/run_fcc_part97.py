#!/usr/bin/env python3
"""§13 FCC pool + Part 97 teaching-corpus run.

flash generates from official gold; v4-pro judges steps only; script computes
the verdict (compute_script_verdict). Off-peak, non-thinking. Hard cap ¥25.
Never log or print the API key. Every raw judge response is saved, including
errors and empty bodies, so verdicts can be recomputed offline.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    fabricated_part97_citations,
    API_BASE,
    LOG_DIR,
    RESULTS_PATH,
    CostTracker,
    append_jsonl,
    compute_script_verdict,
    get_api_key,
    is_peak,
    load_jsonl,
    minutes_until_peak,
    redact,
    require_offpeak,
    utc_now,
    write_jsonl,
)
from run_pilot import gold_agrees, numeric_checks  # noqa: E402
from run_round2 import (  # noqa: E402
    CostCapError,
    PeakError,
    chat,
    closed_book_messages,
    extract_json_lenient,
    fetch_balance,
    judge_messages,
    open_book_messages,
    run_jobs,
)
from strict_check import strict_check  # noqa: E402

GEN_MODEL = "deepseek-flash"
JUDGE_MODEL = "deepseek-v4-pro"
CONCURRENCY = 8
GEN_MAX_TOKENS = 2000
JUDGE_MAX_TOKENS = 1200
CAP_CNY = 25.0
RESERVE_CNY = 0.5
N_CLOSED = 80
SEEDS_PATH = Path("/workspace/hamllm/data/seeds/fcc_part97.jsonl")
MANIFEST_PATH = Path("/workspace/hamllm/data/seeds/fcc_part97_manifest.json")
OUT_DIR = Path("/workspace/hamllm/data/verified/fcc_part97")
OPEN_PATH = OUT_DIR / "open.jsonl"
CLOSED_PATH = OUT_DIR / "closed.jsonl"
COST_PATH = OUT_DIR / "cost.json"
COST_RUNNING_PATH = OUT_DIR / "cost_running.json"
START_BAL_PATH = OUT_DIR / "start_balance.json"
CLOSED_IDS_PATH = OUT_DIR / "closed_seed_ids.json"
SUMMARY_PATH = OUT_DIR / "summary.json"
RAW_GEN_PATH = OUT_DIR / "raw_generations.jsonl"
RAW_JUDGE_PATH = OUT_DIR / "raw_judges.jsonl"
LOG = LOG_DIR / "fcc_part97.log"


def log(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now().isoformat()} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_running_cost(tracker: CostTracker) -> None:
    COST_RUNNING_PATH.write_text(json.dumps(tracker.as_dict(), indent=2), encoding="utf-8")


# Patch run_round2's running-cost hook used inside chat().
import run_round2 as _r2  # noqa: E402

_r2.save_running_cost = save_running_cost
_r2.COST_RUNNING_PATH = COST_RUNNING_PATH


def pool_of(seed: dict) -> str:
    if seed.get("pool"):
        return seed["pool"]
    sid = seed.get("id") or ""
    if sid.startswith("fcc-tech-"):
        return "technician"
    if sid.startswith("fcc-general-"):
        return "general"
    if sid.startswith("fcc-extra-"):
        return "extra"
    if sid.startswith("fcc-part97-"):
        return "part97"
    return "other"


def is_calc_like(seed: dict) -> bool:
    t = " ".join([
        seed.get("source_text") or "",
        seed.get("gold_answer") or "",
    ])
    return bool(re.search(r"\d", t) and re.search(
        r"MHz|kHz|Hz|ohm|Ω|watt|W\b|dB|volt|ampere|henry|farad|reactance|"
        r"resonant|frequency|capacitor|inductor|wavelength|PEP|meter",
        t,
        re.I,
    ))


def pick_closed_seeds(seeds: list[dict], n: int = N_CLOSED) -> list[dict]:
    rng = random.Random(20261120)
    extra_calc = [s for s in seeds if pool_of(s) == "extra" and is_calc_like(s)]
    part97 = [s for s in seeds if pool_of(s) == "part97"]
    general_calc = [s for s in seeds if pool_of(s) == "general" and is_calc_like(s)]
    tech_calc = [s for s in seeds if pool_of(s) == "technician" and is_calc_like(s)]
    for group in (extra_calc, part97, general_calc, tech_calc):
        rng.shuffle(group)
    picked = extra_calc[:30] + part97[:20] + general_calc[:15] + tech_calc[:15]
    have = {s["id"] for s in picked}
    rest = [s for s in seeds if s["id"] not in have]
    rng.shuffle(rest)
    picked += rest[: max(0, n - len(picked))]
    return picked[:n]


def regulation_closed_messages(seed: dict) -> list[dict]:
    heading = seed.get("heading") or seed.get("source_id") or seed["id"]
    sys_p = (
        "You write training Q&A for a ham-radio language model. "
        "The official rule text is withheld; you must recall it yourself. "
        "Do not invent unsupported section numbers. Write in English. "
        "Return JSON with keys question, answer, explanation. "
        "Keep the JSON complete and compact; do not truncate."
    )
    user = (
        f"Seed: {seed['id']}\n"
        f"State what 47 CFR {heading} requires. Do not invent section numbers. "
        "The official gold text is withheld.\nReturn JSON only."
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def gen_messages(seed: dict, mode: str) -> list[dict]:
    if mode == "closed" and seed.get("type") == "regulation":
        return regulation_closed_messages(seed)
    if mode == "closed":
        return closed_book_messages(seed)
    return open_book_messages(seed)


def assemble(seed: dict, gen: dict, judge: dict | None, mode: str,
             lat_g: float, lat_j: float, judge_error: str | None = None) -> dict:
    answer = str(gen.get("answer") or "")
    expl = str(gen.get("explanation") or "")
    strict = strict_check(seed, answer, expl)
    judge_expl_err = bool((judge or {}).get("explanation_error", False))
    steps = (judge or {}).get("steps") or []
    agrees = gold_agrees(seed, answer, expl)
    py, py_notes = numeric_checks(seed, answer + "\n" + expl)
    fake_cites = fabricated_part97_citations(
        seed, answer, expl, str(gen.get("question") or "")
    )
    fab = bool((judge or {}).get("fabrication", False)) or bool(fake_cites)
    reasons = []
    audit_reasons: list[str] = []
    recompute_fail = (
        bool(strict.get("explanation_error"))
        or bool(strict.get("final_error"))
        or py == "fail"
    )
    # Official gold / official rule text is authoritative for every seed type.
    if agrees:
        audit_reasons.append("gold_match ok")
    else:
        recompute_fail = True
        reasons.append("gold_match failed")
        audit_reasons.append("gold_match failed")
    if fake_cites:
        reasons.append("fabricated 97.xxx citations: " + ", ".join(fake_cites))
        audit_reasons.append("fabricated 97.xxx citations: " + ", ".join(fake_cites))
    else:
        audit_reasons.append("no fabricated 97.xxx citations")
    if strict.get("failed_reasons"):
        reasons.extend(strict.get("failed_reasons") or [])
        audit_reasons.extend(strict.get("failed_reasons") or [])
    else:
        audit_reasons.append("strict_check ok")
    if py == "fail":
        notes = list(py_notes or []) + ["python numeric fail"]
        reasons.extend(notes)
        audit_reasons.extend(notes)
    else:
        audit_reasons.append(f"python={py}")
    if judge_error:
        audit_reasons.append(f"judge_error: {judge_error}")
    computed = compute_script_verdict(
        judge, recompute_fail=recompute_fail, recompute_reasons=reasons, fabrication=fab
    )
    verdict = computed["verdict"]
    verified = computed["verified"]
    # A saved judge error means the step list may be incomplete; do not verify a pass.
    if judge_error and verdict == "pass":
        verdict = "unsure"
        verified = False
    audit_reasons.append(f"steps_state={computed['steps_state']}")
    audit_reasons.append(f"script_verdict={verdict}")
    return {
        "id": f"{seed['id']}-flash-{mode}",
        "seed_id": seed["id"],
        "source": seed["source"],
        "source_url": seed.get("source_url"),
        "lang": seed["lang"],
        "type": seed["type"],
        "category": seed["category"],
        "pool": pool_of(seed),
        "circuit_kind": seed.get("circuit_kind"),
        "mode": mode,
        "question": gen.get("question") or "",
        "answer": answer,
        "explanation": expl,
        "netlist": gen.get("netlist"),
        "generator_model": GEN_MODEL,
        "judge_model": JUDGE_MODEL,
        "judge_error": judge_error,
        "verdicts": {
            "cross_model": verdict,
            "cross_model_by": JUDGE_MODEL,
            "verdict_source": "script",
            "model_overall_ignored": computed["model_overall_ignored"],
            "steps_state": computed["steps_state"],
            "script_reasons": computed["reasons"],
            "audit_reasons": audit_reasons,
            "fabricated_citations": fake_cites,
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


def index_raw(path: Path, key: str = "id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in load_jsonl(path):
        if row.get(key):
            out[row[key]] = row
    return out


async def smoke(client: httpx.AsyncClient, tracker: CostTracker, lock: asyncio.Lock) -> None:
    messages = [
        {"role": "system", "content": "Return JSON {\"ok\": true}."},
        {"role": "user", "content": "Reply with {\"ok\": true} only."},
    ]
    content, usage, lat = await chat(
        client, tracker, lock, GEN_MODEL, messages, 32
    )
    reasoning = usage.get("completion_tokens_details") or {}
    rtoks = (
        usage.get("reasoning_tokens")
        or reasoning.get("reasoning_tokens")
        or 0
    )
    out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    log(f"smoke usage={usage} latency_ms={lat:.0f} content={redact(content)[:80]}")
    if rtoks:
        raise RuntimeError(f"smoke shows reasoning_tokens={rtoks}; thinking may be on")
    if out_tok > 80:
        raise RuntimeError(f"smoke used {out_tok} output tokens; thinking may be on")


def _usage_tokens(u: dict) -> int:
    return int(u.get("completion_tokens") or u.get("output_tokens") or 0)


async def main() -> int:
    require_offpeak()
    get_api_key()
    seeds = load_jsonl(SEEDS_PATH)
    if len(seeds) < 1400:
        log(f"ERROR: expected ~1,500 seeds, got {len(seeds)}")
        return 1
    by_id = {s["id"]: s for s in seeds}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if CLOSED_IDS_PATH.exists():
        closed_ids = json.loads(CLOSED_IDS_PATH.read_text(encoding="utf-8"))
        closed_seeds = [by_id[i] for i in closed_ids if i in by_id]
        log(f"resume closed-book list: {len(closed_seeds)}")
    else:
        closed_seeds = pick_closed_seeds(seeds, N_CLOSED)
        CLOSED_IDS_PATH.write_text(
            json.dumps([s["id"] for s in closed_seeds], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        log(
            "closed-book seeds: "
            + ", ".join(
                f"{k}={v}" for k, v in sorted(Counter(pool_of(s) for s in closed_seeds).items())
            )
        )

    all_jobs = [("open", s) for s in seeds] + [("closed", s) for s in closed_seeds]
    log(f"jobs open={len(seeds)} closed={len(closed_seeds)} total={len(all_jobs)} "
        f"until_peak_min={minutes_until_peak():.0f}")

    tracker = CostTracker(cap_cny=CAP_CNY)
    if COST_RUNNING_PATH.exists():
        try:
            data = json.loads(COST_RUNNING_PATH.read_text(encoding="utf-8"))
            for m, rec in (data.get("per_model") or {}).items():
                if m in tracker.input_tokens:
                    tracker.input_tokens[m] = int(rec.get("input_tokens") or 0)
                    tracker.output_tokens[m] = int(rec.get("output_tokens") or 0)
                    tracker.calls[m] = int(rec.get("calls") or 0)
            log(f"restored running cost cny={tracker.cny():.4f} from {COST_RUNNING_PATH}")
        except Exception as e:
            log(f"could not restore running cost: {type(e).__name__}: {e}")

    bal0 = fetch_balance()
    START_BAL_PATH.write_text(json.dumps(bal0, indent=2), encoding="utf-8")
    log(f"start balance_cny={bal0.get('total_balance')} cap={CAP_CNY} reserve={RESERVE_CNY} "
        f"peak={is_peak()} until_peak_min={minutes_until_peak():.0f}")
    if (bal0.get("total_balance") or 0) < (RESERVE_CNY + 1):
        log("ERROR: balance too low to run safely")
        return 1

    lock = asyncio.Lock()
    stopped_reason = None

    async with httpx.AsyncClient() as client:
        try:
            await smoke(client, tracker, lock)
        except (CostCapError, PeakError) as e:
            log(f"stopped during smoke: {e}")
            return 1

        # --- generate ---
        raw_gens = index_raw(RAW_GEN_PATH)
        gen_needed = []
        for mode, s in all_jobs:
            rid = f"{s['id']}-flash-{mode}"
            row = raw_gens.get(rid)
            ok = bool(row and row.get("gen") and (row["gen"].get("answer") or row["gen"].get("explanation")))
            if not ok:
                gen_needed.append((mode, s, rid))
        log(f"generate jobs: {len(gen_needed)} (already {len(all_jobs)-len(gen_needed)})")

        async def gen_one(job):
            mode, seed, rid = job
            raw_row = {
                "id": rid,
                "seed_id": seed["id"],
                "mode": mode,
                "error": None,
                "raw": "",
                "gen": None,
                "usage": {},
                "latency_ms_generate": 0,
            }
            try:
                content, usage, lat = await chat(
                    client, tracker, lock, GEN_MODEL,
                    gen_messages(seed, mode), GEN_MAX_TOKENS,
                )
                raw_row["raw"] = content
                raw_row["usage"] = usage
                raw_row["latency_ms_generate"] = lat
                try:
                    obj = extract_json_lenient(content)
                    raw_row["gen"] = obj
                except Exception as e:
                    raw_row["error"] = f"json: {type(e).__name__}: {redact(str(e))[:240]}"
            except (CostCapError, PeakError):
                raise
            except Exception as e:
                raw_row["error"] = f"{type(e).__name__}: {redact(str(e))[:300]}"
            async with lock:
                append_jsonl(RAW_GEN_PATH, raw_row)
                if tracker.cny() >= CAP_CNY - RESERVE_CNY:
                    tracker.stopped = True
                    tracker.stop_reason = f"cost reached reserve (¥{tracker.cny():.3f} / cap ¥{CAP_CNY})"
                    raise CostCapError(tracker.stop_reason)

        try:
            if gen_needed:
                await run_jobs("generate", gen_needed, gen_one, CONCURRENCY)
        except (CostCapError, PeakError) as e:
            stopped_reason = str(e)
            log(f"stopped during generate: {e}")

        # --- judge ---
        raw_gens = index_raw(RAW_GEN_PATH)
        raw_judges = index_raw(RAW_JUDGE_PATH)
        judge_needed = []
        for mode, s in all_jobs:
            rid = f"{s['id']}-flash-{mode}"
            grow = raw_gens.get(rid) or {}
            gen = grow.get("gen") or {}
            if not (gen.get("answer") or gen.get("explanation")):
                continue
            jrow = raw_judges.get(rid)
            # Re-judge only if we have no saved raw row at all (errors stay saved).
            if jrow is not None:
                continue
            judge_needed.append((mode, s, rid, gen, grow.get("latency_ms_generate") or 0))
        log(f"judge jobs: {len(judge_needed)} (already {sum(1 for mode,s in all_jobs if f'{s['id']}-flash-{mode}' in raw_judges)})")

        async def judge_one(job):
            mode, seed, rid, gen, _lat_g = job
            raw_row = {
                "id": rid,
                "seed_id": seed["id"],
                "mode": mode,
                "error": None,
                "raw": "",
                "judge": None,
                "usage": {},
                "latency_ms_judge": 0,
            }
            try:
                content, usage, lat = await chat(
                    client, tracker, lock, JUDGE_MODEL,
                    judge_messages(seed, gen), JUDGE_MAX_TOKENS,
                )
                raw_row["raw"] = content
                raw_row["usage"] = usage
                raw_row["latency_ms_judge"] = lat
                if not (content or "").strip():
                    raw_row["error"] = "empty judge content"
                else:
                    try:
                        raw_row["judge"] = extract_json_lenient(content)
                    except Exception as e:
                        raw_row["error"] = f"json: {type(e).__name__}: {redact(str(e))[:240]}"
            except (CostCapError, PeakError):
                raise
            except Exception as e:
                raw_row["error"] = f"{type(e).__name__}: {redact(str(e))[:300]}"
            # ALWAYS persist raw judge output, including errors/empty.
            async with lock:
                append_jsonl(RAW_JUDGE_PATH, raw_row)
                if tracker.cny() >= CAP_CNY - RESERVE_CNY:
                    tracker.stopped = True
                    tracker.stop_reason = f"cost reached reserve (¥{tracker.cny():.3f} / cap ¥{CAP_CNY})"
                    raise CostCapError(tracker.stop_reason)

        try:
            if judge_needed and not stopped_reason:
                await run_jobs("judge", judge_needed, judge_one, CONCURRENCY)
        except (CostCapError, PeakError) as e:
            stopped_reason = str(e)
            log(f"stopped during judge: {e}")

        try:
            bal1 = fetch_balance()
        except Exception as e:
            bal1 = {"total_balance": None, "error": type(e).__name__}

    # --- assemble everything we can ---
    raw_gens = index_raw(RAW_GEN_PATH)
    raw_judges = index_raw(RAW_JUDGE_PATH)
    open_recs, closed_recs = [], []
    for mode, s in all_jobs:
        rid = f"{s['id']}-flash-{mode}"
        grow = raw_gens.get(rid)
        if not grow or not grow.get("gen"):
            continue
        jrow = raw_judges.get(rid)
        rec = assemble(
            s,
            grow["gen"],
            (jrow or {}).get("judge"),
            mode,
            grow.get("latency_ms_generate") or 0,
            (jrow or {}).get("latency_ms_judge") or 0,
            judge_error=(jrow or {}).get("error") if jrow is not None else "judge_not_run",
        )
        (open_recs if mode == "open" else closed_recs).append(rec)

    write_jsonl(OPEN_PATH, open_recs)
    write_jsonl(CLOSED_PATH, closed_recs)

    cost = tracker.as_dict()
    cost["balance_before_cny"] = bal0.get("total_balance")
    cost["balance_after_cny"] = bal1.get("total_balance")
    if bal0.get("total_balance") is not None and bal1.get("total_balance") is not None:
        cost["balance_delta_cny"] = round(bal0["total_balance"] - bal1["total_balance"], 4)
    cost["stopped_reason"] = stopped_reason
    cost["reserve_cny"] = RESERVE_CNY
    cost["cap_cny"] = CAP_CNY
    COST_PATH.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    save_running_cost(tracker)

    summary = build_summary(seeds, closed_seeds, open_recs, closed_recs, raw_gens, raw_judges, cost, stopped_reason)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(
        f"wrote open={len(open_recs)} closed={len(closed_recs)} "
        f"token_cny={cost.get('cny_total')} balance_delta={cost.get('balance_delta_cny')} "
        f"stopped={stopped_reason}"
    )
    update_results(summary, cost, bal0, bal1, stopped_reason)
    return 0


def _verdict_bucket(rec: dict) -> str:
    v = (rec.get("verdicts") or {}).get("cross_model") or "unsure"
    if v == "pass" or rec.get("verified"):
        return "verified"
    if v == "fail":
        return "fail"
    return "unsure"


def _error_types(raw_gens, raw_judges, recs) -> dict:
    counts = Counter()
    for row in raw_gens.values():
        if row.get("error"):
            key = str(row["error"]).split(":")[0].strip()
            counts[f"gen:{key}"] += 1
        elif not (row.get("gen") or {}).get("answer"):
            counts["gen:missing_answer"] += 1
    for row in raw_judges.values():
        if row.get("error"):
            key = str(row["error"]).split(":")[0].strip()
            counts[f"judge:{key}"] += 1
        elif not row.get("judge"):
            counts["judge:unparsed"] += 1
    for rec in recs:
        v = rec.get("verdicts") or {}
        if v.get("fabrication"):
            counts["verdict:fabrication"] += 1
        for r in v.get("script_reasons") or []:
            if "gold_match failed" in r:
                counts["verdict:gold_match_failed"] += 1
            if "no usable judge steps" in r:
                counts["verdict:no_usable_judge_steps"] += 1
        if v.get("strict_explanation_error"):
            counts["verdict:strict_explanation_error"] += 1
        if v.get("python") == "fail":
            counts["verdict:python_fail"] += 1
    return dict(counts)


def build_summary(seeds, closed_seeds, open_recs, closed_recs, raw_gens, raw_judges, cost, stopped_reason):
    def per_pool(recs):
        out = {}
        for rec in recs:
            p = rec.get("pool") or "other"
            b = _verdict_bucket(rec)
            out.setdefault(p, {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0})
            out[p]["attempted"] += 1
            out[p][b] += 1
        return out

    attempted_open = sum(1 for s in seeds if f"{s['id']}-flash-open" in raw_gens)
    attempted_closed = sum(1 for s in closed_seeds if f"{s['id']}-flash-closed" in raw_gens)
    return {
        "time_utc": utc_now().isoformat(),
        "branch_intent": "data/fcc-part97",
        "n_seeds": len(seeds),
        "n_closed": len(closed_seeds),
        "generate_raw": len(raw_gens),
        "judge_raw": len(raw_judges),
        "open_assembled": len(open_recs),
        "closed_assembled": len(closed_recs),
        "attempted_open": attempted_open,
        "attempted_closed": attempted_closed,
        "open_by_pool": per_pool(open_recs),
        "closed_by_pool": per_pool(closed_recs),
        "closed_pool_mix": dict(Counter(pool_of(s) for s in closed_seeds)),
        "error_types": _error_types(raw_gens, raw_judges, open_recs + closed_recs),
        "cost": cost,
        "stopped_reason": stopped_reason,
        "paths": {
            "seeds": str(SEEDS_PATH),
            "manifest": str(MANIFEST_PATH),
            "open": str(OPEN_PATH),
            "closed": str(CLOSED_PATH),
            "raw_generations": str(RAW_GEN_PATH),
            "raw_judges": str(RAW_JUDGE_PATH),
            "summary": str(SUMMARY_PATH),
            "cost": str(COST_PATH),
            "log": str(LOG),
        },
    }


def _fmt_pool_table(by_pool: dict) -> str:
    lines = [
        "| 题库 Pool | 已跑 Attempted | 通过 Verified | 不确定 Unsure | 失败 Fail |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("technician", "general", "extra", "part97"):
        d = by_pool.get(k) or {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0}
        lines.append(
            f"| {k} | {d['attempted']} | {d['verified']} | {d['unsure']} | {d['fail']} |"
        )
    tot = {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0}
    for d in by_pool.values():
        for k in tot:
            tot[k] += d.get(k, 0)
    lines.append(
        f"| **合计 Total** | **{tot['attempted']}** | **{tot['verified']}** | **{tot['unsure']}** | **{tot['fail']}** |"
    )
    return "\n".join(lines)


def update_results(summary, cost, bal0, bal1, stopped_reason) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M %Z")
    errs = summary.get("error_types") or {}
    err_lines = "\n".join(f"- `{k}`: {v}" for k, v in sorted(errs.items())) or "- （无 / none）"
    stop = stopped_reason or "completed"
    token_cny = cost.get("cny_total")
    delta = cost.get("balance_delta_cny")
    block = f"""

---

## 13. FCC 题库 + Part 97 语料跑批 / FCC pool + Part 97 corpus run

**时间 Time：** {now}（America/New_York）。生成 `deepseek-flash`，评委 `deepseek-v4-pro`，非思考、非高峰，硬顶 ¥{CAP_CNY}，预留下限 ¥{RESERVE_CNY}。
**Time:** {now} (America/New_York). Generator `deepseek-flash`, judge `deepseek-v4-pro`, non-thinking, off-peak, hard cap ¥{CAP_CNY}, reserve ¥{RESERVE_CNY}.

**题库版本 Pool versions：** 见 `data/seeds/fcc_part97_manifest.json`。Technician 2026–2030（2026-02-19 勘误）；General 2023–2027（第 6 次勘误 2026-02-04）；Extra 2024–2028（第 4 次勘误 2026-02-04）；47 CFR Part 97 eCFR 截至 2026-11-18。
Source URLs are recorded in the manifest (NCVEC pool pages and eCFR Title 47 as of 2026-11-18).

**停止原因 Stop reason：** {stop}

**费用 Cost：** token 估算 ¥{token_cny}；钱包变动 ¥{delta}（跑前 {bal0.get('total_balance')} → 跑后 {bal1.get('total_balance')}）。
**Cost:** token estimate ¥{token_cny}; wallet delta ¥{delta} (before {bal0.get('total_balance')} → after {bal1.get('total_balance')}).

**开卷（教学语料，提示含金标准）Open-book teaching corpus (gold in the prompt):**

{_fmt_pool_table(summary.get("open_by_pool") or {})}

**闭卷抽检（金标准对生成模型隐藏）Closed-book holdout (gold withheld):**

{_fmt_pool_table(summary.get("closed_by_pool") or {})}

**错误类型 Error types：**
{err_lines}

**产物 Paths：** `data/verified/fcc_part97/open.jsonl`、`closed.jsonl`、`summary.json`、`cost.json`；原始评委应答（含失败/空正文，不入库）`raw_judges.jsonl`；种子与出处 `data/seeds/fcc_part97.jsonl`、`data/seeds/fcc_part97_manifest.json`。
"""
    # Avoid reading the API key into RESULTS. redact just in case.
    block = redact(block)
    if RESULTS_PATH.exists():
        text = RESULTS_PATH.read_text(encoding="utf-8")
        marker = "## 13. FCC 题库 + Part 97"
        if marker in text:
            text = text[: text.index(marker)].rstrip() + "\n" + block
        else:
            text = text.rstrip() + block
        RESULTS_PATH.write_text(text + "\n", encoding="utf-8")
    reports = Path("/workspace/hamllm/reports/RESULTS.md")
    if reports.exists() or RESULTS_PATH.exists():
        if reports.exists() or True:
            reports.write_text(RESULTS_PATH.read_text(encoding="utf-8"), encoding="utf-8")



def rescore_existing(paths=None) -> tuple[dict, list, list]:
    """Re-assemble saved generation+judge records offline. No API calls."""
    seeds = {s["id"]: s for s in load_jsonl(SEEDS_PATH)}
    paths = list(paths or [OPEN_PATH, CLOSED_PATH])
    report = {
        "reason": "restore gold_match fail for regulation official-text mismatch",
        "strict_check_changed": False,
        "paths": {},
        "changed": [],
        "n_changed": 0,
        "n_changed_due_to_gold_match": 0,
        "n_changed_due_to_other": 0,
        "by_mode_pool": {},
    }
    all_new = {"open": [], "closed": []}
    for path in paths:
        recs = load_jsonl(path)
        new_rows = []
        for rec in recs:
            seed = seeds[rec["seed_id"]]
            gen = {k: rec.get(k) for k in ("question", "answer", "explanation", "netlist")}
            v = rec.get("verdicts") or {}
            judge = {
                "fabrication": v.get("fabrication", False),
                "steps": v.get("judge_steps") or [],
                "notes": v.get("notes") or "",
                "final_correct": v.get("judge_final_correct"),
                "explanation_error": v.get("judge_explanation_error"),
            }
            new = assemble(
                seed,
                gen,
                judge,
                rec.get("mode") or "open",
                rec.get("latency_ms_generate") or 0,
                rec.get("latency_ms_judge") or 0,
                rec.get("judge_error"),
            )
            old_v = rec.get("verdicts") or {}
            new_v = new.get("verdicts") or {}
            changed = (
                bool(rec.get("verified")) != bool(new.get("verified"))
                or (old_v.get("cross_model") != new_v.get("cross_model"))
            )
            if changed:
                due_to_gold = (
                    not bool(new_v.get("gold_match"))
                    and any("gold_match failed" in str(r) for r in (new_v.get("script_reasons") or []))
                    and old_v.get("cross_model") != "fail"
                    and bool(rec.get("verified"))
                    and not bool(new.get("verified"))
                )
                item = {
                    "id": rec.get("id"),
                    "seed_id": rec.get("seed_id"),
                    "mode": rec.get("mode"),
                    "pool": rec.get("pool") or pool_of(seed),
                    "type": rec.get("type"),
                    "old_verified": bool(rec.get("verified")),
                    "new_verified": bool(new.get("verified")),
                    "old_verdict": old_v.get("cross_model"),
                    "new_verdict": new_v.get("cross_model"),
                    "gold_match": new_v.get("gold_match"),
                    "due_to_gold_match_restore": due_to_gold,
                    "old_reasons": old_v.get("script_reasons") or [],
                    "new_reasons": new_v.get("script_reasons") or [],
                }
                report["changed"].append(item)
                if due_to_gold:
                    report["n_changed_due_to_gold_match"] += 1
                    key = f"{item['mode']}:{item['pool']}"
                    report["by_mode_pool"][key] = report["by_mode_pool"].get(key, 0) + 1
                else:
                    report["n_changed_due_to_other"] += 1
            new_rows.append(new)
        write_jsonl(path, new_rows)
        mode = "closed" if "closed" in path.name else "open"
        all_new[mode] = new_rows
        report["paths"][path.name] = len(new_rows)
    report["n_changed"] = len(report["changed"])
    return report, all_new["open"], all_new["closed"]



if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130)
