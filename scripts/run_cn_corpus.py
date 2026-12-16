#!/usr/bin/env python3
"""§14 Chinese question-pool + regulations corpus runner (CRAC 2025 + MIIT/State Council rules).

flash generates from official gold; v4-pro judges steps only; common.score_record
computes the verdict (including Chinese regulation contradiction rules and
mandatory model contradiction check). Off-peak, non-thinking. Hard cap <= ¥12.
Never log or print the API key. Supports --dry-run offline without API spend.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from common import (  # noqa: E402
    LOG_DIR,
    RESULTS_PATH,
    CostTracker,
    append_jsonl,
    get_api_key,
    is_peak,
    load_jsonl,
    minutes_until_peak,
    redact,
    require_offpeak,
    score_record,
    utc_now,
    write_jsonl,
)
from model_contradiction import RUNNER_DEFAULT_CAP_CNY, install_runner_client  # noqa: E402
import run_round2 as _r2  # noqa: E402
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

GEN_MODEL = "deepseek-flash"
JUDGE_MODEL = "deepseek-v4-pro"
CONCURRENCY = 8
GEN_MAX_TOKENS = 2000
JUDGE_MAX_TOKENS = 1200
MAX_CAP_CNY = 12.0
DEFAULT_CAP_CNY = 12.0
RESERVE_CNY = 0.5
N_CLOSED = 80
CNY_PER_WALLET_ITEM_MID = 0.00305 * 1.20
CNY_PER_LIST_ITEM_EST = 0.00523

SEEDS_PATH = ROOT / "data/seeds/cn_crac.jsonl"
MANIFEST_PATH = ROOT / "data/seeds/cn_crac_manifest.json"
OUT_DIR = ROOT / "data/verified/cn_corpus"
OPEN_PATH = OUT_DIR / "open.jsonl"
CLOSED_PATH = OUT_DIR / "closed.jsonl"
COST_PATH = OUT_DIR / "cost.json"
COST_RUNNING_PATH = OUT_DIR / "cost_running.json"
START_BAL_PATH = OUT_DIR / "start_balance.json"
CLOSED_IDS_PATH = OUT_DIR / "closed_seed_ids.json"
SUMMARY_PATH = OUT_DIR / "summary.json"
RAW_GEN_PATH = OUT_DIR / "raw_generations.jsonl"
RAW_JUDGE_PATH = OUT_DIR / "raw_judges.jsonl"
LOG = LOG_DIR / "cn_corpus.log"


def log(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now().isoformat()} {redact(msg)}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_running_cost(tracker: CostTracker) -> None:
    COST_RUNNING_PATH.parent.mkdir(parents=True, exist_ok=True)
    COST_RUNNING_PATH.write_text(json.dumps(tracker.as_dict(), indent=2), encoding="utf-8")


def pool_of(seed: dict) -> str:
    if seed.get("pool"):
        return str(seed["pool"])
    sid = str(seed.get("id") or "")
    for prefix, pool in (
        ("cn-crac-", "crac-2025"),
        ("cn-miit67-", "cn-miit67"),
        ("cn-order672-", "cn-order672"),
        ("cn-order62-", "cn-order62"),
        ("cn-exam-std-", "cn-exam-std"),
        ("cn-homebrew-", "cn-homebrew"),
        ("cn-callsign-", "cn-callsign"),
    ):
        if sid.startswith(prefix):
            return pool
    return "other"


def is_calc_like(seed: dict) -> bool:
    t = " ".join([str(seed.get("source_text") or ""), str(seed.get("gold_answer") or "")])
    return bool(re.search(r"\d", t) and re.search(
        r"MHz|kHz|Hz|Ω|dB|W\b|V\b|A\b|欧|瓦|伏|安|亨|法|谐振|频率|波长|电容|电感|功率|驻波",
        t,
        re.I,
    ))


def pick_closed_seeds(seeds: list[dict], n: int = N_CLOSED) -> list[dict]:
    """Deterministic closed-book sample (seed 20261120) weighted to regulations, multi-choice, and C-class."""
    rng = random.Random(20261120)
    regs = [s for s in seeds if s.get("type") == "regulation"]
    multi = [s for s in seeds if s.get("type") == "exam" and s.get("multi")]
    c_calc = [
        s for s in seeds
        if s.get("type") == "exam" and not s.get("multi")
        and "C" in (s.get("classes") or []) and (s.get("min_class") == "C" or is_calc_like(s))
    ]
    ab_rest = [
        s for s in seeds
        if s.get("type") == "exam" and not s.get("multi") and s["id"] not in {x["id"] for x in c_calc}
    ]
    for group in (regs, multi, c_calc, ab_rest):
        group.sort(key=lambda x: x["id"])
        rng.shuffle(group)

    picked: list[dict] = []
    seen: set[str] = set()
    for bucket, quota in ((regs, 25), (multi, 20), (c_calc, 20), (ab_rest, 15)):
        for s in bucket:
            if len([x for x in picked if x in bucket]) >= quota or len(picked) >= n:
                break
            if s["id"] not in seen:
                picked.append(s)
                seen.add(s["id"])
    if len(picked) < n:
        rest = sorted((s for s in seeds if s["id"] not in seen), key=lambda x: x["id"])
        rng.shuffle(rest)
        picked.extend(rest[: max(0, n - len(picked))])
    return picked[:n]


def cn_regulation_closed_messages(seed: dict) -> list[dict]:
    heading = seed.get("heading") or seed.get("source_id") or seed["id"]
    sys_p = (
        "你正在为业余无线电专用语言模型编写中文教学问答。"
        "官方条文原文已隐藏，你必须依靠自身知识准确作答。"
        "严禁编造不存在的条款号、数字、频率或功率限值。"
        "请只返回紧凑完整的 JSON，包含 question、answer、explanation 三个字段，切勿截断。"
    )
    user = (
        f"种子编号：{seed['id']}\n"
        f"请依据现行中国无线电管理法规说明「{heading}」的核心规定与要求。"
        "官方标准答案已隐藏，不要凭空编造条款号。\n"
        "请只返回 JSON。"
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]


def gen_messages(seed: dict, mode: str) -> list[dict]:
    if mode == "closed" and seed.get("type") == "regulation":
        return cn_regulation_closed_messages(seed)
    if mode == "closed":
        return closed_book_messages(seed)
    return open_book_messages(seed)


def assemble(seed: dict, gen: dict, judge: dict | None, mode: str,
             lat_g: float, lat_j: float, judge_error: str | None = None) -> dict:
    answer = str(gen.get("answer") or "")
    expl = str(gen.get("explanation") or "")
    judge_expl_err = bool((judge or {}).get("explanation_error", False))
    steps = (judge or {}).get("steps") or []
    scored = score_record(
        seed, answer, expl, str(gen.get("question") or ""), judge, judge_error,
    )
    computed = scored["computed"]
    return {
        "id": f"{seed['id']}-flash-{mode}",
        "seed_id": seed["id"],
        "source": seed["source"],
        "source_url": seed.get("source_url"),
        "lang": seed["lang"],
        "type": seed["type"],
        "category": seed["category"],
        "pool": pool_of(seed),
        "classes": seed.get("classes"),
        "multi": bool(seed.get("multi", False)),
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
            "cross_model": scored["verdict"],
            "cross_model_by": JUDGE_MODEL,
            "verdict_source": "script",
            "model_overall_ignored": computed["model_overall_ignored"],
            "steps_state": computed["steps_state"],
            "script_reasons": scored["script_reasons"],
            "audit_reasons": scored["audit_reasons"],
            "model_check": scored.get("model_contradiction"),
            "gold_policy": scored["gold_policy"],
            "fabricated_citations": scored["fake_cites"],
            "judge_final_correct": (judge or {}).get("final_correct"),
            "judge_explanation_error": judge_expl_err,
            "judge_steps": steps,
            "python": scored["python"],
            "gold_match": scored["agrees"],
            "fabrication": scored["fabrication"],
            "strict_explanation_error": scored["strict"]["explanation_error"],
            "strict_final_error": scored["strict"]["final_error"],
            "strict_failed_reasons": scored["strict"]["failed_reasons"],
            "strict_steps": scored["strict"]["steps"],
            "notes": "; ".join(
                [*(scored["python_notes"] or []), str((judge or {}).get("notes") or "")]
            ).strip("; "),
            "contradictions": scored["contradictions"],
            **({"key_fact_coverage": scored["key_fact_coverage"]}
               if scored["key_fact_coverage"] is not None else {}),
        },
        "verified": bool(scored["verified"]),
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
        {"role": "system", "content": 'Return JSON {"ok": true}.'},
        {"role": "user", "content": 'Reply with {"ok": true} only.'},
    ]
    content, usage, lat = await chat(client, tracker, lock, GEN_MODEL, messages, 32)
    reasoning = usage.get("completion_tokens_details") or {}
    rtoks = usage.get("reasoning_tokens") or reasoning.get("reasoning_tokens") or 0
    out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    log(f"smoke usage={usage} latency_ms={lat:.0f} content={redact(content)[:80]}")
    if rtoks:
        raise RuntimeError(f"smoke shows reasoning_tokens={rtoks}; thinking may be on")
    if out_tok > 80:
        raise RuntimeError(f"smoke used {out_tok} output tokens; thinking may be on")


def _verdict_bucket(rec: dict) -> str:
    v = (rec.get("verdicts") or {}).get("cross_model") or "unsure"
    if v == "pass" or rec.get("verified"):
        return "verified"
    if v == "fail":
        return "fail"
    return "unsure"


def build_summary(seeds, closed_seeds, open_recs, closed_recs, raw_gens, raw_judges, cost, stopped_reason) -> dict:
    def per_pool(recs):
        out = {}
        for rec in recs:
            p = rec.get("pool") or "other"
            b = _verdict_bucket(rec)
            out.setdefault(p, {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0})
            out[p]["attempted"] += 1
            out[p][b] += 1
        return out

    return {
        "time_utc": utc_now().isoformat(),
        "branch_intent": "data/cn-corpus",
        "n_seeds": len(seeds),
        "n_closed": len(closed_seeds),
        "generate_raw": len(raw_gens),
        "judge_raw": len(raw_judges),
        "open_assembled": len(open_recs),
        "closed_assembled": len(closed_recs),
        "open_by_pool": per_pool(open_recs),
        "closed_by_pool": per_pool(closed_recs),
        "closed_pool_mix": dict(Counter(pool_of(s) for s in closed_seeds)),
        "cost": cost,
        "stopped_reason": stopped_reason,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§14 Chinese CRAC + regulations corpus runner")
    p.add_argument("--seeds", default=str(SEEDS_PATH))
    p.add_argument("--cap-cny", type=float, default=DEFAULT_CAP_CNY, help=f"hard cap <= ¥{MAX_CAP_CNY:g}")
    p.add_argument("--n-closed", type=int, default=N_CLOSED)
    p.add_argument("--only-regulations", action="store_true", help="run only Chinese regulation seeds")
    p.add_argument("--limit", type=int, default=0, help="optional max number of seeds (e.g. for small pilot)")
    p.add_argument("--dry-run", action="store_true", help="validate seeds, closed mix, and cost estimate offline")
    p.add_argument("--assemble-offline", action="store_true",
                   help="assemble open/closed/summary offline from saved raw_generations, raw_judges, and model_check/responses.jsonl")
    args = p.parse_args(argv)
    if args.cap_cny <= 0 or args.cap_cny > MAX_CAP_CNY:
        p.error(f"--cap-cny must be in (0, {MAX_CAP_CNY:g}], got {args.cap_cny}")
    if args.limit < 0 or args.n_closed < 0:
        p.error("--limit and --n-closed must be >= 0")
    return args


def load_filtered_seeds(args: argparse.Namespace) -> list[dict]:
    seeds = load_jsonl(Path(args.seeds))
    if args.only_regulations:
        seeds = [s for s in seeds if s.get("type") == "regulation"]
    if args.limit > 0:
        seeds = seeds[: args.limit]
    return seeds


def dry_run_report(args: argparse.Namespace) -> dict:
    seeds = load_filtered_seeds(args)
    if not seeds:
        raise SystemExit(f"no seeds loaded from {args.seeds}")
    n_closed = min(args.n_closed, len(seeds))
    closed_seeds = pick_closed_seeds(seeds, n_closed)
    n_jobs = len(seeds) + len(closed_seeds)
    return {
        "dry_run": True,
        "seeds_path": args.seeds,
        "n_seeds": len(seeds),
        "n_exam": sum(1 for s in seeds if s.get("type") == "exam"),
        "n_multi_exam": sum(1 for s in seeds if s.get("type") == "exam" and s.get("multi")),
        "n_regulation": sum(1 for s in seeds if s.get("type") == "regulation"),
        "n_closed": len(closed_seeds),
        "total_jobs": n_jobs,
        "seed_pools": dict(Counter(pool_of(s) for s in seeds)),
        "closed_pool_mix": dict(Counter(pool_of(s) for s in closed_seeds)),
        "closed_multi": sum(1 for s in closed_seeds if s.get("multi")),
        "cap_cny": args.cap_cny,
        "est_wallet_cny_mid": round(n_jobs * CNY_PER_WALLET_ITEM_MID, 2),
        "est_list_cny_cache_miss": round(n_jobs * CNY_PER_LIST_ITEM_EST, 2),
    }


async def run_live(args: argparse.Namespace) -> int:
    _r2.save_running_cost = save_running_cost
    _r2.COST_RUNNING_PATH = COST_RUNNING_PATH

    require_offpeak()
    get_api_key()
    install_runner_client(cap_cny=min(RUNNER_DEFAULT_CAP_CNY, args.cap_cny), log_dir=OUT_DIR / "model_check")

    seeds = load_filtered_seeds(args)
    if not seeds:
        log(f"ERROR: no seeds found in {args.seeds}")
        return 1
    by_id = {s["id"]: s for s in seeds}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    n_closed = min(args.n_closed, len(seeds))
    if CLOSED_IDS_PATH.exists():
        closed_ids = json.loads(CLOSED_IDS_PATH.read_text(encoding="utf-8"))
        closed_seeds = [by_id[i] for i in closed_ids if i in by_id]
        log(f"resume closed-book list: {len(closed_seeds)}")
    else:
        closed_seeds = pick_closed_seeds(seeds, n_closed)
        CLOSED_IDS_PATH.write_text(
            json.dumps([s["id"] for s in closed_seeds], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    all_jobs = [("open", s) for s in seeds] + [("closed", s) for s in closed_seeds]
    log(f"jobs open={len(seeds)} closed={len(closed_seeds)} total={len(all_jobs)} until_peak_min={minutes_until_peak():.0f}")

    tracker = CostTracker(cap_cny=args.cap_cny)
    if COST_RUNNING_PATH.exists():
        try:
            data = json.loads(COST_RUNNING_PATH.read_text(encoding="utf-8"))
            for m, rec in (data.get("per_model") or {}).items():
                if m in tracker.input_tokens:
                    tracker.input_tokens[m] = int(rec.get("input_tokens") or 0)
                    tracker.output_tokens[m] = int(rec.get("output_tokens") or 0)
                    tracker.calls[m] = int(rec.get("calls") or 0)
            log(f"restored running cost cny={tracker.cny():.4f} from {COST_RUNNING_PATH}")
        except Exception as exc:
            log(f"could not restore running cost: {type(exc).__name__}: {exc}")

    bal0 = fetch_balance()
    START_BAL_PATH.write_text(json.dumps(bal0, indent=2), encoding="utf-8")
    if (bal0.get("total_balance") or 0) < (RESERVE_CNY + 1):
        log("ERROR: balance too low to run safely")
        return 1

    lock = asyncio.Lock()
    stopped_reason = None
    async with httpx.AsyncClient() as client:
        try:
            await smoke(client, tracker, lock)
        except (CostCapError, PeakError) as exc:
            log(f"stopped during smoke: {exc}")
            return 1

        raw_gens = index_raw(RAW_GEN_PATH)
        gen_needed = [
            (mode, s, f"{s['id']}-flash-{mode}")
            for mode, s in all_jobs
            if not (
                (raw_gens.get(f"{s['id']}-flash-{mode}") or {}).get("gen")
                and (
                    (raw_gens[f"{s['id']}-flash-{mode}"]["gen"].get("answer"))
                    or (raw_gens[f"{s['id']}-flash-{mode}"]["gen"].get("explanation"))
                )
            )
        ]
        log(f"generate jobs: {len(gen_needed)} (already {len(all_jobs) - len(gen_needed)})")

        async def gen_one(job):
            mode, seed, rid = job
            raw_row = {
                "id": rid, "seed_id": seed["id"], "mode": mode, "error": None,
                "raw": "", "gen": None, "usage": {}, "latency_ms_generate": 0,
            }
            try:
                content, usage, lat = await chat(
                    client, tracker, lock, GEN_MODEL, gen_messages(seed, mode), GEN_MAX_TOKENS
                )
                raw_row.update(raw=content, usage=usage, latency_ms_generate=lat)
                try:
                    raw_row["gen"] = extract_json_lenient(content)
                except Exception as exc:
                    raw_row["error"] = f"json: {type(exc).__name__}: {redact(str(exc))[:240]}"
            except (CostCapError, PeakError):
                raise
            except Exception as exc:
                raw_row["error"] = f"{type(exc).__name__}: {redact(str(exc))[:300]}"
            async with lock:
                append_jsonl(RAW_GEN_PATH, raw_row)
                if tracker.cny() >= args.cap_cny - RESERVE_CNY:
                    tracker.stopped = True
                    tracker.stop_reason = f"cost reached reserve (¥{tracker.cny():.3f} / cap ¥{args.cap_cny})"
                    raise CostCapError(tracker.stop_reason)

        try:
            if gen_needed:
                await run_jobs("generate", gen_needed, gen_one, CONCURRENCY)
        except (CostCapError, PeakError) as exc:
            stopped_reason = str(exc)
            log(f"stopped during generate: {exc}")

        raw_gens = index_raw(RAW_GEN_PATH)
        raw_judges = index_raw(RAW_JUDGE_PATH)
        judge_needed = []
        for mode, s in all_jobs:
            rid = f"{s['id']}-flash-{mode}"
            grow = raw_gens.get(rid) or {}
            gen = grow.get("gen") or {}
            if not (gen.get("answer") or gen.get("explanation")):
                continue
            if rid in raw_judges:
                continue
            judge_needed.append((mode, s, rid, gen, grow.get("latency_ms_generate") or 0))
        log(f"judge jobs: {len(judge_needed)}")

        async def judge_one(job):
            mode, seed, rid, gen, _ = job
            raw_row = {
                "id": rid, "seed_id": seed["id"], "mode": mode, "error": None,
                "raw": "", "judge": None, "usage": {}, "latency_ms_judge": 0,
            }
            try:
                content, usage, lat = await chat(
                    client, tracker, lock, JUDGE_MODEL, judge_messages(seed, gen), JUDGE_MAX_TOKENS
                )
                raw_row.update(raw=content, usage=usage, latency_ms_judge=lat)
                if not (content or "").strip():
                    raw_row["error"] = "empty judge content"
                else:
                    try:
                        raw_row["judge"] = extract_json_lenient(content)
                    except Exception as exc:
                        raw_row["error"] = f"json: {type(exc).__name__}: {redact(str(exc))[:240]}"
            except (CostCapError, PeakError):
                raise
            except Exception as exc:
                raw_row["error"] = f"{type(exc).__name__}: {redact(str(exc))[:300]}"
            async with lock:
                append_jsonl(RAW_JUDGE_PATH, raw_row)
                if tracker.cny() >= args.cap_cny - RESERVE_CNY:
                    tracker.stopped = True
                    tracker.stop_reason = f"cost reached reserve (¥{tracker.cny():.3f} / cap ¥{args.cap_cny})"
                    raise CostCapError(tracker.stop_reason)

        try:
            if judge_needed and not stopped_reason:
                await run_jobs("judge", judge_needed, judge_one, CONCURRENCY)
        except (CostCapError, PeakError) as exc:
            stopped_reason = str(exc)
            log(f"stopped during judge: {exc}")

        try:
            bal1 = fetch_balance()
        except Exception as exc:
            bal1 = {"total_balance": None, "error": type(exc).__name__}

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
            s, grow["gen"], (jrow or {}).get("judge"), mode,
            grow.get("latency_ms_generate") or 0,
            (jrow or {}).get("latency_ms_judge") or 0,
            judge_error=(jrow or {}).get("error") if jrow is not None else "judge_not_run",
        )
        (open_recs if mode == "open" else closed_recs).append(rec)

    write_jsonl(OPEN_PATH, open_recs)
    write_jsonl(CLOSED_PATH, closed_recs)
    cost = tracker.as_dict()
    cost.update(
        balance_before_cny=bal0.get("total_balance"),
        balance_after_cny=bal1.get("total_balance"),
        stopped_reason=stopped_reason,
        reserve_cny=RESERVE_CNY,
        cap_cny=args.cap_cny,
    )
    if bal0.get("total_balance") is not None and bal1.get("total_balance") is not None:
        cost["balance_delta_cny"] = round(bal0["total_balance"] - bal1["total_balance"], 4)
    COST_PATH.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    save_running_cost(tracker)

    summary = build_summary(seeds, closed_seeds, open_recs, closed_recs, raw_gens, raw_judges, cost, stopped_reason)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def assemble_offline(args: argparse.Namespace) -> dict:
    """Assemble saved raw generations, judges, and model_check responses with zero API calls."""
    import model_contradiction as mc

    seeds = load_filtered_seeds(args)
    if not seeds:
        raise SystemExit(f"no seeds loaded from {args.seeds}")
    by_id = {s["id"]: s for s in seeds}
    replay_path = OUT_DIR / "model_check" / "responses.jsonl"
    if replay_path.exists():
        mc.set_default_client(mc.ReplayClient(replay_path))
    else:
        mc.set_default_client(None)

    if CLOSED_IDS_PATH.exists():
        closed_ids = json.loads(CLOSED_IDS_PATH.read_text(encoding="utf-8"))
        closed_seeds = [by_id[i] for i in closed_ids if i in by_id]
    else:
        closed_seeds = pick_closed_seeds(seeds, min(args.n_closed, len(seeds)))

    raw_gens = index_raw(RAW_GEN_PATH)
    raw_judges = index_raw(RAW_JUDGE_PATH)
    open_recs, closed_recs = [], []
    for mode, s in [("open", s) for s in seeds] + [("closed", s) for s in closed_seeds]:
        rid = f"{s['id']}-flash-{mode}"
        grow = raw_gens.get(rid)
        if not grow or not grow.get("gen"):
            continue
        jrow = raw_judges.get(rid)
        rec = assemble(
            s, grow["gen"], (jrow or {}).get("judge"), mode,
            grow.get("latency_ms_generate") or 0,
            (jrow or {}).get("latency_ms_judge") or 0,
            judge_error=(jrow or {}).get("error") if jrow is not None else "judge_not_run",
        )
        (open_recs if mode == "open" else closed_recs).append(rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OPEN_PATH, open_recs)
    write_jsonl(CLOSED_PATH, closed_recs)
    cost = json.loads(COST_RUNNING_PATH.read_text(encoding="utf-8")) if COST_RUNNING_PATH.exists() else {}
    COST_PATH.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    summary = build_summary(seeds, closed_seeds, open_recs, closed_recs, raw_gens, raw_judges, cost, None)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps(dry_run_report(args), ensure_ascii=False, indent=2))
        return 0
    if args.assemble_offline:
        print(json.dumps(assemble_offline(args), ensure_ascii=False, indent=2))
        return 0
    return asyncio.run(run_live(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
