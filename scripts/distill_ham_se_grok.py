#!/usr/bin/env python3
"""Distill Amateur Radio Stack Exchange (CC BY-SA 4.0) practical Q&As into clean
bilingual (EN + ZH) practitioner SFT dialogues via the xAI Grok API.

Usage:
  # 1. Estimate token count & cost without spending anything:
  python scripts/distill_ham_se_grok.py --limit 1000 --dry-run

  # 2. Run with XAI_API_KEY (from environment or .env):
  set XAI_API_KEY=xai-...
  python scripts/distill_ham_se_grok.py --limit 1000 --cap-usd 3.0 --concurrency 8

Outputs (resumable JSONL):
  data/verified/ham_se_grok/distilled_bilingual.jsonl   (full records with CC BY-SA attribution)
  data/verified/ham_se_grok/cost_summary.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4-1-fast-non-reasoning"

# Reference USD per 1M tokens for budget tracking (conservative defaults)
GROK_PRICES_PER_M = {
    "grok-4-1-fast-non-reasoning": {"input": 0.20, "output": 0.50},
    "grok-4-1-fast-reasoning": {"input": 0.20, "output": 0.50},
    "grok-4-fast-non-reasoning": {"input": 0.20, "output": 0.50},
    "grok-3-mini": {"input": 0.30, "output": 0.50},
    "grok-3": {"input": 3.00, "output": 15.00},
}

DISTILL_SYSTEM = """You are an experienced Elmer (senior amateur radio operator and RF engineer) creating practical, high-accuracy bilingual (English + Chinese) SFT training dialogues from real Amateur Radio Stack Exchange Q&As.

Given one real ham-radio question and its top community answer(s), return STRICT JSON with this exact schema:
{
  "keep": true,
  "drop_reason": "",
  "category": "antenna|rf_circuit|troubleshooting|digital_modes|propagation|operating|sdr|regulations|satellites|power_safety",
  "en_user": "...",
  "en_assistant": "...",
  "zh_user": "...",
  "zh_assistant": "..."
}

Hard quality rules:
1. Set "keep": false if the question depends on a missing image/schematic, is purely meta/site-policy, is US-only obsolete trivia with no practical value, or the answer is vague/unreliable.
2. Make en_user and zh_user sound like a real ham operator asking a practical question (NOT a copy-pasted forum post with greetings/edits/thanks). For US-specific legal questions, explicitly state "in the US (FCC Part 97)" in both EN and ZH so the model never confuses FCC rules with China CRAC rules!
3. Make en_assistant and zh_assistant crisp, actionable, technically rigorous Elmer advice: give the direct conclusion first, then clear physics/engineering reasoning, step-by-step bench/field diagnostics or calculations (with units), and RF/electrical safety notes when relevant.
4. NEVER include meta-phrases like "According to Stack Exchange", "The accepted answer says", "gold answer", "no numeric calculation needed", or invented question IDs/regulation numbers.
5. Use authentic Chinese amateur radio terminology in zh_user/zh_assistant (e.g., 驻波比/SWR、巴伦/Balun、馈线、共模电流、天调、倒V/偶极/八木、中继频差、亚音 CTCSS、呼号、底噪、插损、通联).
6. Output ONLY valid JSON (no markdown fences)."""

USER_TEMPLATE = """Tags: {tags}
Question Score: {q_score} | Top Answer Score: {a_score} (Accepted: {is_accepted})

[Question Title]
{title}

[Question Body]
{q_body}

[Top Community Answer]
{a_body}{runner_up_block}"""


def load_xai_key() -> str:
    for var in ("XAI_API_KEY", "GROK_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    env_file = ROOT / ".env"
    if env_file.is_file():
        for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            if k.strip() in ("XAI_API_KEY", "GROK_API_KEY") and v.strip():
                return v.strip().strip("\"'")
    return ""


def parse_json_reply(raw: str) -> dict:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def build_prompt(row: dict) -> str:
    ru = row.get("runner_up_answer")
    ru_block = ""
    if ru:
        ru_block = f"\n\n[Additional High-Vote Answer (Score {ru['score']})]\n{ru['text']}"
    return USER_TEMPLATE.format(
        tags=", ".join(row.get("tags") or []),
        q_score=row.get("q_score", 0),
        a_score=row.get("a_score", 0),
        is_accepted=row.get("is_accepted", False),
        title=row["title"],
        q_body=row["question_body"],
        a_body=row["answer_body"],
        runner_up_block=ru_block,
    )


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def main() -> int:
    ap = argparse.ArgumentParser(description="Distill Ham.SE practical Q&As with Grok API")
    ap.add_argument("--input", default=str(ROOT / "data/raw/ham_stackexchange/ham_se_qa_raw.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/verified/ham_se_grok/distilled_bilingual.jsonl"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=1000, help="Max top-ranked items to process (0 = all)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, default=3.0, help="Hard USD spending cap")
    ap.add_argument("--dry-run", action="store_true", help="Estimate tokens & cost without calling API")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out)
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass

    todo = [r for r in rows if r["id"] not in done_ids]
    prices = GROK_PRICES_PER_M.get(args.model, {"input": 0.20, "output": 0.50})

    est_in = sum(estimate_tokens(DISTILL_SYSTEM + build_prompt(r)) for r in todo)
    est_out = len(todo) * 750  # ~350 EN + ~400 ZH tokens per bilingual pair
    est_usd = (est_in / 1e6) * prices["input"] + (est_out / 1e6) * prices["output"]
    print(
        f"[ham-se-grok] model={args.model} total={len(rows)} already_done={len(done_ids)} "
        f"todo={len(todo)} | est_in={est_in:,} tok est_out={est_out:,} tok est_cost=${est_usd:.3f} USD (cap=${args.cap_usd:.2f})",
        flush=True,
    )
    if args.dry_run or not todo:
        return 0

    api_key = load_xai_key()
    if not api_key:
        print("ERROR: Missing XAI_API_KEY (or GROK_API_KEY) in environment or .env", file=sys.stderr)
        return 2

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=XAI_BASE_URL, timeout=90.0)
    hidx = holdout.build_content_index()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    stop_flag = threading.Event()
    totals = {"in_tok": 0, "out_tok": 0, "ok": 0, "kept": 0, "dropped": 0, "err": 0}
    t0 = time.time()

    def _cost_usd() -> float:
        return (totals["in_tok"] / 1e6) * prices["input"] + (totals["out_tok"] / 1e6) * prices["output"]

    def _worker(row: dict) -> None:
        if stop_flag.is_set():
            return
        prompt = build_prompt(row)
        last_err = None
        for attempt in range(3):
            if stop_flag.is_set():
                return
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": DISTILL_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=1600,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content or ""
                data = parse_json_reply(content)
                usage = getattr(resp, "usage", None)
                in_t = int(getattr(usage, "prompt_tokens", 0) or estimate_tokens(DISTILL_SYSTEM + prompt))
                out_t = int(getattr(usage, "completion_tokens", 0) or estimate_tokens(content))

                keep = bool(data.get("keep"))
                drop_reason = str(data.get("drop_reason") or "")
                en_u = str(data.get("en_user") or "").strip()
                en_a = str(data.get("en_assistant") or "").strip()
                zh_u = str(data.get("zh_user") or "").strip()
                zh_a = str(data.get("zh_assistant") or "").strip()
                if keep and (len(en_u) < 15 or len(en_a) < 80 or len(zh_u) < 8 or len(zh_a) < 60):
                    keep = False
                    drop_reason = "too_short_after_distill"
                if keep and (
                    holdout.content_leaks({"question": en_u, "prompt": en_u}, hidx)
                    or holdout.content_leaks({"question": zh_u, "prompt": zh_u}, hidx)
                ):
                    keep = False
                    drop_reason = "holdout_leak"

                rec = {
                    "id": row["id"],
                    "source": row["source"],
                    "license": row["license"],
                    "source_url": row["source_url"],
                    "tags": row["tags"],
                    "q_score": row["q_score"],
                    "a_score": row["a_score"],
                    "model": args.model,
                    "keep": keep,
                    "drop_reason": drop_reason,
                    "category": str(data.get("category") or "other"),
                    "en_user": en_u if keep else "",
                    "en_assistant": en_a if keep else "",
                    "zh_user": zh_u if keep else "",
                    "zh_assistant": zh_a if keep else "",
                }
                with lock:
                    totals["in_tok"] += in_t
                    totals["out_tok"] += out_t
                    totals["ok"] += 1
                    totals["kept" if keep else "dropped"] += 1
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cur_usd = _cost_usd()
                    if totals["ok"] % 25 == 0 or totals["ok"] == len(todo):
                        print(
                            f"[ham-se-grok] {totals['ok']}/{len(todo)} kept={totals['kept']} "
                            f"drop={totals['dropped']} err={totals['err']} "
                            f"cost=${cur_usd:.3f} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                    if cur_usd >= args.cap_usd:
                        print(f"[ham-se-grok] Reached cap ${cur_usd:.3f} >= ${args.cap_usd:.2f}, stopping.", flush=True)
                        stop_flag.set()
                return
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        with lock:
            totals["err"] += 1
            print(f"[ham-se-grok] ERROR on {row['id']}: {last_err!r}", file=sys.stderr, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(_worker, todo))

    summary = {
        "model": args.model,
        "out": str(out_path),
        "processed": totals["ok"],
        "kept": totals["kept"],
        "dropped": totals["dropped"],
        "errors": totals["err"],
        "input_tokens": totals["in_tok"],
        "output_tokens": totals["out_tok"],
        "estimated_usd": round(_cost_usd(), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_path.parent / "cost_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
