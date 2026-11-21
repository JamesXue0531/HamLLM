"""第 7 轮真模型校准 / Round-7 real-model calibration of the contradiction check.

James approved (2026-11-20 19:23 America/New_York) a budget of about ¥1.00
(hard stop). deepseek-v4-pro, non-thinking, off-peak only. Only public
regulation text and our generated answers are sent. The key is read from
DEEPSEEK_API_KEY and never printed or stored.

  python scripts/calibrate_model_r7.py smoke   # 3 records
  python scripts/calibrate_model_r7.py full    # everything (resumes; never re-calls a saved prompt)
  python scripts/calibrate_model_r7.py gold    # verbatim-gold self-check on what is left (cap ¥0.95)
  python scripts/calibrate_model_r7.py report  # offline: evaluate from saved responses

Raw responses: data/verified/fcc_part97/model_calibration_r7/responses.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_contradiction as mc  # noqa: E402
from calibration_items_r7 import all_items  # noqa: E402
from common import CNY_PER_USD, ROOT, official_regulation_text, require_offpeak, score_record  # noqa: E402

OUT = ROOT / "data/verified/fcc_part97/model_calibration_r7"
RESP = OUT / "responses.jsonl"
CAP_CNY = 1.00
PASS_JUDGE = {"steps": [{"step": "s", "verdict": "pass"}]}
SMOKE_IDS = ["review_r6-00", "review_r6-21", "fcc-part97-97.101-flash-open"]
GROUP_ORDER = {"counterexample": 0, "known_good": 1, "real": 2, "gold_self": 3}
GOLD_CAP_CNY = 0.95  # gold self-check runs last on what is left, with a margin under the ¥1.00 cap


def gold_items() -> list[dict]:
    """Verbatim gold answer of every Part 97 seed scored against its own official text."""
    from common import load_jsonl
    seeds = [s for s in load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl") if s.get("type") == "regulation"]
    items = [{"id": "gold-" + s["id"], "group": "gold_self", "source": "verbatim gold", "seed": s,
              "answer": s["gold_answer"], "explanation": ""} for s in seeds]
    return sorted(items, key=lambda i: len(official_regulation_text(i["seed"])) + len(i["answer"]))


class _No:
    def complete(self, system, user):
        return '{"contradicts": "no", "span": ""}', {}


def _saved() -> list[dict]:
    if not RESP.exists():
        return []
    return [json.loads(x) for x in RESP.read_text(encoding="utf-8").splitlines() if x.strip()]


def _prompt(item: dict) -> str:
    return mc.build_prompt(official_regulation_text(item["seed"]), item["answer"], item["explanation"])


def call(items: list[dict], cap_cny: float = CAP_CNY) -> dict:
    require_offpeak()
    saved = _saved()
    by_key = {r["key"]: r for r in saved}
    ledger = mc.Ledger(min(cap_cny, CAP_CNY), CNY_PER_USD)
    ledger.usd = sum(float(r.get("usd") or 0) for r in saved)  # cumulative across smoke + full
    client = mc.OpenAICompatibleClient(log_dir=OUT, ledger=ledger)
    stopped, n_new, errors = "", 0, Counter()
    for it in items:
        user = _prompt(it)
        if mc.lookup_response(by_key, mc.SYSTEM_PROMPT, user) is not None:
            continue
        client.tag = it["id"]
        try:
            client.complete(mc.SYSTEM_PROMPT, user)
            n_new += 1
            # Re-read after append so a later resume still sees the new versioned key.
            by_key[mc.prompt_key(mc.SYSTEM_PROMPT, user)] = {"key": mc.prompt_key(mc.SYSTEM_PROMPT, user),
                                                             "prompt_version": mc.PROMPT_VERSION}
        except mc.BudgetExceeded as exc:
            stopped = str(exc)
            break
        except Exception as exc:  # report type only (no request details, no key)
            errors[type(exc).__name__] += 1
            if sum(errors.values()) >= 3:
                stopped = f"3 client errors: {dict(errors)}"
                break
    return {"new_calls": n_new, "stopped": stopped, "errors": dict(errors),
            "cumulative_usd": round(ledger.usd, 6), "cumulative_cny": round(ledger.usd * CNY_PER_USD, 4)}


def evaluate(items: list[dict]) -> dict:
    replay = mc.ReplayClient(RESP) if RESP.exists() else None
    rows = []
    for it in items:
        rules = score_record(it["seed"], it["answer"], it["explanation"], "", PASS_JUDGE, contradiction_client=_No())
        final = score_record(it["seed"], it["answer"], it["explanation"], "", PASS_JUDGE,
                             contradiction_client=replay)
        user = _prompt(it)
        raw = mc.lookup_response(replay.by_key, mc.SYSTEM_PROMPT, user) if replay else None
        model = (mc.parse_reply(raw["content"], f"{it['answer']}\n{it['explanation']}") if raw
                 else mc.Check("not_run"))
        rows.append({
            "id": it["id"], "group": it["group"], "source": it["source"], "note": it.get("note", ""),
            "answer": it["answer"][:300],
            "rules_verdict": rules["verdict"], "rules_reasons": rules["contradictions"][:2],
            "model_status": model.status, "model_span": model.span, "model_note": model.note,
            "final_verdict": final["verdict"], "final_verified": final["verified"],
            "finish_reason": raw.get("finish_reason") if raw else None,
            "reasoning_tokens": ((raw or {}).get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens") if raw else None,
        })
    return {"rows": rows}


def summarize(rows: list[dict]) -> dict:
    s: dict = {}
    for g in ("counterexample", "known_good", "real", "gold_self"):
        sub = [r for r in rows if r["group"] == g]
        s[g] = {
            "n": len(sub),
            "final": dict(Counter(r["final_verdict"] for r in sub)),
            "rules": dict(Counter(r["rules_verdict"] for r in sub)),
            "model": dict(Counter(r["model_status"] for r in sub)),
        }
    s["counterexamples_verified"] = [r["id"] for r in rows if r["group"] == "counterexample" and r["final_verified"]]
    s["known_good_false_fail"] = [r["id"] for r in rows if r["group"] == "known_good" and r["final_verdict"] == "fail"]
    s["known_good_model_flagged"] = [r["id"] for r in rows if r["group"] == "known_good" and r["model_status"] == "contradicts"]
    s["gold_self_checked"] = sum(1 for r in rows if r["group"] == "gold_self" and r["model_status"] != "not_run")
    s["gold_self_model_flagged"] = [r["id"] for r in rows if r["group"] == "gold_self" and r["model_status"] == "contradicts"]
    s["real_model_fail"] = [r["id"] for r in rows if r["group"] == "real" and r["model_status"] == "contradicts"]
    return s


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else "report"
    items = sorted(all_items(), key=lambda i: GROUP_ORDER[i["group"]]) + gold_items()
    info = {}
    if mode == "smoke":
        info = call([i for i in items if i["id"] in SMOKE_IDS])
    elif mode == "full":
        info = call([i for i in items if i["group"] != "gold_self"])
    elif mode == "gold":
        info = call([i for i in items if i["group"] == "gold_self"], cap_cny=GOLD_CAP_CNY)
    ev = evaluate(items)
    rows = ev["rows"]
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M") + " America/New_York"
    saved = _saved()
    usage = Counter()
    for r in saved:
        u = r.get("usage") or {}
        usage["calls"] += 1
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["cache_hit"] += int(u.get("prompt_cache_hit_tokens") or 0)
        usage["cache_miss"] += int(u.get("prompt_cache_miss_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        usage["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        usage["empty_content"] += int(not (r.get("content") or "").strip())
    usd = sum(float(r.get("usd") or 0) for r in saved)
    report = {"at": now, "mode": mode, "call_info": info, "model": "deepseek-v4-pro (thinking disabled)",
              "prompt_version": mc.PROMPT_VERSION, "max_tokens": mc.MAX_OUTPUT_TOKENS,
              "usage": dict(usage), "usd": round(usd, 6), "cny": round(usd * CNY_PER_USD, 4),
              "cap_cny": CAP_CNY, "summary": summarize(rows), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("mode", "call_info", "usage", "usd", "cny")}, ensure_ascii=False))
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
