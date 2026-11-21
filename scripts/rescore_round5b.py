"""Offline round-5b rescore of data/verified/fcc_part97 (no API, no network).

第 5b 轮离线重判：限定方向词、否定义务、被动语态、中文“只能”、中文谓语、
表格逐格比对、聚焦覆盖率。模型第二阶段默认关闭，这里不调用。
Round 5b: bound direction, negated obligation, passive voice, Chinese only-words
and predicates, cell-by-cell answer tables, focused coverage for faithful short
paraphrases. The model second stage stays disabled (no client passed).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import KEY_FACT_COVERAGE_THRESHOLD, load_jsonl, official_regulation_text  # noqa: E402
from regulation_check import official_key_fact_coverage  # noqa: E402
import run_fcc_part97 as R  # noqa: E402

# Paths now come from common.ROOT; kept explicit so this always rescores the checkout this
# script lives in (e.g. a git worktree) instead.
ROOT = Path(__file__).resolve().parents[1]
R.SEEDS_PATH = ROOT / "data/seeds/fcc_part97.jsonl"
R.OUT_DIR = ROOT / "data/verified/fcc_part97"
R.OPEN_PATH = R.OUT_DIR / "open.jsonl"
R.CLOSED_PATH = R.OUT_DIR / "closed.jsonl"
R.SUMMARY_PATH = R.OUT_DIR / "summary.json"
OUT = R.OPEN_PATH.parent / "verdict_rescore_round5b.json"
OUT_REL = "data/verified/fcc_part97/verdict_rescore_round5b.json"
POOLS = ("technician", "general", "extra", "part97")


def counts(recs: list[dict]) -> dict:
    by_pool: dict = {}
    for rec in recs:
        p = rec.get("pool") or "other"
        b = R._verdict_bucket(rec)
        d = by_pool.setdefault(p, {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0})
        d["attempted"] += 1
        d[b] += 1
    tot = {"attempted": 0, "verified": 0, "unsure": 0, "fail": 0}
    for d in by_pool.values():
        for k in tot:
            tot[k] += d[k]
    return {"by_pool": by_pool, "totals": tot}


def main() -> int:
    seeds = {s["id"]: s for s in load_jsonl(R.SEEDS_PATH)}
    before = {m: load_jsonl(p) for m, p in (("open", R.OPEN_PATH), ("closed", R.CLOSED_PATH))}
    old_by_id = {r["id"]: r for m in before for r in before[m]}
    new_by_mode = {}
    for mode, path in (("open", R.OPEN_PATH), ("closed", R.CLOSED_PATH)):
        rows = []
        for rec in before[mode]:
            v = rec.get("verdicts") or {}
            ignored = v.get("model_overall_ignored") or {}
            # Same judge input as the saved record: steps plus the model's own
            # overall fields (which the script ignores for the verdict).
            judge = {
                "fabrication": v.get("fabrication", False),
                "steps": v.get("judge_steps") or [],
                "notes": v.get("notes") or "",
                "verdict": ignored.get("verdict"),
                "final_correct": ignored.get("final_correct"),
                "explanation_error": ignored.get("explanation_error"),
            }
            gen = {k: rec.get(k) for k in ("question", "answer", "explanation", "netlist")}
            rows.append(R.assemble(
                seeds[rec["seed_id"]], gen, judge, rec.get("mode") or mode,
                rec.get("latency_ms_generate") or 0, rec.get("latency_ms_judge") or 0,
                rec.get("judge_error"),
            ))
        R.write_jsonl(path, rows)
        new_by_mode[mode] = rows
    new_open, new_closed = new_by_mode["open"], new_by_mode["closed"]
    after = {"open": new_open, "closed": new_closed}
    changed, policy_changed = [], []
    for rec in new_open + new_closed:
        old = old_by_id[rec["id"]]
        ov, nv = old.get("verdicts") or {}, rec.get("verdicts") or {}
        seed = seeds[rec["seed_id"]]
        item = {
            "id": rec["id"], "seed_id": rec["seed_id"], "mode": rec.get("mode"), "pool": rec.get("pool"),
            "old_verdict": ov.get("cross_model"), "new_verdict": nv.get("cross_model"),
            "old_verified": bool(old.get("verified")), "new_verified": bool(rec.get("verified")),
            "old_gold_policy": ov.get("gold_policy"), "new_gold_policy": nv.get("gold_policy"),
        }
        if rec.get("type") == "regulation" or rec.get("pool") == "part97":
            item["key_fact_coverage"] = round(official_key_fact_coverage(
                official_regulation_text(seed), f"{rec.get('answer') or ''}\n{rec.get('explanation') or ''}"), 3)
        item["new_reasons"] = [r for r in nv.get("script_reasons") or [] if "step" not in r.lower()]
        if item["old_verdict"] != item["new_verdict"] or item["old_verified"] != item["new_verified"]:
            changed.append(item)
        elif item["old_gold_policy"] != item["new_gold_policy"]:
            policy_changed.append(item)
    now = datetime.now(ZoneInfo("America/New_York"))
    report = {
        "round": "5b",
        "reason": (
            "Round 5b generic regulation checks (测试工程师 r5 probe items 1-5, review r5 items a-d): "
            "limit-direction binding (at least/at most/exceeding/below, 至少/至多/不超过/低于/年满/未满), "
            "minimum/maximum antonyms, optional polarity (not required / 无须 / 不必 / 不需要), passive "
            "'prohibited from V-ing', Chinese 只能/仅能, Chinese predicate after adverbials, "
            "cell-by-cell comparison of tables in the answer, focused coverage for faithful "
            "short paraphrases (claim precision >= 0.6; 0.45 threshold unchanged). "
            "Model second stage disabled. Offline rescore from saved judges."
        ),
        "status": "round 6 review needs James's personal approval; local only, not pushed",
        "offline": True,
        "api_called": False,
        "model_second_stage": "disabled (HAMLLM_MODEL_CONTRADICTION unset, no client)",
        "key_fact_coverage_threshold": KEY_FACT_COVERAGE_THRESHOLD,
        "before": {m: counts(before[m]) for m in before},
        "after": {m: counts(after[m]) for m in after},
        "n_changed": len(changed),
        "changed": changed,
        "n_gold_policy_only_changed": len(policy_changed),
        "gold_policy_only_changed": policy_changed,
        "rescored_at": now.strftime("%Y-%m-%d %H:%M") + " America/New_York",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Keep summary.json counts in step with the rescored files.
    summary_path = R.SUMMARY_PATH
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["open_by_pool"] = counts(new_open)["by_pool"]
    summary["closed_by_pool"] = counts(new_closed)["by_pool"]
    summary["error_types"] = R._error_types({}, {}, new_open + new_closed) | {
        k: v for k, v in (summary.get("error_types") or {}).items() if k.startswith(("gen:", "judge:"))}
    summary.setdefault("rescores", {})["round5b_generic_regulation"] = {
        "n_changed": len(changed), "report": OUT_REL, "at": report["rescored_at"],
        "offline": True, "api_called": False}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_changed": len(changed), "policy_only": len(policy_changed),
                      "after": report["after"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
