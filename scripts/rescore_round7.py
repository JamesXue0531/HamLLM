"""Offline round-7 rescore of data/verified/fcc_part97 (no new API calls).

第 7 轮：模型矛盾检查成为法规题必经步骤。用校准时保存的真模型回复（按提示哈希回放）
重判；没有保存回复的法规记录记 unsure。
Round 7: the model contradiction check is mandatory for regulation records.
Saved real-model responses from the round-7 calibration are replayed by prompt
hash; a regulation record without a saved response ends unsure.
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
import model_contradiction as mc  # noqa: E402

# Paths now come from common.ROOT; kept explicit so this always rescores the checkout this
# script lives in (e.g. a git worktree) instead.
ROOT = Path(__file__).resolve().parents[1]
R.SEEDS_PATH = ROOT / "data/seeds/fcc_part97.jsonl"
R.OUT_DIR = ROOT / "data/verified/fcc_part97"
R.OPEN_PATH = R.OUT_DIR / "open.jsonl"
R.CLOSED_PATH = R.OUT_DIR / "closed.jsonl"
R.SUMMARY_PATH = R.OUT_DIR / "summary.json"
OUT = R.OPEN_PATH.parent / "verdict_rescore_round7.json"
OUT_REL = "data/verified/fcc_part97/verdict_rescore_round7.json"
RESP = R.OUT_DIR / "model_calibration_r7/responses.jsonl"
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
    replay = mc.ReplayClient(RESP)
    mc.set_default_client(replay)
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
        "round": 7,
        "reason": (
            "Round 7 (review r6): mandatory model contradiction check for regulation records "
            "(deepseek-v4-pro, non-thinking, replayed from saved calibration responses); "
            "rule fixes: 'at intervals not exceeding N' == 'at least every N', younger/older-than "
            "direction words, no wrong-section fail for faithful one-line answers."
        ),
        "status": "round 7 approved by James; review pending; local only, not pushed",
        "offline": True,
        "api_called": False,  # this rescore replays; calibration calls are in model_calibration_r7/
        "model_check": "mandatory; replayed from data/verified/fcc_part97/model_calibration_r7/responses.jsonl",
        "replay_misses": None,
        "key_fact_coverage_threshold": KEY_FACT_COVERAGE_THRESHOLD,
        "before": {m: counts(before[m]) for m in before},
        "after": {m: counts(after[m]) for m in after},
        "n_changed": len(changed),
        "changed": changed,
        "n_gold_policy_only_changed": len(policy_changed),
        "gold_policy_only_changed": policy_changed,
        "rescored_at": now.strftime("%Y-%m-%d %H:%M") + " America/New_York",
    }
    report["replay_misses"] = replay.misses
    for item in changed + policy_changed:
        rec = next(r for r in new_open + new_closed if r["id"] == item["id"])
        item["model_check"] = (rec.get("verdicts") or {}).get("model_check")
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Keep summary.json counts in step with the rescored files.
    summary_path = R.SUMMARY_PATH
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["open_by_pool"] = counts(new_open)["by_pool"]
    summary["closed_by_pool"] = counts(new_closed)["by_pool"]
    summary["error_types"] = R._error_types({}, {}, new_open + new_closed) | {
        k: v for k, v in (summary.get("error_types") or {}).items() if k.startswith(("gen:", "judge:"))}
    summary.setdefault("rescores", {})["round7_mandatory_model_check"] = {
        "n_changed": len(changed), "report": OUT_REL, "at": report["rescored_at"],
        "offline": True, "api_called": False}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_changed": len(changed), "policy_only": len(policy_changed),
                      "after": report["after"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
