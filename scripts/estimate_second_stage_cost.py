"""离线估算第二阶段模型矛盾检查的费用 / Offline cost estimate for the model second stage.

No API calls. Counts the Part 97 regulation records the script currently passes
(open + closed), measures their real prompt size with the second-stage prompt,
and adds projected Chinese regulation records. Prices: deepseek-v4-pro
$0.66 / $1.98 per 1M input / output tokens; CNY_PER_USD from common.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CNY_PER_USD, PRICES, load_jsonl, official_regulation_text  # noqa: E402
from model_contradiction import MAX_OUTPUT_TOKENS, SYSTEM_PROMPT, build_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-v4-pro"
EN_CHARS_PER_TOKEN = 3.5          # conservative for English (DeepSeek tokenizer ~3.5-4)
ZH_TOKENS_PER_CHAR = 0.7          # conservative for Chinese (~0.6 per CJK char)
# 假设 / assumptions for Chinese (no Chinese regulation records exist yet):
CN_SEEDS = 90                     # projected Chinese regulation seeds
CN_CORPUS_REG_ITEMS = 300         # ASSUMED regulation items in the CN corpus (CRAC pools); unverified
CN_RECORDS_PER_ITEM = 2           # open + closed; upper bound: assume every record is a script pass
CN_CHARS_PER_RECORD = 1200        # official article ~400 + answer/explanation ~800 CJK chars


def main() -> int:
    seeds = {s["id"]: s for s in load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl")}
    sys_tokens = len(SYSTEM_PROMPT) / EN_CHARS_PER_TOKEN
    n_en, en_in = 0, 0.0
    for name in ("open.jsonl", "closed.jsonl"):
        for r in load_jsonl(ROOT / "data/verified/fcc_part97" / name):
            if r.get("pool") != "part97" or not r.get("verified"):
                continue
            prompt = build_prompt(official_regulation_text(seeds[r["seed_id"]]),
                                  r.get("answer") or "", r.get("explanation") or "")
            n_en += 1
            en_in += sys_tokens + len(prompt) / EN_CHARS_PER_TOKEN
    n_cn = (CN_SEEDS + CN_CORPUS_REG_ITEMS) * CN_RECORDS_PER_ITEM
    cn_in = n_cn * (sys_tokens + CN_CHARS_PER_RECORD * ZH_TOKENS_PER_CHAR)
    price = PRICES[MODEL]

    def cost(n: int, tin: float) -> dict:
        tout = n * MAX_OUTPUT_TOKENS
        usd = tin / 1e6 * price["input"] + tout / 1e6 * price["output"]
        return {"records": n, "input_tokens": round(tin), "output_tokens_max": tout,
                "usd": round(usd, 4), "cny": round(usd * CNY_PER_USD, 4)}

    out = {
        "model": MODEL, "price_per_1m_usd": price, "cny_per_usd": CNY_PER_USD,
        "part97_current_passes": cost(n_en, en_in),
        "chinese_projected": cost(n_cn, cn_in),
        "total": cost(n_en + n_cn, en_in + cn_in),
        "assumptions": {
            "en_chars_per_token": EN_CHARS_PER_TOKEN, "zh_tokens_per_char": ZH_TOKENS_PER_CHAR,
            "cn_seeds": CN_SEEDS, "cn_corpus_reg_items_assumed": CN_CORPUS_REG_ITEMS,
            "cn_records_per_item": CN_RECORDS_PER_ITEM, "cn_chars_per_record": CN_CHARS_PER_RECORD,
            "output_tokens_per_call": MAX_OUTPUT_TOKENS,
            "note": "upper bound: output at max_tokens; every Chinese record assumed to be a script pass",
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
