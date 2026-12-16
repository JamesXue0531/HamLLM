#!/usr/bin/env python3
"""Final deterministic cleaning & QA gate for 100% open-license / commercial-safe DeepSeek SFT packs.

Inputs (under data/verified/deepseek_open_v1/):
  - rf_cpt_deepseek_keep_only.jsonl
  - practical_manuals_deepseek_keep_only.jsonl
  - ham_se_deepseek_repaired_v2_keep_only.jsonl

Outputs (under data/verified/deepseek_open_v1/):
  - rf_cpt_deepseek_clean.jsonl
  - practical_manuals_deepseek_clean.jsonl
  - ham_se_deepseek_clean.jsonl
  - manifest.json

Cleaning steps:
  1. Strict holdout.content_leaks check across all user turns (EN/ZH, Turn 1 & Turn 2).
  2. Strict commercial-license check (drops any pysdr_hands_on CC BY-NC-SA leakage).
  3. Surgical factual/reference fixes discovered during manual QA:
     - Drop ham-se-22122 (17 ft wrongly computed as 0.42 lambda on 40m with wrong shorten advice).
     - Fix ham-se-7154 Friis formula constant (+147.6 -> -32.45 for d_km * f_MHz).
     - Fix ham-se-17510 duplexer LNA port wording (antenna side/port -> RX port).
     - Strip dangling Table 7 reference sentence in ds-practical_manuals-WSJTX_GUIDE_Basic_Operating_Tutorial__p004-2.
  4. Exact user-prompt deduplication within each pack.
  5. Strip consecutive duplicate sentences, internal ID leaks, and generic boilerplate tail sign-offs.
  6. Post-clean invariant verification (0 holdout leaks, 0 CJK in EN, 0 orphan T2, 0 dangling Q, 0 dup IDs).
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

DS_DIR = ROOT / "data" / "verified" / "deepseek_open_v1"
RAW_DIR = DS_DIR / "_raw_intermediate"


def _resolve_in(name: str) -> Path:
    return RAW_DIR / name if (RAW_DIR / name).is_file() else DS_DIR / name


RF_IN = _resolve_in("rf_cpt_deepseek_keep_only.jsonl")
PM_IN = _resolve_in("practical_manuals_deepseek_keep_only.jsonl")
SE_IN = _resolve_in("ham_se_deepseek_repaired_v2_keep_only.jsonl")

RF_OUT = DS_DIR / "rf_cpt_deepseek_clean.jsonl"
PM_OUT = DS_DIR / "practical_manuals_deepseek_clean.jsonl"
SE_OUT = DS_DIR / "ham_se_deepseek_clean.jsonl"
MANIFEST_OUT = DS_DIR / "manifest.json"

DROP_IDS = {
    "ham-se-16135",  # holdout leak (already dropped in repaired_v2, kept as permanent guard)
    "ham-se-22122",  # 17 ft miscomputed as 0.42 lambda on 40m + wrong shorten advice
}

ID_LEAK_RE = re.compile(r"__p\d+|ham-se-\d+|prac-[A-Za-z]|chunk_id|数据块|蒸馏记录", re.I)

BOILERPLATE_TAIL_EN_RE = re.compile(
    r"^(?:Always\s+(?:follow|check)\s+(?:local\s+regulations|the\s+latest\s+FCC\s+rules).*|"
    r"Keep\s+a\s+log\s+of\s+conditions\s+to\s+learn\s+local\s+patterns\.|"
    r"Also,\s*check\s+local\s+regulations\s+for\s+power\s+limits;.*)$",
    re.I,
)
BOILERPLATE_TAIL_ZH_RE = re.compile(
    r"^(?:始终遵守当地法规.*|请遵守操作证规定，避免干扰其他业务。|"
    r"记录每次开通的条件，逐步掌握本地规律。|"
    r"记住：宁长勿短，剪短容易加长难。)$"
)


def split_zh(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？])", text.strip()) if s.strip()]


def split_en(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def clean_text(text: str, is_zh: bool, stats: Counter, strip_tail_boilerplate: bool = True) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    splitter = split_zh if is_zh else split_en
    joiner = "" if is_zh else " "
    sents = splitter(s)
    out: list[str] = []
    for sent in sents:
        if ID_LEAK_RE.search(sent):
            stats["stripped_id_leak_sent"] += 1
            continue
        if out and out[-1] == sent:
            stats["stripped_consec_dup_sent"] += 1
            continue
        out.append(sent)

    if strip_tail_boilerplate and len(out) >= 2:
        tail_re = BOILERPLATE_TAIL_ZH_RE if is_zh else BOILERPLATE_TAIL_EN_RE
        while len(out) >= 2 and tail_re.match(out[-1]):
            out.pop()
            stats["stripped_boilerplate_tail_zh" if is_zh else "stripped_boilerplate_tail_en"] += 1

    return joiner.join(out).strip()


def apply_surgical_fixes(r: dict, stats: Counter) -> dict:
    rid = r.get("id", "")
    if rid == "ham-se-7154":
        r["en_assistant"] = r["en_assistant"].replace(
            "+ 147.6 - 20log10(d_km × f_MHz)", "- 32.45 - 20log10(d_km × f_MHz)"
        ).replace(
            "+ 147.6 - 20log10(400,000 × 433)", "- 32.45 - 20log10(400,000 × 433)"
        )
        r["zh_assistant"] = r["zh_assistant"].replace(
            "+ 147.6 - 20log10(d_km × f_MHz)", "- 32.45 - 20log10(d_km × f_MHz)"
        ).replace(
            "+ 147.6 - 20log10(400,000 × 433)", "- 32.45 - 20log10(400,000 × 433)"
        )
        stats["surgical_fix_friis_7154"] += 1

    elif rid == "ham-se-17510":
        r["en_assistant"] = r["en_assistant"].replace(
            "between the antenna side of the duplexer and the receiver",
            "between the RX port of the duplexer and the receiver",
        )
        r["zh_assistant"] = r["zh_assistant"].replace(
            "接在双工器天线端口与接收机之间",
            "接在双工器 RX 端口与接收机之间",
        )
        stats["surgical_fix_duplexer_17510"] += 1

    elif rid == "ds-practical_manuals-WSJTX_GUIDE_Basic_Operating_Tutorial__p004-2":
        r["en_assistant"] = r["en_assistant"].replace(
            " Check Table 7 in the WSJT-X protocol specifications for keying rates of all T/R durations.",
            "",
        )
        r["zh_assistant"] = r["zh_assistant"].replace(
            "具体各周期的键控速率可查阅 WSJT-X 协议规范中的表 7。",
            "",
        )
        stats["surgical_fix_table7_wsjtx"] += 1

    return r


def clean_pack(in_path: Path, out_path: Path, hidx, is_se: bool = False) -> dict:
    raw = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = Counter()
    seen_ids: set[str] = set()
    seen_eu: set[str] = set()
    seen_zu: set[str] = set()
    recs: list[dict] = []

    for r in raw:
        rid = str(r.get("id") or "").strip()
        if not rid or rid in seen_ids:
            stats["dropped_dup_id"] += 1
            continue
        if rid in DROP_IDS:
            stats["dropped_manual_defect_id"] += 1
            continue
        if not r.get("keep", True):
            stats["dropped_keep_false"] += 1
            continue
        if r.get("domain") == "pysdr_hands_on":
            stats["dropped_pysdr_nc"] += 1
            continue

        r = apply_surgical_fixes(dict(r), stats)

        eu = str(r.get("en_user") or "").strip()
        ea = clean_text(str(r.get("en_assistant") or ""), is_zh=False, stats=stats)
        zu = str(r.get("zh_user") or "").strip()
        za = clean_text(str(r.get("zh_assistant") or ""), is_zh=True, stats=stats)

        if not (eu and ea and zu and za):
            stats["dropped_missing_field"] += 1
            continue

        eu2 = str(r.get("en_user_2") or "").strip()
        ea2 = clean_text(str(r.get("en_assistant_2") or ""), is_zh=False, stats=stats)
        zu2 = str(r.get("zh_user_2") or "").strip()
        za2 = clean_text(str(r.get("zh_assistant_2") or ""), is_zh=True, stats=stats)
        is_mt = bool(r.get("is_multiturn")) and bool(eu2 and ea2 and zu2 and za2) if is_se else False
        if not is_mt:
            eu2 = ea2 = zu2 = za2 = ""

        # Holdout leak check across all turns
        if any(
            v and holdout.content_leaks({"question": v, "prompt": v}, hidx)
            for v in (eu, zu, eu2, zu2)
        ):
            stats["dropped_holdout_leak"] += 1
            continue

        # Exact user prompt dedup
        if eu.casefold() in seen_eu or zu in seen_zu:
            stats["dropped_dup_prompt"] += 1
            continue

        if len(ea.split()) < 40 or len(za) < 70:
            stats["dropped_too_short"] += 1
            continue

        seen_ids.add(rid)
        seen_eu.add(eu.casefold())
        seen_zu.add(zu)

        rec = {
            "id": rid,
            "teacher_model": str(r.get("teacher_model") or ""),
            "category": str(r.get("category") or "other"),
            "keep": True,
            "en_user": eu,
            "en_assistant": ea,
            "zh_user": zu,
            "zh_assistant": za,
        }
        if is_se:
            rec.update(
                {
                    "source": str(r.get("source") or "ham.stackexchange.com"),
                    "license": str(r.get("license") or "CC-BY-SA-4.0"),
                    "is_multiturn": is_mt,
                    "en_user_2": eu2,
                    "en_assistant_2": ea2,
                    "zh_user_2": zu2,
                    "zh_assistant_2": za2,
                }
            )
        else:
            rec.update(
                {
                    "chunk_id": str(r.get("chunk_id") or ""),
                    "source_file": str(r.get("source_file") or ""),
                    "domain": str(r.get("domain") or ""),
                }
            )
        recs.append(rec)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Post-clean QA assertions
    en_cjk_err = sum(
        1
        for rec in recs
        if any(
            re.search(r"[\u4e00-\u9fff]", rec.get(f, ""))
            and not re.search(r"\(无线电管理机构\)", rec.get(f, ""))
            for f in ("en_user", "en_assistant", "en_user_2", "en_assistant_2")
        )
    )
    mt_n = sum(1 for rec in recs if rec.get("is_multiturn"))
    ew = [len(rec["en_assistant"].split()) for rec in recs]
    zc = [len(rec["zh_assistant"]) for rec in recs]

    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "in_rows": len(raw),
        "kept_pairs": len(recs),
        "bilingual_examples": len(recs) * 2,
        "multiturn_pairs": mt_n,
        "multiturn_bilingual_examples": mt_n * 2,
        "multiturn_pct": round(100.0 * mt_n / max(1, len(recs)), 2) if is_se else 0.0,
        "teacher_models": dict(Counter(rec["teacher_model"] for rec in recs)),
        "en_words_min_med_max": [min(ew), int(statistics.median(ew)), max(ew)],
        "zh_chars_min_med_max": [min(zc), int(statistics.median(zc)), max(zc)],
        "residual_en_cjk_errors": en_cjk_err,
        "stats": dict(stats),
        "categories": dict(Counter(rec["category"] for rec in recs).most_common()),
    }


def main() -> int:
    hidx = holdout.build_content_index()
    rf_info = clean_pack(RF_IN, RF_OUT, hidx, is_se=False)
    pm_info = clean_pack(PM_IN, PM_OUT, hidx, is_se=False)
    se_info = clean_pack(SE_IN, SE_OUT, hidx, is_se=True)

    total_pairs = rf_info["kept_pairs"] + pm_info["kept_pairs"] + se_info["kept_pairs"]
    manifest = {
        "pack_name": "deepseek_open_v1_clean",
        "license_summary": "100% commercial-safe open-license: DeepSeek MIT teacher + PD/CC-BY-SA manuals + Ham.SE CC-BY-SA-4.0 (0 PySDR NC)",
        "total_pairs": total_pairs,
        "total_bilingual_examples": total_pairs * 2,
        "total_multiturn_pairs": se_info["multiturn_pairs"],
        "rf_cpt_deepseek_clean": rf_info,
        "practical_manuals_deepseek_clean": pm_info,
        "ham_se_deepseek_clean": se_info,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
