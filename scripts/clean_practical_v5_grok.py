#!/usr/bin/env python3
"""Clean Grok-distilled v5 practical packs (Pack A: practical manuals + PySDR + WSJT-X + NOAA + CN reg;
Pack B: Ham.SE Tier-2 / v2 with 2-turn troubleshooting dialogues) and merge cleanly with Ham.SE v1.

Removes:
1. Consecutive duplicate sentences inside any assistant reply.
2. Any sentence leaking internal chunk/dataset IDs (__p001, ham-se-123, 数据块, 蒸馏记录, chunk_id).
3. Iteratively strips number-normalized synthetic template tail sentences occurring >= 2 times.
4. Enforces strict holdout leak check and zero ID overlap when merging Ham.SE v2 + v1 unique records.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

IN_DIR = ROOT / "data" / "verified" / "practical_v5_grok"
PACK_A_IN = IN_DIR / "practical_ham_bilingual_sft_keep_only.jsonl"
PACK_B_IN = IN_DIR / "ham_se_v2_bilingual_sft_keep_only.jsonl"
OLD_SE_IN = ROOT / "data" / "verified" / "ham_se_grok" / "ham_se_bilingual_clean.jsonl"

PACK_A_OUT = IN_DIR / "practical_manuals_clean.jsonl"
PACK_B_MERGED_OUT = IN_DIR / "ham_se_merged_v2_clean.jsonl"
MANIFEST_OUT = IN_DIR / "manifest.json"

ID_LEAK_ZH_RE = re.compile(r"__p\d+|ham-se-\d+|prac-[A-Za-z]|数据块|蒸馏记录|变体\s*\d+")
ID_LEAK_EN_RE = re.compile(r"__p\d+|ham-se-\d+|prac-[A-Za-z]|chunk_id|distill(?:ed|ation)\s+record|variant\s+\d+", re.I)


def split_zh(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？])", text.strip()) if s.strip()]


def split_en(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def norm_skel(s: str) -> str:
    s = re.sub(r"[A-Za-z0-9_\-]+__p\d+", "<CHUNK>", s)
    s = re.sub(r"ham-se-\d+", "<SE_ID>", s)
    s = re.sub(r"\d+(?:\.\d+)?", "<N>", s)
    return s.strip()


def clean_internal_sentences(text: str, is_zh: bool, stats: Counter) -> str:
    if not text.strip():
        return ""
    splitter = split_zh if is_zh else split_en
    joiner = "" if is_zh else " "
    leak_re = ID_LEAK_ZH_RE if is_zh else ID_LEAK_EN_RE

    sents = splitter(text)
    cleaned: list[str] = []
    for s in sents:
        if leak_re.search(s):
            stats["stripped_id_leak_sent"] += 1
            continue
        if cleaned and cleaned[-1] == s:
            stats["stripped_consecutive_dup"] += 1
            continue
        cleaned.append(s)
    return joiner.join(cleaned).strip()


def strip_skeleton_tails(records: list[dict], fields: tuple[str, ...], is_zh: bool, min_repeat: int = 2) -> tuple[int, int]:
    """Iteratively strip trailing sentences whose number-normalized skeleton repeats >= min_repeat times."""
    splitter = split_zh if is_zh else split_en
    joiner = "" if is_zh else " "
    total_stripped = 0

    for _pass in range(5):
        skel_counts = Counter()
        for r in records:
            # Target the final non-empty assistant turn
            target_f = next((f for f in reversed(fields) if str(r.get(f) or "").strip()), None)
            if not target_f:
                continue
            sents = splitter(r[target_f])
            if sents:
                skel_counts[norm_skel(sents[-1])] += 1

        repeated = {sk for sk, c in skel_counts.items() if c >= min_repeat}
        if not repeated:
            break

        pass_stripped = 0
        for r in records:
            target_f = next((f for f in reversed(fields) if str(r.get(f) or "").strip()), None)
            if not target_f:
                continue
            sents = splitter(r[target_f])
            if len(sents) >= 2 and norm_skel(sents[-1]) in repeated:
                r[target_f] = joiner.join(sents[:-1]).strip()
                pass_stripped += 1
        total_stripped += pass_stripped
        if pass_stripped == 0:
            break

    final_counts = Counter()
    for r in records:
        target_f = next((f for f in reversed(fields) if str(r.get(f) or "").strip()), None)
        if not target_f:
            continue
        sents = splitter(r[target_f])
        if sents:
            final_counts[norm_skel(sents[-1])] += 1
    max_res = final_counts.most_common(1)[0][1] if final_counts else 0
    return total_stripped, max_res


def clean_pack_a(hidx) -> dict:
    raw = [json.loads(l) for l in PACK_A_IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = Counter()
    seen_eu, seen_zu = set(), set()
    recs: list[dict] = []

    for r in raw:
        if not r.get("keep", True):
            stats["skipped_keep_false"] += 1
            continue
        eu = str(r.get("en_user") or "").strip()
        ea = clean_internal_sentences(str(r.get("en_assistant") or ""), is_zh=False, stats=stats)
        zu = str(r.get("zh_user") or "").strip()
        za = clean_internal_sentences(str(r.get("zh_assistant") or ""), is_zh=True, stats=stats)
        if not (eu and ea and zu and za):
            stats["dropped_missing"] += 1
            continue
        if holdout.content_leaks({"question": eu, "prompt": eu}, hidx) or holdout.content_leaks(
            {"question": zu, "prompt": zu}, hidx
        ):
            stats["dropped_leak"] += 1
            continue
        if eu.casefold() in seen_eu or zu in seen_zu:
            stats["dropped_dup"] += 1
            continue
        seen_eu.add(eu.casefold())
        seen_zu.add(zu)

        recs.append(
            {
                "id": str(r.get("id") or f"prac-{len(recs)+1:04d}"),
                "chunk_id": str(r.get("chunk_id") or ""),
                "source_file": str(r.get("source_file") or ""),
                "domain": str(r.get("domain") or ""),
                "category": str(r.get("category") or ""),
                "keep": True,
                "en_user": eu,
                "en_assistant": ea,
                "zh_user": zu,
                "zh_assistant": za,
            }
        )

    zh_s, zh_max = strip_skeleton_tails(recs, ("zh_assistant",), is_zh=True, min_repeat=2)
    en_s, en_max = strip_skeleton_tails(recs, ("en_assistant",), is_zh=False, min_repeat=2)
    stats["stripped_zh_skel_tails"] = zh_s
    stats["stripped_en_skel_tails"] = en_s

    final = [r for r in recs if len(r["en_assistant"].split()) >= 40 and len(r["zh_assistant"]) >= 70]
    stats["dropped_too_short"] = len(recs) - len(final)

    with PACK_A_OUT.open("w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "in_rows": len(raw),
        "kept_pairs": len(final),
        "bilingual_examples": len(final) * 2,
        "max_res_zh_tail_skel": zh_max,
        "max_res_en_tail_skel": en_max,
        "stats": dict(stats),
        "categories": dict(Counter(r["category"] for r in final)),
    }


def clean_and_merge_pack_b(hidx) -> dict:
    raw_v2 = [json.loads(l) for l in PACK_B_IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_v1 = [json.loads(l) for l in OLD_SE_IN.read_text(encoding="utf-8").splitlines() if l.strip()]

    stats = Counter()
    seen_ids: set[str] = set()
    recs: list[dict] = []

    def _add_record(r: dict, origin: str) -> None:
        rid = str(r.get("id") or "")
        if not rid or rid in seen_ids:
            stats[f"skipped_dup_{origin}"] += 1
            return
        if not r.get("keep", True):
            stats[f"skipped_keep_false_{origin}"] += 1
            return
        eu = str(r.get("en_user") or "").strip()
        ea = clean_internal_sentences(str(r.get("en_assistant") or ""), is_zh=False, stats=stats)
        zu = str(r.get("zh_user") or "").strip()
        za = clean_internal_sentences(str(r.get("zh_assistant") or ""), is_zh=True, stats=stats)
        if not (eu and ea and zu and za):
            stats[f"dropped_missing_{origin}"] += 1
            return

        eu2 = str(r.get("en_user_2") or "").strip()
        ea2 = clean_internal_sentences(str(r.get("en_assistant_2") or ""), is_zh=False, stats=stats)
        zu2 = str(r.get("zh_user_2") or "").strip()
        za2 = clean_internal_sentences(str(r.get("zh_assistant_2") or ""), is_zh=True, stats=stats)
        is_mt = bool(r.get("is_multiturn")) and bool(eu2 and ea2 and zu2 and za2)
        if not is_mt:
            eu2 = ea2 = zu2 = za2 = ""

        if (
            holdout.content_leaks({"question": eu, "prompt": eu}, hidx)
            or holdout.content_leaks({"question": zu, "prompt": zu}, hidx)
            or (eu2 and holdout.content_leaks({"question": eu2, "prompt": eu2}, hidx))
            or (zu2 and holdout.content_leaks({"question": zu2, "prompt": zu2}, hidx))
        ):
            stats[f"dropped_leak_{origin}"] += 1
            return

        seen_ids.add(rid)
        recs.append(
            {
                "id": rid,
                "origin": origin,
                "category": str(r.get("category") or "other"),
                "keep": True,
                "is_multiturn": is_mt,
                "en_user": eu,
                "en_assistant": ea,
                "en_user_2": eu2,
                "en_assistant_2": ea2,
                "zh_user": zu,
                "zh_assistant": za,
                "zh_user_2": zu2,
                "zh_assistant_2": za2,
            }
        )

    # Prefer v2 (clean + 2-turn troubleshooting) over v1 on overlapping IDs
    for r in raw_v2:
        _add_record(r, "v2")
    for r in raw_v1:
        _add_record(r, "v1_unique")

    zh_s, zh_max = strip_skeleton_tails(recs, ("zh_assistant", "zh_assistant_2"), is_zh=True, min_repeat=2)
    en_s, en_max = strip_skeleton_tails(recs, ("en_assistant", "en_assistant_2"), is_zh=False, min_repeat=2)
    stats["stripped_zh_skel_tails"] = zh_s
    stats["stripped_en_skel_tails"] = en_s

    with PACK_B_MERGED_OUT.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mt_n = sum(1 for r in recs if r["is_multiturn"])
    return {
        "in_v2": len(raw_v2),
        "in_v1": len(raw_v1),
        "merged_pairs": len(recs),
        "from_v2": sum(1 for r in recs if r["origin"] == "v2"),
        "from_v1_unique": sum(1 for r in recs if r["origin"] == "v1_unique"),
        "multiturn_pairs": mt_n,
        "multiturn_bilingual_examples": mt_n * 2,
        "bilingual_examples": len(recs) * 2,
        "max_res_zh_tail_skel": zh_max,
        "max_res_en_tail_skel": en_max,
        "stats": dict(stats),
        "categories": dict(Counter(r["category"] for r in recs)),
    }


def main() -> int:
    hidx = holdout.build_content_index()
    res = {
        "pack_a_practical_manuals": clean_pack_a(hidx),
        "pack_b_ham_se_merged": clean_and_merge_pack_b(hidx),
    }
    MANIFEST_OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
