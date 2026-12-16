#!/usr/bin/env python3
"""Clean Grok-distilled RF CPT bilingual SFT JSONL for HamLLM v4.

Removes repetitive canned closing sentences (occurring >=3 times across records),
normalizes whitespace, checks schema completeness and minimum lengths, and runs
the strict holdout leak check.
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

IN_PATH = ROOT / "data" / "verified" / "rf_cpt_grok" / "rf_cpt_bilingual_sft_keep_only.jsonl"
OUT_PATH = ROOT / "data" / "verified" / "rf_cpt_grok" / "rf_cpt_bilingual_clean.jsonl"
MANIFEST_PATH = ROOT / "data" / "verified" / "rf_cpt_grok" / "manifest.json"

MIN_REPEAT_TO_STRIP = 3


def split_zh_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？])", text.strip()) if s.strip()]


def split_en_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def strip_repeated_tails(
    records: list[dict], field: str, splitter, joiner: str
) -> tuple[int, int]:
    """Iteratively strip repeated trailing sentences (occurring >= MIN_REPEAT_TO_STRIP)
    while keeping at most 1 global occurrence of each unique sentence."""
    total_stripped = 0
    for _pass in range(5):
        counts = Counter()
        for r in records:
            sents = splitter(r[field])
            if sents:
                counts[sents[-1]] += 1
        repeated = {s for s, c in counts.items() if c >= MIN_REPEAT_TO_STRIP}
        if not repeated:
            break
        seen_once: set[str] = set()
        pass_stripped = 0
        for r in records:
            sents = splitter(r[field])
            if len(sents) >= 2 and sents[-1] in repeated:
                if sents[-1] in seen_once:
                    r[field] = joiner.join(sents[:-1]).strip()
                    pass_stripped += 1
                else:
                    seen_once.add(sents[-1])
        total_stripped += pass_stripped
        if pass_stripped == 0:
            break
    final_counts = Counter(splitter(r[field])[-1] for r in records if splitter(r[field]))
    max_res = final_counts.most_common(1)[0][1] if final_counts else 0
    return total_stripped, max_res


def main() -> int:
    rows = [json.loads(l) for l in IN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    hidx = holdout.build_content_index()
    seen_eu: set[str] = set()
    seen_zu: set[str] = set()

    cleaned: list[dict] = []
    stats = Counter()
    domains = Counter()
    categories = Counter()

    for r in rows:
        if not r.get("keep", True):
            stats["skipped_keep_false"] += 1
            continue

        eu = str(r.get("en_user") or "").strip()
        ea = str(r.get("en_assistant") or "").strip()
        zu = str(r.get("zh_user") or "").strip()
        za = str(r.get("zh_assistant") or "").strip()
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

        cleaned.append(
            {
                "id": str(r.get("id") or f"rf-cpt-{len(cleaned)+1:04d}"),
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

    zh_stripped, max_res_zh = strip_repeated_tails(cleaned, "zh_assistant", split_zh_sentences, "")
    en_stripped, max_res_en = strip_repeated_tails(cleaned, "en_assistant", split_en_sentences, " ")
    stats["stripped_zh_tail_sentences"] = zh_stripped
    stats["stripped_en_tail_sentences"] = en_stripped

    final_records: list[dict] = []
    for rec in cleaned:
        if len(rec["en_assistant"].split()) < 40 or len(rec["zh_assistant"]) < 70:
            stats["dropped_too_short"] += 1
            continue
        final_records.append(rec)
        domains[rec["domain"]] += 1
        categories[rec["category"]] += 1

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for rec in final_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    en_words = sorted(len(r["en_assistant"].split()) for r in final_records)
    zh_chars = sorted(len(r["zh_assistant"]) for r in final_records)
    manifest = {
        "in_path": str(IN_PATH),
        "out_path": str(OUT_PATH),
        "input_rows": len(rows),
        "kept_pairs": len(final_records),
        "total_bilingual_examples": len(final_records) * 2,
        "stats": dict(stats),
        "en_words_min_med_max": [en_words[0], en_words[len(en_words) // 2], en_words[-1]],
        "zh_chars_min_med_max": [zh_chars[0], zh_chars[len(zh_chars) // 2], zh_chars[-1]],
        "max_residual_zh_tail_repeat": max_res_zh,
        "max_residual_en_tail_repeat": max_res_en,
        "domains": dict(domains),
        "categories": dict(categories),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
