#!/usr/bin/env python3
"""Slice high-value RF/Antenna/Field CPT JSONL files into balanced Grok Dot batches."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "ready_for_train"
OUT_DIR = ROOT / "data" / "raw" / "rf_cpt_for_grok"

# Priority order: field HF/NVIS + antennas/propagation/transmission lines first,
# then filters/oscillators, then microwave & modulation engineering.
SOURCE_ORDER = [
    ("ARMY_ATP_6-02.53_cpt.jsonl", "field_hf_nvis"),
    ("NEETS_M10_cpt.jsonl", "wave_prop_antenna"),
    ("WIKI_EN_ANTENNA_cpt.jsonl", "antenna_theory"),
    ("WIKI_ZH_ANTENNA_cpt.jsonl", "antenna_theory_zh"),
    ("WIKI_ZH_TLINE_MATCHING_cpt.jsonl", "tline_matching_zh"),
    ("WIKI_ZH_FILTER_cpt.jsonl", "rf_filter_zh"),
    ("WIKI_ZH_OSCILLATOR_cpt.jsonl", "rf_oscillator_zh"),
    ("NEETS_M11_cpt.jsonl", "microwave_rf"),
    ("NEETS_M12_cpt.jsonl", "modulation_rf"),
]

TARGET_CHARS = 3800
MAX_CHARS = 4800
MIN_CHARS = 450
NUM_BATCHES = 10

# Simple heuristic to drop pure bibliography / index / review-question-only tails.
NOISE_RE = re.compile(
    r"^(references|bibliography|external links|see also|further reading|index)\b",
    re.IGNORECASE,
)


def split_into_passages(text: str, target: int = TARGET_CHARS, hard_max: int = MAX_CHARS) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if len(text) <= hard_max:
        return [text] if len(text) >= MIN_CHARS else []

    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    passages: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for p in paras:
        if NOISE_RE.match(p) and len(p) < 200:
            continue
        # If a single paragraph is huge, split by single newline or sentence boundary.
        sub_parts = [p]
        if len(p) > hard_max:
            sub_parts = []
            lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
            cur = ""
            for ln in lines:
                if cur and len(cur) + len(ln) + 1 > target:
                    sub_parts.append(cur)
                    cur = ln
                else:
                    cur = f"{cur}\n{ln}" if cur else ln
            if cur:
                sub_parts.append(cur)

        for sp in sub_parts:
            if buf and buf_len + len(sp) + 2 > target:
                passages.append("\n\n".join(buf))
                buf = [sp]
                buf_len = len(sp)
            else:
                buf.append(sp)
                buf_len += len(sp) + (2 if buf else 0)

    if buf:
        joined = "\n\n".join(buf)
        if len(joined) < MIN_CHARS and passages:
            passages[-1] = passages[-1] + "\n\n" + joined
        elif len(joined) >= MIN_CHARS:
            passages.append(joined)

    return passages


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any old batch files
    for old in OUT_DIR.glob("rf_cpt_batch_*.jsonl"):
        old.unlink()

    all_chunks: list[dict] = []
    by_source: dict[str, int] = {}

    for fname, domain_tag in SOURCE_ORDER:
        path = RAW_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing expected CPT file: {path}")
        src_count = 0
        with path.open("r", encoding="utf-8") as f:
            for doc_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_id = rec.get("id") or f"{fname}_{doc_idx}"
                passages = split_into_passages(rec.get("text", ""))
                for p_idx, p_text in enumerate(passages, start=1):
                    src_count += 1
                    all_chunks.append(
                        {
                            "chunk_id": f"{doc_id}__p{p_idx:03d}",
                            "doc_id": doc_id,
                            "source_file": fname,
                            "domain": domain_tag,
                            "source": rec.get("source", fname),
                            "license": rec.get("license", ""),
                            "lang": rec.get("lang", "en"),
                            "char_len": len(p_text),
                            "text": p_text,
                        }
                    )
        by_source[fname] = src_count

    # Pack into NUM_BATCHES contiguous batches balanced by character count
    total_chars = sum(c["char_len"] for c in all_chunks)
    target_batch_chars = math.ceil(total_chars / NUM_BATCHES)

    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_chars = 0

    for idx, ch in enumerate(all_chunks):
        remaining_batches = NUM_BATCHES - len(batches)
        if (
            cur_batch
            and remaining_batches > 1
            and cur_chars + ch["char_len"] > target_batch_chars * 1.05
        ):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(ch)
        cur_chars += ch["char_len"]

    if cur_batch:
        batches.append(cur_batch)

    batch_stats = []
    for b_idx, items in enumerate(batches, start=1):
        out_path = OUT_DIR / f"rf_cpt_batch_{b_idx:02d}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        b_chars = sum(x["char_len"] for x in items)
        domains = sorted({x["domain"] for x in items})
        batch_stats.append(
            {
                "file": out_path.name,
                "chunks": len(items),
                "chars": b_chars,
                "size_kb": round(out_path.stat().st_size / 1024, 1),
                "domains": domains,
            }
        )

    manifest = {
        "out_dir": str(OUT_DIR),
        "total_chunks": len(all_chunks),
        "total_chars": total_chars,
        "avg_chunk_chars": round(total_chars / len(all_chunks), 1) if all_chunks else 0,
        "by_source": by_source,
        "batches": batch_stats,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
