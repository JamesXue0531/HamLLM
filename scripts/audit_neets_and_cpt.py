#!/usr/bin/env python3
"""Audit and clean downloaded Google Drive ready_for_train NEETS SFT + key RF/Antenna CPT files."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "ready_for_train"
OUT_DIR = ROOT / "data" / "verified" / "neets_sft"

SYSTEM_EN = (
    "You are HamLLM, a knowledgeable amateur radio and RF electronics Elmer. "
    "Answer technical questions clearly, accurately, and concisely using sound engineering principles."
)

# Filter questions that require an unseen textbook figure, diagram, table, or view.
FIGURE_REF_RE = re.compile(
    r"\b("
    r"fig(?:ure)?\.?\s*\d[\w\-\.]*|"
    r"table\s*\d[\w\-\.]*|"
    r"view\s+[a-z]\b|"
    r"illustration\s+(?:above|below|\d)|"
    r"(?:diagram|schematic|circuit|graph|chart|waveform|drawing)\s+(?:above|below|shown)|"
    r"shown\s+in\s+(?:the\s+)?(?:figure|fig|diagram|illustration|view|schematic|circuit|table)|"
    r"in\s+the\s+above\s+(?:figure|diagram|circuit|schematic|table)|"
    r"refer(?:ring)?\s+to\s+(?:figure|fig|table|diagram)"
    r")",
    re.IGNORECASE,
)

# Modules directly relevant to RF, antennas, propagation, transmission lines, modulation, comms.
RF_CORE_MODULES = {"M07", "M08", "M09", "M10", "M11", "M12", "M17", "M18"}


def norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def module_code(filename: str) -> str:
    m = re.search(r"NEETS_(M\d+)", filename)
    return m.group(1) if m else "UNKNOWN"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ho = holdout.load_holdout()
    content_idx = holdout.build_content_index(ho)

    sft_files = sorted(RAW_DIR.glob("*_sft_qa.jsonl"))
    cpt_files = sorted(RAW_DIR.glob("*_cpt.jsonl"))

    seen_q: set[str] = set()
    clean_all: list[dict] = []
    clean_rf_core: list[dict] = []

    stats_by_mod: dict[str, dict] = {}
    totals = Counter()

    for path in sft_files:
        mod = module_code(path.name)
        mod_stat = {
            "file": path.name,
            "rf_core": mod in RF_CORE_MODULES,
            "raw": 0,
            "kept": 0,
            "dropped_short": 0,
            "dropped_fig_ref": 0,
            "dropped_dup": 0,
            "dropped_leak": 0,
            "avg_ans_chars": 0,
        }
        ans_lens: list[int] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                mod_stat["raw"] += 1
                totals["raw"] += 1

                q = (rec.get("question") or "").strip()
                a = (rec.get("gold_answer") or rec.get("answer") or "").strip()
                if len(q) < 10 or len(a) < 8:
                    mod_stat["dropped_short"] += 1
                    totals["dropped_short"] += 1
                    continue

                if FIGURE_REF_RE.search(q) or FIGURE_REF_RE.search(a):
                    mod_stat["dropped_fig_ref"] += 1
                    totals["dropped_fig_ref"] += 1
                    continue

                nq = norm_q(q)
                if nq in seen_q:
                    mod_stat["dropped_dup"] += 1
                    totals["dropped_dup"] += 1
                    continue

                if holdout.content_leaks({"question": q, "answer": a}, content_idx):
                    mod_stat["dropped_leak"] += 1
                    totals["dropped_leak"] += 1
                    continue

                seen_q.add(nq)
                ans_lens.append(len(a))
                mod_stat["kept"] += 1
                totals["kept"] += 1

                out_rec = {
                    "id": rec.get("id") or f"NEETS_{mod}_{mod_stat['kept']}",
                    "source": rec.get("source", f"NEETS {mod}"),
                    "module": mod,
                    "rf_core": mod in RF_CORE_MODULES,
                    "lang": rec.get("lang", "en"),
                    "messages": [
                        {"role": "system", "content": SYSTEM_EN},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ],
                }
                clean_all.append(out_rec)
                if mod in RF_CORE_MODULES:
                    clean_rf_core.append(out_rec)

        mod_stat["avg_ans_chars"] = round(sum(ans_lens) / len(ans_lens), 1) if ans_lens else 0
        stats_by_mod[mod] = mod_stat

    all_path = OUT_DIR / "neets_sft_clean.jsonl"
    rf_path = OUT_DIR / "neets_rf_core_clean.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for r in clean_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with rf_path.open("w", encoding="utf-8") as f:
        for r in clean_rf_core:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cpt_summary: list[dict] = []
    cpt_total_chunks = 0
    cpt_total_chars = 0
    for path in cpt_files:
        chunks = 0
        chars = 0
        langs = Counter()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = rec.get("text") or ""
                chunks += 1
                chars += len(txt)
                langs[rec.get("lang", "unknown")] += 1
        cpt_total_chunks += chunks
        cpt_total_chars += chars
        cpt_summary.append(
            {
                "file": path.name,
                "chunks": chunks,
                "chars": chars,
                "langs": dict(langs),
            }
        )

    manifest = {
        "neets_sft": {
            "files": len(sft_files),
            "totals": dict(totals),
            "clean_all_count": len(clean_all),
            "clean_rf_core_count": len(clean_rf_core),
            "clean_all_path": str(all_path),
            "clean_rf_core_path": str(rf_path),
            "by_module": stats_by_mod,
        },
        "cpt_antenna_rf": {
            "files": len(cpt_files),
            "total_chunks": cpt_total_chunks,
            "total_chars": cpt_total_chars,
            "by_file": cpt_summary,
        },
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
