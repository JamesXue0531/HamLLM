#!/usr/bin/env python3
"""Build FCC pool + Part 97 teaching seeds for the §13 corpus. No API calls."""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_seeds import RAW_DIR, _exam_seed, parse_ncvec  # noqa: E402
from common import DATA, write_jsonl  # noqa: E402

SEEDS_OUT = DATA / "seeds" / "fcc_part97.jsonl"
MANIFEST_OUT = DATA / "seeds" / "fcc_part97_manifest.json"
PART97_XML = RAW_DIR / "part97-ecfr-2026-11-18.xml"

NY = ZoneInfo("America/New_York")

POOLS = {
    "technician": {
        "file": "technician-official.txt",
        "pdf": "technician-official.pdf",
        "prefix": "fcc-tech",
        "source": (
            "NCVEC Technician Class FCC Element 2 Question Pool, 2026–2030, "
            "effective 7/01/2026–6/30/2030; errata issued February 19, 2026 "
            "(pool originally released December 18, 2025). Public domain."
        ),
        "license": "public domain (NCVEC)",
        "url": "https://ncvec.org/index.php/2026-2030-technician-question-pool",
        "effective": "2026-07-01 to 2030-06-30",
        "errata": "Issued February 19, 2026",
        "released": "December 18, 2025",
        "unique_ids_in_file": 409,
        "deleted_ids": [],
    },
    "general": {
        "file": "general-official.txt",
        "pdf": "general-official.pdf",
        "prefix": "fcc-general",
        "source": (
            "NCVEC General Class FCC Element 3 Question Pool, 2023–2027; "
            "6th errata issued February 4, 2026 (pool originally released "
            "December 1, 2022). Public domain."
        ),
        "license": "public domain (NCVEC)",
        "url": "https://www.ncvec.org/index.php/2023-2027-general-question-pool-release",
        "effective": "2023-2027",
        "errata": "6th errata issued February 4, 2026",
        "released": "December 1, 2022",
        "unique_ids_in_file": 432,
        "deleted_ids": [
            "G1A04", "G1C08", "G1C09", "G1C10", "G1E09",
            "G6B09", "G8C01", "G9C06", "G9D13",
        ],
    },
    "extra": {
        "file": "extra-official.txt",
        "pdf": "extra-official.pdf",
        "prefix": "fcc-extra",
        "source": (
            "NCVEC Extra Class FCC Element 4 Question Pool, 2024–2028; "
            "4th errata issued February 4, 2026 (pool originally released "
            "December 7, 2023). Public domain."
        ),
        "license": "public domain (NCVEC)",
        "url": "https://ncvec.org/index.php/2024-2028-extra-class-question-pool-release",
        "effective": "2024-2028",
        "errata": "4th errata issued February 4, 2026",
        "released": "December 7, 2023",
        "unique_ids_in_file": 603,
        "deleted_ids": ["E2A13", "E4D05", "E6D07", "E9E10"],
    },
}

ECFR_ISSUE = "2026-11-18"
ECFR_API = f"https://www.ecfr.gov/api/versioner/v1/full/{ECFR_ISSUE}/title-47.xml"
ECFR_PAGE = "https://www.ecfr.gov/current/title-47/chapter-I/subchapter-D/part-97"
ECFR_SOURCE = (
    f"47 CFR Part 97, eCFR Title 47 current as of {ECFR_ISSUE} "
    f"(latest issue date {ECFR_ISSUE}; retrieved 2026-11-20). "
    "U.S. government work (17 U.S.C. § 105)."
)
MAX_CHUNK = 2800


def _inline(s: str) -> str:
    s = re.sub(r"<PRTPAGE[^>]*/?>", "", s)
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"</?[^>]+>", "", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _table_to_text(table_xml: str) -> str:
    """Render a table, preserving empty cells (e.g. no Region 1 allocation) as '—'."""
    rows = []
    # Do not let [^>]* swallow the '/' in a self-closing <TD .../>.
    cell_re = re.compile(
        r"<T[HD]\b(?:[^>/]|/(?!>))*/>|<T[HD]\b[^>]*>(.*?)</T[HD]>",
        flags=re.S | re.I,
    )
    for tr in re.findall(r"<TR[^>]*>(.*?)</TR>", table_xml, flags=re.S | re.I):
        cells = []
        for m in cell_re.finditer(tr):
            raw = m.group(1)
            if raw is None:
                cells.append("—")
            else:
                cells.append(_inline(raw) or "—")
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def xml_to_text(body: str) -> str:
    body = re.sub(r"<HEAD>.*?</HEAD>", "", body, flags=re.S)
    body = re.sub(r"<AUTH>.*?</AUTH>", "", body, flags=re.S)
    body = re.sub(r"<SOURCE>.*?</SOURCE>", "", body, flags=re.S)

    def repl_table(m: re.Match) -> str:
        return "\n" + _table_to_text(m.group(0)) + "\n"

    body = re.sub(r"<TABLE\b.*?</TABLE>", repl_table, body, flags=re.S | re.I)
    body = re.sub(r"<PRTPAGE[^>]*/?>", "", body)
    body = re.sub(r"</?I>", "", body)
    body = re.sub(r"</?E[^>]*>", "", body)
    body = re.sub(r"</?SU[^>]*>", "", body)
    body = re.sub(r"</?CITE[^>]*>", "", body)
    body = re.sub(r"<CITA[^>]*>", " [", body)
    body = re.sub(r"</CITA>", "]", body)
    body = re.sub(r"<P(?:\s[^>]*)?>", "\n", body)
    body = re.sub(r"</P>", "\n", body)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n[ \t]+", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def _split_top_level(text: str, pattern: str) -> list[tuple[str, str]]:
    matches = list(re.finditer(pattern, text))
    if not matches:
        return [("", text.strip())] if text.strip() else []
    chunks: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        intro = text[: matches[0].start()].strip()
        if intro:
            chunks.append(("", intro))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append((m.group(1), text[m.start() : end].strip()))
    return chunks


def chunk_official(text: str, max_len: int = MAX_CHUNK) -> list[tuple[str, str]]:
    """Split official text into <=max_len chunks; labels are official markers only."""
    if len(text) <= max_len:
        return [("", text)]
    parts = _split_top_level(text, r"(?m)(?=^\(([a-z])\))")
    if len(parts) <= 1:
        parts = _split_top_level(text, r"(?m)(?=^\((\d+)\))")
    if len(parts) <= 1:
        # hard wrap on paragraph boundaries only (still official wording)
        paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        parts = [("", p) for p in paras] or [("", text)]

    # If a single labeled part is still huge, split its numbered subparagraphs.
    refined: list[tuple[str, str]] = []
    for lab, body in parts:
        if len(body) <= max_len:
            refined.append((lab, body))
            continue
        sub = _split_top_level(body, r"(?m)(?=^\((\d+)\))")
        if len(sub) <= 1:
            sub = _split_top_level(body, r"(?m)(?=^\(([ivx]+)\))")
        if len(sub) <= 1:
            refined.append((lab, body))
        else:
            for slab, sbody in sub:
                label = f"{lab}-{slab}" if lab and slab else (lab or slab)
                refined.append((label, sbody))

    # Pack adjacent small pieces.
    packed: list[tuple[str, str]] = []
    acc_lab: list[str] = []
    acc: list[str] = []
    acc_len = 0

    def flush():
        nonlocal acc_lab, acc, acc_len
        if not acc:
            return
        labs = [x for x in acc_lab if x]
        if not labs:
            label = ""
        elif labs[0] == labs[-1]:
            label = labs[0]
        else:
            label = f"{labs[0]}-{labs[-1]}"
        packed.append((label, "\n\n".join(acc)))
        acc_lab, acc, acc_len = [], [], 0

    for lab, body in refined:
        extra = len(body) + (2 if acc else 0)
        if acc and acc_len + extra > max_len:
            flush()
        if not acc and len(body) > max_len:
            packed.append((lab, body))
            continue
        acc.append(body)
        acc_lab.append(lab)
        acc_len += extra
    flush()
    return packed or [("", text)]


def parse_part97(xml_path: Path) -> list[dict]:
    xml = xml_path.read_text(encoding="utf-8")
    sections = re.findall(
        r'<DIV8 N="([^"]+)" TYPE="SECTION"[^>]*>(.*?)</DIV8>', xml, flags=re.S
    )
    items = []
    for num, body in sections:
        hm = re.search(r"<HEAD>(.*?)</HEAD>", body, flags=re.S)
        heading = _inline(hm.group(1) if hm else f"§ {num}")
        if "[Reserved]" in heading:
            continue
        text = xml_to_text(body)
        if not text.strip():
            continue
        items.append({"number": num, "heading": heading, "text": text})
    return items


def part97_seeds(sections: list[dict]) -> list[dict]:
    seeds = []
    for sec in sections:
        chunks = chunk_official(sec["text"])
        n_chunks = len(chunks)
        for i, (lab, chunk) in enumerate(chunks, start=1):
            suffix = ""
            source_id = sec["number"]
            if n_chunks > 1:
                tag = lab or f"p{i}"
                suffix = "-" + tag.replace(")", "").replace("(", "")
                source_id = f"{sec['number']}({tag})" if lab else f"{sec['number']}#{i}"
            sid = f"fcc-part97-{sec['number']}{suffix}"
            head = sec["heading"]
            src = (
                f"{head}\n"
                f"Official text from 47 CFR (eCFR {ECFR_ISSUE}):\n"
                f"{chunk}"
            )
            gold = chunk.strip()
            notes = (
                f"pool=part97; ecfr_issue={ECFR_ISSUE}; section={sec['number']}"
                + (f"; part={lab}" if lab else "")
            )
            seeds.append({
                "id": sid,
                "source": ECFR_SOURCE,
                "license": "U.S. government work (17 U.S.C. § 105)",
                "lang": "en",
                "type": "regulation",
                "category": "fcc",
                "pool": "part97",
                "source_id": source_id,
                "source_text": src,
                "gold_answer": gold,
                "gold_values": {},
                "netlist": None,
                "circuit_kind": None,
                "notes": notes,
                "heading": head,
                "source_url": f"{ECFR_PAGE}/section-{sec['number'].split('-')[0]}",
            })
    # unique ids
    seen = {}
    for s in seeds:
        if s["id"] in seen:
            raise SystemExit(f"duplicate part97 id {s['id']}")
        seen[s["id"]] = s
    return seeds


def exam_seeds() -> tuple[list[dict], dict]:
    out = []
    stats = {}
    for pool, meta in POOLS.items():
        items = parse_ncvec(RAW_DIR / meta["file"])
        stats[pool] = {
            "parsed_active": len(items),
            "expected_active": meta["unique_ids_in_file"] - len(meta["deleted_ids"]),
            "deleted_ids": meta["deleted_ids"],
            "unique_ids_in_file": meta["unique_ids_in_file"],
        }
        if len(items) != stats[pool]["expected_active"]:
            raise SystemExit(
                f"{pool}: parsed {len(items)} != expected {stats[pool]['expected_active']}"
            )
        for it in items:
            seed = _exam_seed(
                meta["prefix"], meta["source"], meta["license"], "en", "exam", "fcc", it
            )
            seed["pool"] = pool
            seed["source_url"] = meta["url"]
            seed["notes"] = (
                f"pool={pool}; errata={meta['errata']}; official_id={it['source_id']}"
            )
            out.append(seed)
    return out, stats


def main() -> None:
    if not PART97_XML.exists():
        raise SystemExit(f"missing {PART97_XML}")
    exam, exam_stats = exam_seeds()
    p97_sections = parse_part97(PART97_XML)
    p97 = part97_seeds(p97_sections)
    seeds = exam + p97
    ids = [s["id"] for s in seeds]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate seed ids")
    SEEDS_OUT.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(SEEDS_OUT, seeds)
    now = datetime.now(NY)
    manifest = {
        "built_at_america_new_york": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed_path": str(SEEDS_OUT),
        "counts": {
            "technician": exam_stats["technician"]["parsed_active"],
            "general": exam_stats["general"]["parsed_active"],
            "extra": exam_stats["extra"]["parsed_active"],
            "fcc_exam_total": len(exam),
            "part97_sections_active": len(p97_sections),
            "part97_seeds": len(p97),
            "total": len(seeds),
        },
        "pools": {},
        "part97": {
            "title": "47 CFR Part 97 — Amateur Radio Service",
            "source_page": ECFR_PAGE,
            "source_api": ECFR_API,
            "ecfr_issue_date": ECFR_ISSUE,
            "ecfr_title_47_latest_amended_on": ECFR_ISSUE,
            "retrieved": "2026-11-20",
            "local_xml": str(PART97_XML),
            "license": "U.S. government work (17 U.S.C. § 105)",
            "annual_cfr_also_available": (
                "https://www.govinfo.gov/content/pkg/CFR-2025-title47-vol5/xml/"
                "CFR-2025-title47-vol5-part97.xml (annual edition DATE 2025-10-01)"
            ),
            "n_active_sections": len(p97_sections),
            "n_seeds": len(p97),
            "section_numbers": [s["number"] for s in p97_sections],
        },
    }
    for pool, meta in POOLS.items():
        manifest["pools"][pool] = {
            **{k: meta[k] for k in (
                "source", "license", "url", "effective", "errata", "released",
                "unique_ids_in_file", "deleted_ids",
            )},
            "local_txt": f"data/raw/{meta['file']}",
            "local_pdf": f"data/raw/{meta['pdf']}",
            **exam_stats[pool],
        }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {len(seeds)} seeds -> {SEEDS_OUT} "
        f"(exam={len(exam)} part97={len(p97)}) manifest={MANIFEST_OUT}"
    )


if __name__ == "__main__":
    main()
