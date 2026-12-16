#!/usr/bin/env python3
"""Build two zero-overlap, leak-checked practical SFT distillation packs for Grok Dot:

Pack A (`data/raw/practical_manuals_for_grok/`):
  High-value practical ham-radio manuals & references NOT covered in rf_cpt_for_grok:
  - Full WSJT-X official operating guides (FT8/FT4/WSPR/VHF/QSO/FAQ)
  - Practical antenna tuner, balun, coax, Smith chart, stub, SWR & matching guides
  - Operating modes (APRS, Packet, CW/Prosigns, RTTY, PSK31, SSTV, Satellite, EmComm, SDR)
  - Space weather & propagation (NOAA SWPC/DRAP, Sporadic-E, Tropo, NVIS, Fresnel, Ionosphere)
  - China MIIT Order 67 / SC 672 / ITU-R3 vs R2 frequency allocations & CN callsigns & RF safety
  - PySDR hands-on SDR chapters (RTL-SDR, Pluto, HackRF, link budgets, noise, sampling, filters, IQ)

Pack B (`data/raw/ham_se_tier2_for_grok/`):
  Remaining 1,100+ real Amateur Radio Stack Exchange practical Q&As (a_score >= 2 or
  accepted with a_score >= 1) strictly disjoint from the already-distilled 1,937 Tier-1 posts.
"""
from __future__ import annotations

import html
import json
import math
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

CPT_DIR = Path(r"H:\我的云端硬盘\HamLLM 参考资料\CPT")
PYSDR_TAR = Path(r"H:\我的云端硬盘\HamLLM 参考资料\PySDR\PySDR-source-repo-github-777arc.tar.gz")
POSTS_XML = ROOT / "data" / "raw" / "ham_stackexchange" / "Posts.xml"
TIER1_SE_JSONL = ROOT / "data" / "raw" / "ham_stackexchange" / "ham_se_qa_raw.jsonl"

OUT_MANUALS = ROOT / "data" / "raw" / "practical_manuals_for_grok"
OUT_SE_TIER2 = ROOT / "data" / "raw" / "ham_se_tier2_for_grok"

# Pack A curated list: (filename, domain_tag, lang) -- ZERO overlap with rf_cpt_for_grok!
MANUAL_SOURCES: list[tuple[str, str, str]] = [
    # 1. WSJT-X official guides
    ("WSJTX_GUIDE_Basic_Operating_Tutorial.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_Making_QSOs.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_VHF_Features.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_WSPR_Mode.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_Protocol_Specifications.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_Decoder_Notes.md", "wsjtx_digital", "en"),
    ("WSJTX_GUIDE_Frequently_Asked_Questions.md", "wsjtx_digital", "en"),
    # 2. China / ITU-R3 vs R2 frequency allocations, regulations & RF safety
    ("CN_REG_MIIT67_Amateur_Radio_Stations.md", "cn_reg_alloc", "zh"),
    ("CN_REG_SC672_Radio_Regulations.md", "cn_reg_alloc", "zh"),
    ("WIKI_ZH_Amateur_radio_frequency_allocations.md", "cn_reg_alloc", "zh"),
    ("WIKI_ZH_Amateur_radio_call_signs_CN.md", "cn_reg_alloc", "zh"),
    ("WIKI_EN_Amateur_radio_frequency_allocations.md", "global_alloc", "en"),
    ("WIKI_EN_Electromagnetic_radiation_and_health.md", "rf_safety", "en"),
    # 3. Practical feedline, balun, tuner, Smith chart, stub & matching
    ("WIKI_EN_Antenna_tuner.md", "feedline_matching", "en"),
    ("WIKI_EN_Balun.md", "feedline_matching", "en"),
    ("WIKI_EN_Coaxial_cable.md", "feedline_matching", "en"),
    ("WIKI_EN_Transmission_line.md", "feedline_matching", "en"),
    ("WIKI_EN_Impedance_matching.md", "feedline_matching", "en"),
    ("WIKI_EN_Standing_wave_ratio.md", "feedline_matching", "en"),
    ("WIKI_EN_Return_loss.md", "feedline_matching", "en"),
    ("WIKI_EN_Velocity_factor.md", "feedline_matching", "en"),
    ("WIKI_EN_Smith_chart.md", "feedline_matching", "en"),
    ("WIKI_EN_Stub_electronics.md", "feedline_matching", "en"),
    ("WIKI_EN_Quarter_wave_impedance_transformer.md", "feedline_matching", "en"),
    # 4. Practical operating modes, APRS, EmComm, Satellite, SDR, Superhet
    ("WIKI_EN_Amateur_radio_emergency_communications.md", "operating_modes", "en"),
    ("WIKI_EN_Automatic_Packet_Reporting_System.md", "operating_modes", "en"),
    ("WIKI_EN_Packet_radio.md", "operating_modes", "en"),
    ("WIKI_EN_FT8.md", "operating_modes", "en"),
    ("WIKI_EN_WSPR_amateur_radio_software.md", "operating_modes", "en"),
    ("WIKI_EN_PSK31.md", "operating_modes", "en"),
    ("WIKI_EN_Radioteletype.md", "operating_modes", "en"),
    ("WIKI_EN_Slow_scan_television.md", "operating_modes", "en"),
    ("WIKI_EN_R_S_T_system.md", "operating_modes", "en"),
    ("WIKI_EN_Prosigns_for_Morse_code.md", "operating_modes", "en"),
    ("WIKI_EN_Software_defined_radio.md", "sdr_receiver", "en"),
    ("WIKI_EN_Superheterodyne_receiver.md", "sdr_receiver", "en"),
    ("WIKI_ZH_Amateur_radio_satellite.md", "operating_modes_zh", "zh"),
    ("WIKI_ZH_FT8.md", "operating_modes_zh", "zh"),
    ("WIKI_ZH_Q_code.md", "operating_modes_zh", "zh"),
    ("WIKI_ZH_Software_defined_radio.md", "sdr_receiver_zh", "zh"),
    ("WIKI_ZH_Smith_chart.md", "feedline_matching_zh", "zh"),
    # 5. NOAA Space Weather + Propagation (NVIS, Sporadic-E, Tropo, Fresnel, Ionosphere)
    ("NOAA_DRAP_Documentation.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Scales.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Scales_Explanation.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_UsersGuide.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Planetary_K_index.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Station_K_A_Indices.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_F107_Radio_Emissions.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Sunspots_Solar_Cycle.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_GOES_Xray_Flux.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Geophysical_Alert_WWV.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_27Day_Outlook.md", "space_weather_prop", "en"),
    ("NOAA_SWPC_Alerts_Watches_Warnings.md", "space_weather_prop", "en"),
    ("WIKI_EN_Near_vertical_incidence_skywave.md", "space_weather_prop", "en"),
    ("WIKI_EN_Sporadic_E_propagation.md", "space_weather_prop", "en"),
    ("WIKI_EN_Tropospheric_propagation.md", "space_weather_prop", "en"),
    ("WIKI_EN_Fresnel_zone.md", "space_weather_prop", "en"),
    ("WIKI_EN_Ground_wave.md", "space_weather_prop", "en"),
    ("WIKI_EN_Skywave.md", "space_weather_prop", "en"),
    ("WIKI_EN_Maximum_usable_frequency.md", "space_weather_prop", "en"),
    ("WIKI_EN_Space_weather.md", "space_weather_prop", "en"),
    ("WIKI_ZH_Ionosphere.md", "space_weather_prop_zh", "zh"),
    ("WIKI_ZH_Geomagnetic_storm.md", "space_weather_prop_zh", "zh"),
]

# Selected hands-on PySDR chapters (excluding pure GUI/FPV/academic DOA)
PYSDR_CHAPTERS = [
    "rtlsdr.rst",
    "pluto.rst",
    "hackrf.rst",
    "link_budgets.rst",
    "noise.rst",
    "sampling.rst",
    "frequency_domain.rst",
    "filters.rst",
    "iq_files.rst",
    "digital_modulation.rst",
    "multipath_fading.rst",
    "sdr_frameworks.rst",
]

TARGET_CHARS = 3800
MAX_CHARS = 4800
MIN_CHARS = 450

CUT_SECTION_RE = re.compile(
    r"^#{1,3}\s*(references|bibliography|external links|see also|further reading|notes|citations|参考文献|外部链接|参见|注释)\b",
    re.IGNORECASE,
)


def clean_markdown(text: str) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    kept: list[str] = []
    for ln in lines:
        if CUT_SECTION_RE.match(ln.strip()):
            break
        kept.append(ln)
    out = "\n".join(kept)
    out = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def clean_rst(text: str) -> str:
    """Strip Sphinx directives/image blocks and long plotting code blocks from PySDR .rst."""
    lines = text.replace("\r\n", "\n").splitlines()
    out: list[str] = []
    skip_block = False
    skip_indent = 0
    for ln in lines:
        stripped = ln.strip()
        indent = len(ln) - len(ln.lstrip(" "))
        if skip_block:
            if stripped == "" or indent > skip_indent:
                continue
            skip_block = False
        if re.match(r"^\.\.\s+(image|figure|raw|toctree|meta|code-block::\s*python)\b", stripped):
            skip_block = True
            skip_indent = indent
            continue
        if stripped.startswith(".. _") or stripped.startswith(":alt:") or stripped.startswith(":align:"):
            continue
        out.append(ln)
    s = "\n".join(out)
    s = re.sub(r":math:`([^`]+)`", r"$\1$", s)
    s = re.sub(r":ref:`([^`<]+)(?:<[^>]+>)?`", r"\1", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def split_passages(text: str, target: int = TARGET_CHARS, hard_max: int = MAX_CHARS) -> list[str]:
    text = text.strip()
    if len(text) < MIN_CHARS:
        return []
    if len(text) <= hard_max:
        return [text]

    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    passages: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for p in paras:
        parts = [p]
        if len(p) > hard_max:
            parts = []
            cur = ""
            for ln in [x.strip() for x in p.split("\n") if x.strip()]:
                if cur and len(cur) + len(ln) + 1 > target:
                    parts.append(cur)
                    cur = ln
                else:
                    cur = f"{cur}\n{ln}" if cur else ln
            if cur:
                parts.append(cur)
        for sp in parts:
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


def pack_batches(items: list[dict], out_dir: Path, prefix: str, num_batches: int, size_fn) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.jsonl"):
        old.unlink()

    total_sz = sum(size_fn(x) for x in items)
    target = math.ceil(total_sz / num_batches)
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_sz = 0
    for it in items:
        rem = num_batches - len(batches)
        sz = size_fn(it)
        if cur and rem > 1 and cur_sz + sz > target * 1.05:
            batches.append(cur)
            cur = []
            cur_sz = 0
        cur.append(it)
        cur_sz += sz
    if cur:
        batches.append(cur)

    stats = []
    for i, batch in enumerate(batches, start=1):
        p = out_dir / f"{prefix}_{i:02d}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for item in batch:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        stats.append(
            {
                "file": p.name,
                "items": len(batch),
                "chars": sum(size_fn(x) for x in batch),
                "size_kb": round(p.stat().st_size / 1024, 1),
            }
        )
    return stats


def build_pack_a(hidx) -> dict:
    chunks: list[dict] = []
    by_domain = Counter()
    dropped_leak = 0
    missing: list[str] = []

    for fname, domain, lang in MANUAL_SOURCES:
        path = CPT_DIR / fname
        if not path.is_file():
            missing.append(fname)
            continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_markdown(raw)
        doc_id = path.stem
        for p_idx, p_text in enumerate(split_passages(cleaned), start=1):
            if holdout.content_leaks({"question": p_text[:600], "prompt": p_text[:600]}, hidx):
                dropped_leak += 1
                continue
            chunks.append(
                {
                    "chunk_id": f"{doc_id}__p{p_idx:03d}",
                    "doc_id": doc_id,
                    "source_file": fname,
                    "domain": domain,
                    "lang": lang,
                    "char_len": len(p_text),
                    "text": p_text,
                }
            )
            by_domain[domain] += 1

    # Add PySDR chapters directly from source tarball
    if PYSDR_TAR.is_file():
        with tarfile.open(PYSDR_TAR, "r:gz") as tf:
            members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
            for ch in PYSDR_CHAPTERS:
                m = members.get(ch)
                if not m:
                    continue
                fobj = tf.extractfile(m)
                if not fobj:
                    continue
                raw = fobj.read().decode("utf-8", errors="ignore")
                cleaned = clean_rst(raw)
                doc_id = f"PySDR_{Path(ch).stem}"
                for p_idx, p_text in enumerate(split_passages(cleaned), start=1):
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}__p{p_idx:03d}",
                            "doc_id": doc_id,
                            "source_file": f"PySDR/{ch}",
                            "domain": "pysdr_hands_on",
                            "lang": "en",
                            "char_len": len(p_text),
                            "text": p_text,
                        }
                    )
                    by_domain["pysdr_hands_on"] += 1

    batch_stats = pack_batches(chunks, OUT_MANUALS, "practical_manual_batch", 12, lambda x: x["char_len"])
    manifest = {
        "out_dir": str(OUT_MANUALS),
        "total_chunks": len(chunks),
        "total_chars": sum(c["char_len"] for c in chunks),
        "avg_chunk_chars": round(sum(c["char_len"] for c in chunks) / max(1, len(chunks)), 1),
        "dropped_leak": dropped_leak,
        "missing_files": missing,
        "by_domain": dict(by_domain),
        "batches": batch_stats,
    }
    (OUT_MANUALS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


IMG_TAG_RE = re.compile(r"<img\b", re.I)
FIG_TEXT_RE = re.compile(
    r"\b(?:in\s+this\s+(?:image|picture|photo|schematic|diagram|screenshot|graph|plot|chart)"
    r"|shown\s+(?:in\s+the\s+)?(?:image|picture|photo|schematic|diagram|screenshot|above|below)"
    r"|attached\s+(?:image|photo|schematic|diagram|screenshot))\b",
    re.I,
)
BLOCK_BREAK_RE = re.compile(r"</?(?:p|div|br|li|ul|ol|h[1-6]|blockquote|tr|hr)[^>]*>", re.I)
CODE_OPEN_RE = re.compile(r"<pre[^>]*><code[^>]*>", re.I)
CODE_CLOSE_RE = re.compile(r"</code></pre>", re.I)
INLINE_CODE_RE = re.compile(r"</?code[^>]*>", re.I)
ALL_TAGS_RE = re.compile(r"<[^>]+>")


def html_to_text(raw_html: str) -> str:
    s = raw_html or ""
    s = CODE_OPEN_RE.sub("\n```\n", s)
    s = CODE_CLOSE_RE.sub("\n```\n", s)
    s = INLINE_CODE_RE.sub("`", s)
    s = BLOCK_BREAK_RE.sub("\n", s)
    s = ALL_TAGS_RE.sub("", s)
    s = html.unescape(s)
    s = "\n".join(ln.rstrip() for ln in s.splitlines())
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def parse_tags(tag_str: str) -> list[str]:
    if not tag_str:
        return []
    if "<" in tag_str:
        return re.findall(r"<([^>]+)>", tag_str)
    return [t for t in tag_str.strip("|").split("|") if t]


def build_pack_b(hidx) -> dict:
    tier1_ids = {
        json.loads(l)["id"]
        for l in TIER1_SE_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    questions: dict[int, dict] = {}
    answers_by_q: dict[int, list[dict]] = {}

    for _ev, elem in ET.iterparse(str(POSTS_XML), events=("end",)):
        if elem.tag != "row":
            continue
        pt = elem.attrib.get("PostTypeId")
        pid = int(elem.attrib["Id"])
        score = int(elem.attrib.get("Score", "0"))
        body = elem.attrib.get("Body", "")
        if pt == "1":
            questions[pid] = {
                "id": pid,
                "title": (elem.attrib.get("Title") or "").strip(),
                "body_html": body,
                "score": score,
                "accepted_id": int(elem.attrib["AcceptedAnswerId"]) if elem.attrib.get("AcceptedAnswerId") else None,
                "closed": bool(elem.attrib.get("ClosedDate")),
                "tags": parse_tags(elem.attrib.get("Tags", "")),
            }
        elif pt == "2":
            parent = int(elem.attrib.get("ParentId", "0"))
            if parent:
                answers_by_q.setdefault(parent, []).append(
                    {"id": pid, "body_html": body, "score": score}
                )
        elem.clear()

    kept: list[dict] = []
    stats = Counter()
    tag_counts = Counter()

    for qid, q in questions.items():
        rid = f"ham-se-{qid}"
        if rid in tier1_ids:
            stats["skipped_already_in_tier1"] += 1
            continue
        if q["closed"]:
            stats["dropped_closed"] += 1
            continue
        ans_list = answers_by_q.get(qid, [])
        if not ans_list:
            continue
        if IMG_TAG_RE.search(q["body_html"]) or FIG_TEXT_RE.search(q["body_html"]):
            stats["dropped_image_q"] += 1
            continue

        ans_list.sort(key=lambda a: (a["id"] == q["accepted_id"], a["score"]), reverse=True)
        best = ans_list[0]
        is_acc = best["id"] == q["accepted_id"]
        if not (best["score"] >= 2 or (is_acc and best["score"] >= 1)):
            continue

        q_text = html_to_text(q["body_html"])
        a_text = html_to_text(best["body_html"])
        if len(a_text) < 160 or len(q_text) > 3500 or len(a_text) > 6000:
            stats["dropped_len"] += 1
            continue

        full_q = f"{q['title']}\n\n{q_text}".strip()
        if holdout.content_leaks({"question": full_q, "prompt": full_q}, hidx):
            stats["dropped_leak"] += 1
            continue

        runner_up = None
        for cand in ans_list[1:]:
            if cand["id"] != best["id"] and cand["score"] >= 2 and not IMG_TAG_RE.search(cand["body_html"]):
                txt = html_to_text(cand["body_html"])
                if 150 <= len(txt) <= 2500:
                    runner_up = {"answer_id": cand["id"], "score": cand["score"], "text": txt}
                    break

        kept.append(
            {
                "id": rid,
                "source": "ham.stackexchange.com",
                "license": "CC-BY-SA-4.0",
                "source_url": f"https://ham.stackexchange.com/q/{qid}",
                "is_accepted": is_acc,
                "q_score": q["score"],
                "a_score": best["score"],
                "tags": q["tags"],
                "title": q["title"],
                "question_body": q_text,
                "answer_body": a_text,
                "runner_up_answer": runner_up,
            }
        )
        for t in q["tags"]:
            tag_counts[t] += 1

    kept.sort(key=lambda r: (r["a_score"] + r["q_score"] + (3 if r["is_accepted"] else 0)), reverse=True)
    batch_stats = pack_batches(
        kept,
        OUT_SE_TIER2,
        "ham_se_tier2_batch",
        10,
        lambda x: len(x["title"]) + len(x["question_body"]) + len(x["answer_body"]),
    )
    manifest = {
        "out_dir": str(OUT_SE_TIER2),
        "kept": len(kept),
        "stats": dict(stats),
        "top_tags": tag_counts.most_common(25),
        "batches": batch_stats,
    }
    (OUT_SE_TIER2 / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    hidx = holdout.build_content_index()
    ma = build_pack_a(hidx)
    mb = build_pack_b(hidx)
    print("=== PACK A: PRACTICAL MANUALS & PYSDR & SPACE WEATHER & CN ALLOC ===")
    print(json.dumps(ma, ensure_ascii=False, indent=2))
    print("=== PACK B: HAM.SE TIER-2 PRACTICAL Q&As ===")
    print(json.dumps(mb, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
