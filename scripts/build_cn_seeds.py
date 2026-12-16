#!/usr/bin/env python3
"""Build §14 Chinese question-pool + regulation seeds (CRAC 2025 + MIIT/State Council rules).

No DeepSeek API calls. Downloads public Chinese regulation texts into gitignored
data/raw/ when --download is passed, parses CRAC 2025 A/B/C/combined texts from
data/raw/, writes gitignored data/seeds/cn_crac.jsonl, and writes an ID-only
manifest (no CRAC stems or choices) to data/seeds/cn_crac_manifest.json.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
import lora_eval  # noqa: E402
from common import DATA, RAW_DIR, ROOT, write_jsonl  # noqa: E402

try:
    NY = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:
    NY = timezone(timedelta(hours=-5), "EST")
SEEDS_OUT = DATA / "seeds" / "cn_crac.jsonl"
MANIFEST_OUT = DATA / "seeds" / "cn_crac_manifest.json"

CRAC_SOURCE = (
    "CRAC《业余无线电台操作技术能力验证题库（2025 年版）》（2025-08-09 公开文件，"
    "2025-10-01 起启用；经工信部无线电管理局审定、委托 CRAC 公开发布）。"
)
CRAC_LICENSE = "Officially published under MIIT authorization; no public-domain or CC license (on-box seeds only)"
CRAC_URL = "https://www.crac.org.cn/?p=1287"

REG_SOURCES = {
    "miit_order67": {
        "file": "miit_order67.html",
        "url": "https://www.gov.cn/gongbao/2024/issue_11286/202404/content_6945591.html",
        "title": "《业余无线电台管理办法》（工业和信息化部令第67号，2024-03-01施行）",
        "license": "Official Chinese ministerial regulation (中华人民共和国工业和信息化部令)",
        "required": True,
    },
    "order672": {
        "file": "radio_reg_order672.html",
        "url": "https://www.gov.cn/gongbao/content/2016/content_5148745.htm",
        "title": "《中华人民共和国无线电管理条例》（国务院、中央军委令第672号，2016-12-01施行）",
        "license": "Official Chinese administrative regulation (国务院、中央军委令)",
        "required": True,
    },
    "order62": {
        "file": "freq_alloc_order62.html",
        "url": "https://www.gov.cn/gongbao/2023/issue_10646/202308/content_6898890.html",
        "title": "《中华人民共和国无线电频率划分规定》（工业和信息化部令第62号，2023-07-01施行）",
        "license": "Official Chinese ministerial regulation (中华人民共和国工业和信息化部令)",
        "required": True,
    },
    "exam_std": {
        "file": "crac_exam_standard_2025.pdf",
        "url": "https://www.crac.org.cn/userfiles/file/20250728/20250728133610_2877.pdf",
        "title": "《各类别业余无线电台操作技术能力验证考核标准》（CRAC 2025）",
        "license": "Official CRAC/MIIT exam notice attachment",
        "required": True,
    },
    "homebrew": {
        "file": "crac_homebrew_guidance.html",
        "url": "https://www.crac.org.cn/?p=1239",
        "title": "《使用自制、改装、拼装的无线电发射设备申请设置、使用业余无线电台》（CRAC 2022-02-22）",
        "license": "Official CRAC guidance page",
        "required": True,
    },
    "callsign_annex2": {
        "file": "miit_callsign_annex2.pdf",
        "url": "https://www.miit.gov.cn/cms_files/filemanager/1226211233/attach/20238/e3a97cec523441028cc51de62886101c.pdf",
        "title": "《业余无线电台呼号编制和核发要求》（第67号令附件2）",
        "license": "Official MIIT annex PDF",
        "required": False,
    },
}

# 20 amateur-radio-relevant articles selected from Order 672 (85 articles total).
ORDER672_AMATEUR_ARTICLES = (
    6, 14, 27, 29, 30, 31, 32, 33, 34, 37,
    38, 39, 40, 41, 44, 49, 64, 65, 70, 72,
)

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ARTICLE_HEADER_RE = re.compile(r"^第([一二三四五六七八九十百零]+)条$")
_CHAPTER_HEADER_RE = re.compile(r"^第[一二三四五六七八九十百零]+章\b")
_DEFAULT_STOP_PREFIXES = (
    "附件：", "附件:", "附件1", "目 录", "目录", "相关稿件", "扫一扫",
    "【打印", "分享到", "（以上附件略", "（以上具体内容略",
)


def cn_numeral_to_int(word: str) -> int:
    """Convert Chinese article numerals ('一'..'九百九十九') to int."""
    s = (word or "").strip().replace("零", "")
    if not s:
        return 0
    total = 0
    if "百" in s:
        left, s = s.split("百", 1)
        total += (_CN_DIGITS[left] if left else 1) * 100
    if "十" in s:
        left, s = s.split("十", 1)
        total += (_CN_DIGITS[left] if left else 1) * 10
    if s:
        total += _CN_DIGITS[s]
    return total


def html_to_lines(html_text: str) -> list[str]:
    """Strip HTML tags/scripts/styles and return normalized non-empty lines."""
    no_scripts = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html_text or "", flags=re.S | re.I)
    text = html_lib.unescape(re.sub(r"<[^>]+>", "\n", no_scripts))
    return [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]


def parse_html_articles(
    html_text: str,
    *,
    stop_prefixes: tuple[str, ...] = _DEFAULT_STOP_PREFIXES,
) -> list[dict]:
    """Parse Chinese legislative articles ('第一条' .. '第N条') from HTML text."""
    lines = html_to_lines(html_text)
    articles: list[dict] = []
    current_num: int | None = None
    current_label = ""
    body_lines: list[str] = []

    def flush() -> None:
        nonlocal current_num, current_label, body_lines
        if current_num is not None and body_lines:
            articles.append({
                "number": current_num,
                "label": current_label,
                "text": "\n".join(body_lines).strip(),
            })
        current_num = None
        current_label = ""
        body_lines = []

    for ln in lines:
        if any(ln.startswith(pref) for pref in stop_prefixes):
            if current_num is not None:
                flush()
                break
        m = _ARTICLE_HEADER_RE.match(ln)
        if m:
            flush()
            current_num = cn_numeral_to_int(m.group(1))
            current_label = ln
            continue
        if current_num is None:
            continue
        if _CHAPTER_HEADER_RE.match(ln):
            continue
        body_lines.append(ln)
    flush()
    return articles


def download_regulation_sources(raw_dir: Path, force: bool = False) -> dict[str, str]:
    """Fetch missing public Chinese regulation files into gitignored raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for key, meta in REG_SOURCES.items():
        dest = raw_dir / meta["file"]
        if dest.exists() and not force:
            status[key] = f"cached ({dest.stat().st_size} bytes)"
            continue
        req = urllib.request.Request(meta["url"], headers={"User-Agent": "Mozilla/5.0 HamLLM-CN-Corpus/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            status[key] = f"downloaded ({len(data)} bytes)"
        except (urllib.error.URLError, OSError) as exc:
            if meta["required"]:
                raise RuntimeError(f"Failed to download required source {key} ({meta['url']}): {exc}") from exc
            status[key] = f"skipped_optional ({exc})"
    return status


def parse_crac_sections(raw_path: Path) -> dict[str, str]:
    """Map source_id -> official syllabus section from [P] lines."""
    sections: dict[str, str] = {}
    section = ""
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[P]"):
            section = line[3:].strip()
        elif line.startswith("[I]"):
            sections[line[3:].strip()] = section
    return sections


def build_crac_exam_seeds(raw_dir: Path) -> tuple[list[dict], dict]:
    """Build 1,375 deduplicated CRAC 2025 exam seeds tagged with A/B/C classes."""
    all_path = raw_dir / "crac-all.txt"
    if not all_path.exists():
        raise FileNotFoundError(f"Missing {all_path}; run scripts/prepare_crac_raw.py first")

    class_sets: dict[str, set[str]] = {}
    for cls, fname in (("A", "crac-a.txt"), ("B", "crac-b.txt"), ("C", "crac-c.txt")):
        p = raw_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}; run scripts/prepare_crac_raw.py first")
        class_sets[cls] = set(holdout.parse_crac_raw(p))

    parsed_all = holdout.parse_crac_raw(all_path)
    keys_all = lora_eval.parse_crac_keys(all_path)
    sections_all = parse_crac_sections(all_path)

    expected_counts = {"A": 683, "B": 1143, "C": 1282}
    for cls, want in expected_counts.items():
        if len(class_sets[cls]) != want:
            raise RuntimeError(f"CRAC {cls} count {len(class_sets[cls])} != expected {want}")
    if len(parsed_all) != 1375:
        raise RuntimeError(f"CRAC combined count {len(parsed_all)} != expected 1375")

    seeds: list[dict] = []
    n_multi = 0
    for sid, (question, choices) in parsed_all.items():
        if len(choices) != 4:
            raise RuntimeError(f"{sid}: expected 4 choices, got {len(choices)}")
        raw_key = keys_all.get(sid, "")
        if not raw_key or not re.fullmatch(r"[A-D]{1,4}", raw_key):
            raise RuntimeError(f"{sid}: invalid [T] key {raw_key!r}")
        key = "".join(sorted(set(raw_key)))
        multi = len(key) > 1
        if multi:
            n_multi += 1

        classes = [cls for cls in ("A", "B", "C") if sid in class_sets[cls]]
        if not classes:
            raise RuntimeError(f"{sid}: not present in any of A/B/C pools")
        class_str = "/".join(classes)
        section = sections_all.get(sid, "")
        qtype_label = "多选题" if multi else "单选题"

        choices_block = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(choices))
        gold_parts = [f"{ch}. {choices['ABCD'.index(ch)]}" for ch in key]
        gold_joined = "；".join(gold_parts) if multi else gold_parts[0]
        gold_answer = f"{key}。{gold_joined}" if multi else gold_joined
        source_text = (
            f"官方题目 {sid}（适用类别：{class_str}；大纲小节：{section}；{qtype_label}）\n"
            f"题干：{question}\n"
            f"{choices_block}\n"
            f"正确答案：{gold_answer}"
        )
        seeds.append({
            "id": f"cn-crac-{sid}",
            "source": CRAC_SOURCE,
            "license": CRAC_LICENSE,
            "lang": "zh",
            "type": "exam",
            "category": "china",
            "pool": "crac-2025",
            "source_id": sid,
            "classes": classes,
            "min_class": classes[0],
            "section": section,
            "multi": multi,
            "source_text": source_text,
            "gold_answer": gold_answer,
            "gold_values": {},
            "netlist": None,
            "circuit_kind": None,
            "source_url": CRAC_URL,
            "notes": f"pool=crac-2025; classes={class_str}; section={section}; multi={multi}",
        })

    if n_multi != 252:
        raise RuntimeError(f"CRAC multi-choice count {n_multi} != expected 252")
    stats = {
        "total": len(seeds),
        "single": len(seeds) - n_multi,
        "multi": n_multi,
        "class_counts": {cls: len(class_sets[cls]) for cls in ("A", "B", "C")},
    }
    return seeds, stats


def _reg_seed(
    *,
    seed_id: str,
    source: str,
    license_str: str,
    pool: str,
    source_id: str,
    heading: str,
    text: str,
    url: str,
    notes: str,
) -> dict:
    clean_text = text.strip()
    return {
        "id": seed_id,
        "source": source,
        "license": license_str,
        "lang": "zh",
        "type": "regulation",
        "category": "china",
        "pool": pool,
        "source_id": source_id,
        "heading": heading,
        "source_text": f"{heading}\n{clean_text}",
        "gold_answer": clean_text,
        "gold_values": {},
        "netlist": None,
        "circuit_kind": None,
        "source_url": url,
        "notes": notes,
    }


def _parse_exam_standard_pdf(pdf_path: Path) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Collapse single-PDF intraline breaks cleanly while keeping section breaks.
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    joined: list[str] = []
    for ln in lines:
        if re.match(r"^(附件|[一二三四五六七八九十]+、|为做好|[ABC]\s*类验证|作答多选题)", ln) or not joined:
            joined.append(ln)
        else:
            prev = joined[-1]
            if re.search(r"[\u4e00-\u9fff，。；：、（）]$", prev) or re.match(r"^[\u4e00-\u9fff，。；：、（）]", ln):
                joined[-1] = prev + ln
            else:
                joined[-1] = prev + " " + ln
    text = "\n".join(joined)
    # Split into 2 coherent seeds: (1) exam authority & tech guidance; (2) A/B/C paper structure & scoring rules.
    idx_two = text.find("二、")
    idx_three = text.find("三、")
    if idx_two < 0 or idx_three < 0:
        raise RuntimeError(f"Unexpected layout in {pdf_path}")
    part1 = (text[:idx_two].strip() + "\n" + text[idx_three:].strip()).strip()
    part2 = text[idx_two:idx_three].strip()
    meta = REG_SOURCES["exam_std"]
    return [
        _reg_seed(
            seed_id="cn-exam-std-01",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-exam-std",
            source_id="exam-std-01",
            heading="《各类别业余无线电台操作技术能力验证考核标准》第一条、第三条（题库与组织）",
            text=part1,
            url=meta["url"],
            notes="pool=cn-exam-std; section=1,3",
        ),
        _reg_seed(
            seed_id="cn-exam-std-02",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-exam-std",
            source_id="exam-std-02",
            heading="《各类别业余无线电台操作技术能力验证考核标准》第二条（A/B/C类试卷题量、时长与合格线）",
            text=part2,
            url=meta["url"],
            notes="pool=cn-exam-std; section=2",
        ),
    ]


def _parse_homebrew_html(html_path: Path) -> list[dict]:
    lines = html_to_lines(html_path.read_text(encoding="utf-8", errors="replace"))
    start = next((i for i, ln in enumerate(lines) if ln.startswith("国家鼓励业余无线电爱好者")), -1)
    end = next((i for i, ln in enumerate(lines) if ln in {"资料下载", "友情链接"}), len(lines))
    if start < 0:
        raise RuntimeError(f"Could not find homebrew article body in {html_path}")
    body = lines[start:end]
    idx_two = next((i for i, ln in enumerate(body) if ln.startswith("（二）")), -1)
    if idx_two <= 0:
        raise RuntimeError(f"Could not split homebrew sections in {html_path}")
    part1 = "\n".join(body[:idx_two]).strip()
    part2 = "\n".join(body[idx_two:]).strip()
    meta = REG_SOURCES["homebrew"]
    return [
        _reg_seed(
            seed_id="cn-homebrew-01",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-homebrew",
            source_id="homebrew-01",
            heading="《使用自制、改装、拼装的无线电发射设备申请设置、使用业余无线电台》总则与自制设备要求",
            text=part1,
            url=meta["url"],
            notes="pool=cn-homebrew; part=general+selfmade",
        ),
        _reg_seed(
            seed_id="cn-homebrew-02",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-homebrew",
            source_id="homebrew-02",
            heading="《使用自制、改装、拼装的无线电发射设备申请设置、使用业余无线电台》改装与拼装设备要求",
            text=part2,
            url=meta["url"],
            notes="pool=cn-homebrew; part=modified+assembled",
        ),
    ]


def _parse_callsign_annex2_pdf(pdf_path: Path) -> list[dict]:
    """Parse Annex 2 callsign rules and provincial block table when PDF is available."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    if len(reader.pages) < 2:
        raise RuntimeError(f"Expected >= 2 pages in {pdf_path}")

    p1_lines = [ln.strip() for ln in (reader.pages[0].extract_text() or "").splitlines() if ln.strip()]
    # Drop leading page number "1" and header "附件 2"
    p1_body: list[str] = []
    for ln in p1_lines:
        if ln in {"1", "附件 2", "业余无线电台呼号编制和核发要求"}:
            continue
        if not p1_body or re.match(r"^(呼号|电台种类|分区编号|各省)", ln):
            p1_body.append(ln)
        else:
            prev = p1_body[-1]
            if re.search(r"[\u4e00-\u9fff，。；：、（）～~]$", prev) or re.match(r"^[\u4e00-\u9fff，。；：、（）]", ln):
                p1_body[-1] = prev + ln
            else:
                p1_body[-1] = prev + " " + ln
    p1_text = "\n".join(p1_body)

    p2_raw = re.sub(r"\s+", " ", (reader.pages[1].extract_text() or ""))
    note_m = re.search(r"注：.*", p2_raw)
    note_text = note_m.group(0).strip() if note_m else ""
    body2 = p2_raw[: note_m.start()] if note_m else p2_raw
    # Remove header columns up to "数量" (second occurrence)
    hdr_end = body2.rfind("数量")
    table_blob = body2[hdr_end + 2 :] if hdr_end >= 0 else body2
    # Clean header residue embedded after 北京 B ...
    table_blob = re.sub(r"一般业余\s*无线电台：.*?业余信标台：\s*R", "", table_blob)
    # Match each province entry: Chinese province name, optional zone digit, 2-letter block, count, 3-letter block, count
    row_re = re.compile(
        r"([\u4e00-\u9fff](?:\s*[\u4e00-\u9fff]){1,2})\s*(?:B\s*)?(\d\s+)?([A-Z]{2}~[A-Z]{2})\s+(\d+)\s+([A-Z]{3}~[A-Z]{3})\s+(\d+)"
    )
    rows: list[tuple[str, str, str, str, str, str]] = []
    current_zone = ""
    for m in row_re.finditer(table_blob):
        prov = re.sub(r"\s+", "", m.group(1))
        if m.group(2):
            current_zone = m.group(2).strip()
        rows.append((prov, current_zone, m.group(3), m.group(4), m.group(5), m.group(6)))
    if len(rows) != 31 or any(not r[1] for r in rows):
        raise RuntimeError(f"Expected 31 provincial callsign rows in {pdf_path}, got {len(rows)}")

    def fmt_rows(sub: list[tuple[str, str, str, str, str, str]]) -> str:
        header = (
            "呼号前缀：B；一般业余无线电台种类字母：G、H、I、D、A、B、C、E、F、K、L；"
            "业余中继台和业余信标台种类字母：R。\n"
            "省（区、市） | 分区编号 | 四部分双字母后缀（数量） | 三字母后缀（数量）"
        )
        lines_out = [header] + [
            f"{prov} | {zone} | {b2}（{n2}） | {b3}（{n3}）"
            for prov, zone, b2, n2, b3, n3 in sub
        ]
        if note_text:
            lines_out.append(note_text)
        return "\n".join(lines_out)

    z1_5 = [r for r in rows if r[1] in {"1", "2", "3", "4", "5"}]
    z6_0 = [r for r in rows if r[1] in {"6", "7", "8", "9", "0"}]
    meta = REG_SOURCES["callsign_annex2"]
    return [
        _reg_seed(
            seed_id="cn-callsign-01",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-callsign",
            source_id="callsign-01",
            heading="《业余无线电台呼号编制和核发要求》（第67号令附件2）呼号四部分构成规则",
            text=p1_text,
            url=meta["url"],
            notes="pool=cn-callsign; part=structure",
        ),
        _reg_seed(
            seed_id="cn-callsign-02",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-callsign",
            source_id="callsign-02",
            heading="《业余无线电台呼号编制和核发要求》（第67号令附件2）1-5区各省呼号号段分配表",
            text=fmt_rows(z1_5),
            url=meta["url"],
            notes="pool=cn-callsign; zones=1-5",
        ),
        _reg_seed(
            seed_id="cn-callsign-03",
            source=meta["title"],
            license_str=meta["license"],
            pool="cn-callsign",
            source_id="callsign-03",
            heading="《业余无线电台呼号编制和核发要求》（第67号令附件2）6-0区各省呼号号段分配表",
            text=fmt_rows(z6_0),
            url=meta["url"],
            notes="pool=cn-callsign; zones=6-0",
        ),
    ]


def build_cn_regulation_seeds(raw_dir: Path) -> tuple[list[dict], dict]:
    """Build official Chinese regulation seeds from downloaded raw files."""
    seeds: list[dict] = []
    counts: dict[str, int] = {}

    # 1. MIIT Order No. 67 (all 58 articles)
    m67 = REG_SOURCES["miit_order67"]
    o67_articles = parse_html_articles((raw_dir / m67["file"]).read_text(encoding="utf-8", errors="replace"))
    if len(o67_articles) != 58 or [a["number"] for a in o67_articles] != list(range(1, 59)):
        raise RuntimeError(f"Order 67 parsed {len(o67_articles)} articles, expected 1..58")
    for art in o67_articles:
        n = art["number"]
        seeds.append(_reg_seed(
            seed_id=f"cn-miit67-art{n:02d}",
            source=m67["title"],
            license_str=m67["license"],
            pool="cn-miit67",
            source_id=f"miit67-art{n:02d}",
            heading=f"《业余无线电台管理办法》（工信部令第67号）{art['label']}",
            text=art["text"],
            url=m67["url"],
            notes=f"pool=cn-miit67; article={n}",
        ))
    counts["cn-miit67"] = len(o67_articles)

    # 2. State Council / CMC Order No. 672 (85 articles parsed, 20 amateur-relevant selected)
    m672 = REG_SOURCES["order672"]
    o672_articles = parse_html_articles((raw_dir / m672["file"]).read_text(encoding="utf-8", errors="replace"))
    if len(o672_articles) != 85 or [a["number"] for a in o672_articles] != list(range(1, 86)):
        raise RuntimeError(f"Order 672 parsed {len(o672_articles)} articles, expected 1..85")
    by_num672 = {a["number"]: a for a in o672_articles}
    for n in ORDER672_AMATEUR_ARTICLES:
        art = by_num672[n]
        seeds.append(_reg_seed(
            seed_id=f"cn-order672-art{n:02d}",
            source=m672["title"],
            license_str=m672["license"],
            pool="cn-order672",
            source_id=f"order672-art{n:02d}",
            heading=f"《中华人民共和国无线电管理条例》（第672号令）{art['label']}",
            text=art["text"],
            url=m672["url"],
            notes=f"pool=cn-order672; article={n}",
        ))
    counts["cn-order672"] = len(ORDER672_AMATEUR_ARTICLES)

    # 3. MIIT Order No. 62 (4 order articles)
    m62 = REG_SOURCES["order62"]
    o62_articles = parse_html_articles((raw_dir / m62["file"]).read_text(encoding="utf-8", errors="replace"))
    if len(o62_articles) != 4 or [a["number"] for a in o62_articles] != [1, 2, 3, 4]:
        raise RuntimeError(f"Order 62 parsed {len(o62_articles)} articles, expected 1..4")
    for art in o62_articles:
        n = art["number"]
        seeds.append(_reg_seed(
            seed_id=f"cn-order62-art{n:02d}",
            source=m62["title"],
            license_str=m62["license"],
            pool="cn-order62",
            source_id=f"order62-art{n:02d}",
            heading=f"《中华人民共和国无线电频率划分规定》（工信部令第62号）{art['label']}",
            text=art["text"],
            url=m62["url"],
            notes=f"pool=cn-order62; article={n}",
        ))
    counts["cn-order62"] = len(o62_articles)

    # 4. CRAC Exam Standard PDF (2 coherent seeds)
    std_seeds = _parse_exam_standard_pdf(raw_dir / REG_SOURCES["exam_std"]["file"])
    seeds.extend(std_seeds)
    counts["cn-exam-std"] = len(std_seeds)

    # 5. CRAC Homebrew Guidance HTML (2 coherent seeds)
    hb_seeds = _parse_homebrew_html(raw_dir / REG_SOURCES["homebrew"]["file"])
    seeds.extend(hb_seeds)
    counts["cn-homebrew"] = len(hb_seeds)

    # 6. MIIT Order 67 Annex 2 Callsign PDF (optional: skip if blocked by MIIT WAF)
    annex2_path = raw_dir / REG_SOURCES["callsign_annex2"]["file"]
    if annex2_path.exists():
        cs_seeds = _parse_callsign_annex2_pdf(annex2_path)
        seeds.extend(cs_seeds)
        counts["cn-callsign"] = len(cs_seeds)

    return seeds, counts


def measure_cn_ngram_overlap(exam_seeds: list[dict], crac_raw: Path) -> dict:
    """Measure false-positive holdout content overlaps on non-holdout CRAC items at n=8 vs n=12."""
    spec = holdout.load_holdout()
    hold_ids = set(spec["pools"]["crac-2025"]["ids"])
    index_n8 = holdout.build_content_index(spec, crac_raw=crac_raw)

    # Build a CRAC-only n=12 index to compare character n-gram specificity on Chinese stems.
    crac_map = holdout.parse_crac_raw(crac_raw)
    grams_n12: set[tuple[str, ...]] = set()
    for sid in spec["pools"]["crac-2025"]["source_ids"]:
        if sid in crac_map:
            stem, choices = crac_map[sid]
            for txt in [stem, *choices, " ".join([stem, *choices])]:
                grams_n12 |= holdout.ngrams(holdout.tokenize(txt), n=12)

    non_holdout = [s for s in exam_seeds if s["id"] not in hold_ids]
    flagged_n8 = 0
    flagged_n12 = 0
    for s in non_holdout:
        # Extract stem + choices without header/answer metadata
        lines = (s.get("source_text") or "").splitlines()
        stem_line = next((ln[3:] for ln in lines if ln.startswith("题干：")), "")
        choice_lines = [ln[3:] for ln in lines if re.match(r"^[A-D]\.\s", ln)]
        rec = {"question": stem_line, "choices": choice_lines}
        if holdout.content_leaks(rec, index_n8):
            flagged_n8 += 1
        if any(g in grams_n12 for txt in [stem_line, *choice_lines] for g in holdout.ngrams(holdout.tokenize(txt), n=12)):
            flagged_n12 += 1
    return {
        "non_holdout_checked": len(non_holdout),
        "flagged_at_ngram_8": flagged_n8,
        "flagged_at_ngram_12": flagged_n12,
    }


def build_all(
    raw_dir: Path = RAW_DIR,
    out_path: Path = SEEDS_OUT,
    manifest_path: Path = MANIFEST_OUT,
    download: bool = False,
) -> dict:
    fetch_status = download_regulation_sources(raw_dir) if download else {}
    exam_seeds, exam_stats = build_crac_exam_seeds(raw_dir)
    reg_seeds, reg_counts = build_cn_regulation_seeds(raw_dir)
    seeds = exam_seeds + reg_seeds
    ids = [s["id"] for s in seeds]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate seed IDs detected in Chinese seeds")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, seeds)

    ngram_diag = measure_cn_ngram_overlap(exam_seeds, raw_dir / "crac-all.txt")
    now = datetime.now(NY)
    manifest = {
        "built_at_america_new_york": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed_path": str(out_path.relative_to(ROOT)).replace("\\", "/") if out_path.is_relative_to(ROOT) else str(out_path),
        "license_note": "Official CRAC stems/choices stay gitignored in data/raw/ and data/seeds/cn_crac*.jsonl; this manifest contains IDs and metadata only.",
        "counts": {
            "crac_exam_total": exam_stats["total"],
            "crac_single": exam_stats["single"],
            "crac_multi": exam_stats["multi"],
            "crac_class_counts": exam_stats["class_counts"],
            "regulation_total": len(reg_seeds),
            "regulation_by_pool": reg_counts,
            "total": len(seeds),
        },
        "holdout_ngram_calibration": ngram_diag,
        "sources": {
            "crac_2025": {
                "title": CRAC_SOURCE,
                "url": CRAC_URL,
                "license": CRAC_LICENSE,
                "local_files": ["data/raw/crac-all.txt", "data/raw/crac-a.txt", "data/raw/crac-b.txt", "data/raw/crac-c.txt"],
            },
            **{
                k: {
                    "title": m["title"],
                    "url": m["url"],
                    "license": m["license"],
                    "local_file": f"data/raw/{m['file']}",
                    **({"fetch_status": fetch_status[k]} if k in fetch_status else {}),
                }
                for k, m in REG_SOURCES.items()
            },
        },
        "regulation_seeds": [
            {"id": s["id"], "pool": s["pool"], "heading": s["heading"], "source_url": s["source_url"]}
            for s in reg_seeds
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build §14 Chinese CRAC + regulation seeds (no DeepSeek API calls)")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--out", default=str(SEEDS_OUT))
    p.add_argument("--manifest", default=str(MANIFEST_OUT))
    p.add_argument("--download", action="store_true", help="download missing official Chinese regulations into data/raw/")
    args = p.parse_args(argv)
    manifest = build_all(
        raw_dir=Path(args.raw_dir),
        out_path=Path(args.out),
        manifest_path=Path(args.manifest),
        download=args.download,
    )
    print(json.dumps({
        "wrote_manifest": args.manifest,
        "counts": manifest["counts"],
        "holdout_ngram_calibration": manifest["holdout_ngram_calibration"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
