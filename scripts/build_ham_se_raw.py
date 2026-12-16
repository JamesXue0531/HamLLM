#!/usr/bin/env python3
"""Parse Amateur Radio Stack Exchange (CC BY-SA 4.0) Posts.xml into clean,
leak-checked, text-standalone practical Q&A seeds for Grok SFT distillation.

Input:  data/raw/ham_stackexchange/Posts.xml
Output: data/raw/ham_stackexchange/ham_se_qa_raw.jsonl
        data/raw/ham_stackexchange/ham_se_manifest.json
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

IMG_TAG_RE = re.compile(r"<img\b", re.I)
FIG_TEXT_RE = re.compile(
    r"\b(?:in\s+this\s+(?:image|picture|photo|schematic|diagram|screenshot|graph|plot|chart)"
    r"|shown\s+(?:in\s+the\s+)?(?:image|picture|photo|schematic|diagram|screenshot|above|below)"
    r"|attached\s+(?:image|photo|schematic|diagram|screenshot)"
    r"|look\s+at\s+(?:this|the)\s+(?:image|picture|photo|schematic|diagram))\b",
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
    lines = [ln.rstrip() for ln in s.splitlines()]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def parse_tags(tag_str: str) -> list[str]:
    if not tag_str:
        return []
    if "<" in tag_str:
        return re.findall(r"<([^>]+)>", tag_str)
    return [t for t in tag_str.strip("|").split("|") if t]


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract practical Q&As from Ham.SE Posts.xml")
    ap.add_argument("--posts-xml", default=str(ROOT / "data/raw/ham_stackexchange/Posts.xml"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/ham_stackexchange/ham_se_qa_raw.jsonl"))
    ap.add_argument("--min-q-score", type=int, default=2)
    ap.add_argument("--min-a-score", type=int, default=3)
    ap.add_argument("--max-q-chars", type=int, default=3500)
    ap.add_argument("--max-a-chars", type=int, default=6000)
    args = ap.parse_args()

    xml_path = Path(args.posts_xml)
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing {xml_path}")

    questions: dict[int, dict] = {}
    answers_by_q: dict[int, list[dict]] = {}

    for _event, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != "row":
            continue
        ptype = elem.attrib.get("PostTypeId")
        pid = int(elem.attrib["Id"])
        score = int(elem.attrib.get("Score", "0"))
        body = elem.attrib.get("Body", "")
        if ptype == "1":
            questions[pid] = {
                "id": pid,
                "title": (elem.attrib.get("Title") or "").strip(),
                "body_html": body,
                "score": score,
                "accepted_id": int(elem.attrib["AcceptedAnswerId"]) if elem.attrib.get("AcceptedAnswerId") else None,
                "closed": bool(elem.attrib.get("ClosedDate")),
                "tags": parse_tags(elem.attrib.get("Tags", "")),
                "creation_date": elem.attrib.get("CreationDate", ""),
            }
        elif ptype == "2":
            parent = int(elem.attrib.get("ParentId", "0"))
            if parent:
                answers_by_q.setdefault(parent, []).append({
                    "id": pid,
                    "body_html": body,
                    "score": score,
                    "creation_date": elem.attrib.get("CreationDate", ""),
                })
        elem.clear()

    hidx = holdout.build_content_index()
    stats = Counter()
    kept: list[dict] = []
    tag_counts = Counter()

    for qid, q in sorted(questions.items(), key=lambda kv: -kv[1]["score"]):
        stats["total_questions"] += 1
        if q["closed"]:
            stats["dropped_closed"] += 1
            continue
        ans_list = answers_by_q.get(qid, [])
        if not ans_list:
            stats["dropped_no_answer"] += 1
            continue

        # Choose accepted answer if score >= 2, else highest-scoring answer
        ans_list.sort(key=lambda a: (a["id"] == q["accepted_id"], a["score"]), reverse=True)
        best = ans_list[0]
        if best["id"] == q["accepted_id"] and best["score"] < 2:
            ans_list.sort(key=lambda a: a["score"], reverse=True)
            best = ans_list[0]

        if q["score"] < args.min_q_score and best["score"] < (args.min_a_score + 2):
            stats["dropped_low_q_score"] += 1
            continue
        if best["score"] < args.min_a_score:
            stats["dropped_low_a_score"] += 1
            continue

        if IMG_TAG_RE.search(q["body_html"]) or FIG_TEXT_RE.search(q["body_html"]):
            stats["dropped_image_dependent_q"] += 1
            continue

        q_text = html_to_text(q["body_html"])
        a_text = html_to_text(best["body_html"])
        if len(a_text) < 120:
            stats["dropped_short_answer"] += 1
            continue
        if len(q_text) > args.max_q_chars or len(a_text) > args.max_a_chars:
            stats["dropped_too_long"] += 1
            continue

        full_q = f"{q['title']}\n\n{q_text}".strip()
        if holdout.content_leaks({"question": full_q, "prompt": full_q}, hidx):
            stats["dropped_holdout_leak"] += 1
            continue

        # Optional runner-up high-score answer for extra practitioner nuance
        runner_up = None
        for cand in ans_list[1:]:
            if cand["id"] != best["id"] and cand["score"] >= 5 and not IMG_TAG_RE.search(cand["body_html"]):
                txt = html_to_text(cand["body_html"])
                if 150 <= len(txt) <= 3000:
                    runner_up = {"answer_id": cand["id"], "score": cand["score"], "text": txt}
                    break

        row = {
            "id": f"ham-se-{qid}",
            "source": "ham.stackexchange.com",
            "license": "CC-BY-SA-4.0",
            "source_url": f"https://ham.stackexchange.com/q/{qid}",
            "question_id": qid,
            "answer_id": best["id"],
            "is_accepted": best["id"] == q["accepted_id"],
            "q_score": q["score"],
            "a_score": best["score"],
            "tags": q["tags"],
            "title": q["title"],
            "question_body": q_text,
            "answer_body": a_text,
            "runner_up_answer": runner_up,
        }
        kept.append(row)
        for t in q["tags"]:
            tag_counts[t] += 1

    # Rank by combined usefulness (accepted + a_score + q_score)
    kept.sort(key=lambda r: (r["a_score"] + r["q_score"] + (3 if r["is_accepted"] else 0)), reverse=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "posts_xml": str(xml_path),
        "out": str(out_path),
        "license": "CC-BY-SA-4.0",
        "kept": len(kept),
        "stats": dict(stats),
        "top_tags": tag_counts.most_common(25),
        "score_summary": {
            "a_score_ge_10": sum(1 for r in kept if r["a_score"] >= 10),
            "a_score_ge_5": sum(1 for r in kept if r["a_score"] >= 5),
            "accepted_count": sum(1 for r in kept if r["is_accepted"]),
            "has_runner_up": sum(1 for r in kept if r["runner_up_answer"]),
        },
    }
    manifest_path = out_path.with_name("ham_se_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
