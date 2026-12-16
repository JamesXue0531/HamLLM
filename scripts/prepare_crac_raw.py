#!/usr/bin/env python3
"""Download and extract the official CRAC 2025 question pool into data/raw/crac-all.txt.

Official sources (PLAN.md §14):
- ZIP (A/B/C + 总题库): https://www.crac.org.cn/userfiles/file/20250809/20250809124154_2851.zip
- Combined PDF fallback: https://www.crac.org.cn/userfiles/file/20250809/20250809124208_0376.pdf

All files under data/raw/ stay gitignored; official CRAC stems and choices are
never committed to git. This script verifies the extracted crac-all.txt against
the committed 1,375-item inventory (data/eval/crac2025_pool_ids.json) and the
281-item holdout evaluation loader.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
import lora_eval  # noqa: E402

ROOT = holdout.ROOT
RAW_DIR = ROOT / "data" / "raw"
CRAC_ZIP_URL = "https://www.crac.org.cn/userfiles/file/20250809/20250809124154_2851.zip"
CRAC_PDF_URL = "https://www.crac.org.cn/userfiles/file/20250809/20250809124208_0376.pdf"

PDF_TO_TXT = {
    "总题库.pdf": "crac-all.txt",
    "A类题库.pdf": "crac-a.txt",
    "B类题库.pdf": "crac-b.txt",
    "C类题库.pdf": "crac-c.txt",
}

TAG_LINE_RE = re.compile(r"^\[[A-Z]\]")
CJK_END_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]$")
CJK_START_RE = re.compile(r"^[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


def _join_continuation(prev: str, cont: str) -> str:
    """Join wrapped PDF continuation lines without inserting spaces inside CJK words."""
    cont = cont.strip()
    if not cont:
        return prev
    if not prev:
        return cont
    if CJK_END_RE.search(prev) or CJK_START_RE.search(cont):
        return prev + cont
    return prev + " " + cont


def pdf_to_crac_text(pdf_path: Path) -> str:
    """Extract clean CRAC tagged lines ([J]/[P]/[I]/[Q]/[T]/[A]..[D]) from an official PDF."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit("pypdf is required to extract CRAC PDFs: pip install pypdf") from exc

    reader = PdfReader(str(pdf_path))
    raw_lines: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        lines = [ln.strip() for ln in (page.extract_text() or "").splitlines() if ln.strip()]
        if lines and lines[0] == str(page_num):
            lines = lines[1:]
        elif lines and lines[-1] == str(page_num):
            lines = lines[:-1]
        raw_lines.extend(lines)

    merged: list[str] = []
    for ln in raw_lines:
        # Official CRAC 2025 PDF typo on MC1-1009 (p.244): "A]57.7 伏" missing "[".
        ln = re.sub(r"^([A-D])\]", r"[\1]", ln)
        if TAG_LINE_RE.match(ln) or not merged:
            merged.append(ln)
        else:
            merged[-1] = _join_continuation(merged[-1], ln)
    return "\n".join(merged) + "\n"


def _decode_zip_name(filename: str) -> str:
    try:
        return filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return filename.encode("cp437").decode("gbk")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return filename


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 HamLLM-Corpus-Prep/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def ensure_pdfs(raw_dir: Path, force_download: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    combined_pdf = raw_dir / "总题库.pdf"
    zip_path = raw_dir / "crac2025.zip"

    if (not combined_pdf.exists() or force_download) and not zip_path.exists():
        try:
            download_file(CRAC_ZIP_URL, zip_path)
        except Exception:
            download_file(CRAC_PDF_URL, combined_pdf)

    if zip_path.exists() and (not combined_pdf.exists() or force_download):
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.startswith("__MACOSX"):
                    continue
                name = Path(_decode_zip_name(info.filename)).name
                if name.endswith(".pdf"):
                    (raw_dir / name).write_bytes(zf.read(info.filename))

    if not combined_pdf.exists():
        raise FileNotFoundError(f"Missing {combined_pdf} after download/extract")
    return combined_pdf


def verify_crac_raw(crac_txt: Path, root: Path = ROOT) -> dict:
    extracted = holdout.extract_crac_ids_from_raw(crac_txt)
    committed = json.loads((root / "data/eval/crac2025_pool_ids.json").read_text(encoding="utf-8"))["items"]
    if extracted != committed:
        raise RuntimeError(
            f"Extracted CRAC inventory ({len(extracted)} items) does not match committed "
            f"crac2025_pool_ids.json ({len(committed)} items)"
        )
    items = lora_eval.load_eval_items(root, crac_raw=crac_txt)
    crac_items = [it for it in items if it["pool"] == "crac-2025"]
    official_a = sum(1 for it in crac_items if it["gold_official"] == "A")
    if len(items) != 281 or len(crac_items) != 138 or official_a != 121:
        raise RuntimeError(
            f"Unexpected holdout verification counts: total={len(items)}, "
            f"crac={len(crac_items)}, official_a={official_a}"
        )
    all_parsed = holdout.parse_crac_raw(crac_txt)
    short_choices = [sid for sid, (_, ch) in all_parsed.items() if len(ch) < 4]
    if len(all_parsed) != 1375 or short_choices:
        raise RuntimeError(
            f"CRAC choice verification failed: parsed={len(all_parsed)}, <4 choices={short_choices[:5]}"
        )
    return {
        "crac_raw": str(crac_txt),
        "n_pool_unique": len(extracted),
        "n_eval_total": len(items),
        "n_eval_crac": len(crac_items),
        "crac_official_a": official_a,
    }


def prepare(raw_dir: Path = RAW_DIR, root: Path = ROOT, force: bool = False) -> dict:
    crac_all = raw_dir / "crac-all.txt"
    if crac_all.exists() and not force:
        try:
            return {"reused": True, **verify_crac_raw(crac_all, root=root)}
        except Exception:
            pass  # regenerate if existing file is stale or incomplete

    ensure_pdfs(raw_dir, force_download=force)
    wrote = []
    for pdf_name, txt_name in PDF_TO_TXT.items():
        pdf_path = raw_dir / pdf_name
        if pdf_path.exists():
            out_path = raw_dir / txt_name
            out_path.write_text(pdf_to_crac_text(pdf_path), encoding="utf-8")
            wrote.append(txt_name)

    stats = verify_crac_raw(crac_all, root=root)
    return {"reused": False, "wrote": wrote, **stats}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download and prepare gitignored data/raw/crac-all.txt")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--force", action="store_true", help="re-extract even if crac-all.txt already verifies")
    args = p.parse_args(argv)
    info = prepare(Path(args.raw_dir), force=args.force)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
