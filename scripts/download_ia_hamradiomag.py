#!/usr/bin/env python3
"""
Polite, resumable, MD5-verified downloader for Internet Archive item `hamradiomag`
(Ham Radio Magazine 1968-1990, 269 PDF issues).

Uses Archive.org's official Metadata API (`https://archive.org/metadata/<id>`)
and direct download URLs (`https://archive.org/download/<id>/<file>`).

Usage:
    python scripts/download_ia_hamradiomag.py
    python scripts/download_ia_hamradiomag.py --workers 4 --dest data/raw/ham_radio_magazine
    python scripts/download_ia_hamradiomag.py --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

ITEM_ID = "hamradiomag"
METADATA_URL = f"https://archive.org/metadata/{ITEM_ID}"
DOWNLOAD_BASE = f"https://archive.org/download/{ITEM_ID}/"
USER_AGENT = "HamLLM-CorpusCollector/1.0 (https://archive.org/details/hamradiomag; polite-downloader)"

CHUNK_SIZE = 256 * 1024  # 256 KiB


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def has_pdf_header(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            head = f.read(16)
        return b"%PDF-" in head
    except OSError:
        return False


def verify_file(path: Path, expected_size: int | None, expected_md5: str | None, check_pdf: bool) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        return False, f"size mismatch ({actual_size} != {expected_size})"
    if check_pdf and not has_pdf_header(path):
        return False, "invalid PDF header"
    if expected_md5:
        actual_md5 = compute_md5(path)
        if actual_md5.lower() != expected_md5.lower():
            return False, f"md5 mismatch ({actual_md5} != {expected_md5})"
    return True, "ok"


def fetch_metadata(dest_dir: Path, refresh: bool = False) -> dict[str, Any]:
    cache_path = dest_dir / "_metadata.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(METADATA_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def rel_target_path(ia_name: str) -> Path:
    # Strip leading "ham_radio_magazine/" so files live directly under dest_dir/Ham Radio Magazine YYYY/...
    parts = [p for p in ia_name.split("/") if p]
    if parts and parts[0].lower() == "ham_radio_magazine":
        parts = parts[1:]
    # Guard against Windows-invalid characters just in case
    safe_parts = [p.translate(str.maketrans('<>:"|?*', "_______")).strip() for p in parts]
    return Path(*safe_parts)


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def download_one(
    file_info: dict[str, Any],
    dest_dir: Path,
    max_retries: int,
    timeout: int,
    session_local: threading.local,
) -> dict[str, Any]:
    ia_name: str = file_info["name"]
    expected_size = int(file_info["size"]) if file_info.get("size") is not None else None
    expected_md5: str | None = file_info.get("md5")
    is_pdf = ia_name.lower().endswith(".pdf")

    target = dest_dir / rel_target_path(ia_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")

    # Quick skip check if already downloaded and valid
    if target.exists():
        ok, reason = verify_file(target, expected_size, expected_md5, is_pdf)
        if ok:
            return {
                "name": ia_name,
                "path": str(target),
                "status": "skipped",
                "bytes": target.stat().st_size,
            }
        # Corrupted existing file -> remove and re-download
        target.unlink(missing_ok=True)

    url = DOWNLOAD_BASE + urllib.parse.quote(ia_name, safe="/")
    if not hasattr(session_local, "session"):
        session_local.session = make_session()
    session: requests.Session = session_local.session

    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            if expected_size is not None and existing_bytes > expected_size:
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            headers: dict[str, str] = {}
            mode = "wb"
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
                mode = "ab"

            with session.get(url, headers=headers, stream=True, timeout=(30, timeout), allow_redirects=True) as resp:
                if resp.status_code == 416:
                    # Range not satisfiable -> check if already complete or restart
                    if expected_size is not None and existing_bytes == expected_size:
                        pass
                    else:
                        part_path.unlink(missing_ok=True)
                        continue
                elif resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(90.0, (2 ** attempt) + random.uniform(0.5, 3.0))
                    last_error = f"HTTP {resp.status_code}"
                    time.sleep(wait_s)
                    continue
                elif resp.status_code not in (200, 206):
                    resp.raise_for_status()
                else:
                    if resp.status_code == 200 and existing_bytes > 0:
                        # Server ignored Range header; start fresh
                        mode = "wb"
                        existing_bytes = 0

                    with part_path.open(mode) as out:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                out.write(chunk)

            ok, reason = verify_file(part_path, expected_size, expected_md5, is_pdf)
            if ok:
                os.replace(part_path, target)
                return {
                    "name": ia_name,
                    "path": str(target),
                    "status": "downloaded",
                    "bytes": target.stat().st_size,
                    "attempts": attempt,
                }
            else:
                last_error = f"verification failed: {reason}"
                # If size exceeded or checksum wrong, delete .part and retry cleanly
                if "md5 mismatch" in reason or "invalid PDF" in reason or (expected_size and part_path.exists() and part_path.stat().st_size >= expected_size):
                    part_path.unlink(missing_ok=True)
                time.sleep(min(30.0, 2.0 * attempt + random.uniform(0.5, 2.0)))

        except (requests.RequestException, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            wait_s = min(60.0, (2 ** attempt) + random.uniform(0.5, 2.5))
            time.sleep(wait_s)

    return {
        "name": ia_name,
        "path": str(target),
        "status": "failed",
        "error": last_error,
        "bytes": part_path.stat().st_size if part_path.exists() else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download all Ham Radio Magazine PDFs from Internet Archive.")
    parser.add_argument("--dest", type=Path, default=Path("data/raw/ham_radio_magazine"), help="Destination directory")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download workers (default: 4)")
    parser.add_argument("--max-retries", type=int, default=8, help="Max retries per file (default: 8)")
    parser.add_argument("--timeout", type=int, default=90, help="Per-chunk read timeout in seconds (default: 90)")
    parser.add_argument("--include-txt", action="store_true", help="Also download _djvu.txt OCR files")
    parser.add_argument("--refresh-metadata", action="store_true", help="Force re-fetch of IA metadata")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing downloaded files")
    args = parser.parse_args()

    dest_dir: Path = args.dest.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Fetching metadata for archive.org/details/{ITEM_ID} ...", flush=True)
    meta = fetch_metadata(dest_dir, refresh=args.refresh_metadata)
    files = meta.get("files", [])

    targets = [
        f for f in files
        if f.get("name", "").lower().endswith(".pdf")
        or (args.include_txt and f.get("name", "").lower().endswith("_djvu.txt"))
    ]
    targets.sort(key=lambda f: f["name"])

    total_count = len(targets)
    total_bytes = sum(int(f.get("size", 0)) for f in targets)
    print(f"[INFO] Found {total_count} target files, total size {total_bytes / (1024**3):.2f} GiB", flush=True)
    print(f"[INFO] Destination: {dest_dir}", flush=True)

    if args.verify_only:
        ok_count = 0
        bad: list[tuple[str, str]] = []
        for idx, f in enumerate(targets, 1):
            p = dest_dir / rel_target_path(f["name"])
            ok, reason = verify_file(
                p,
                int(f["size"]) if f.get("size") is not None else None,
                f.get("md5"),
                f["name"].lower().endswith(".pdf"),
            )
            if ok:
                ok_count += 1
            else:
                bad.append((f["name"], reason))
            if idx % 50 == 0 or idx == total_count:
                print(f"[VERIFY] {idx}/{total_count} checked (ok={ok_count}, bad={len(bad)})", flush=True)
        print(f"[RESULT] Verified {ok_count}/{total_count} files OK. Bad/missing: {len(bad)}", flush=True)
        for name, reason in bad[:20]:
            print(f"  - {name}: {reason}", flush=True)
        return 0 if not bad else 1

    status_path = dest_dir / "_download_status.json"
    start_time = time.time()
    downloaded_count = 0
    skipped_count = 0
    failed_items: list[dict[str, Any]] = []
    bytes_done = 0
    bytes_newly_downloaded = 0
    lock = threading.Lock()
    session_local = threading.local()

    def write_status(finished: bool = False) -> None:
        elapsed = max(0.001, time.time() - start_time)
        speed_mb_s = (bytes_newly_downloaded / (1024 * 1024)) / elapsed
        payload = {
            "item_id": ITEM_ID,
            "dest_dir": str(dest_dir),
            "finished": finished,
            "total_files": total_count,
            "total_bytes": total_bytes,
            "completed_files": downloaded_count + skipped_count,
            "downloaded_files": downloaded_count,
            "skipped_files": skipped_count,
            "failed_files": len(failed_items),
            "bytes_done": bytes_done,
            "bytes_newly_downloaded": bytes_newly_downloaded,
            "avg_speed_mib_s": round(speed_mb_s, 3),
            "elapsed_seconds": round(elapsed, 1),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "failures": failed_items,
        }
        tmp = status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, status_path)

    write_status(finished=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(download_one, f, dest_dir, args.max_retries, args.timeout, session_local): f
            for f in targets
        }
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            with lock:
                status = res["status"]
                if status == "downloaded":
                    downloaded_count += 1
                    bytes_done += res["bytes"]
                    bytes_newly_downloaded += res["bytes"]
                elif status == "skipped":
                    skipped_count += 1
                    bytes_done += res["bytes"]
                else:
                    failed_items.append(res)

                done_total = downloaded_count + skipped_count + len(failed_items)
                elapsed = max(0.001, time.time() - start_time)
                speed_mb = (bytes_newly_downloaded / (1024 * 1024)) / elapsed
                pct = (bytes_done / total_bytes * 100.0) if total_bytes else 100.0
                short_name = res["name"].replace("ham_radio_magazine/", "")
                if status == "failed":
                    print(
                        f"[{done_total}/{total_count}] FAILED {short_name} -> {res.get('error')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{done_total}/{total_count}] {status.upper():10s} {short_name} "
                        f"({res['bytes'] / (1024*1024):.1f} MiB) | "
                        f"Total {bytes_done / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB ({pct:.1f}%) | "
                        f"{speed_mb:.2f} MiB/s",
                        flush=True,
                    )
                write_status(finished=False)

    write_status(finished=True)
    elapsed = time.time() - start_time
    print(
        f"\n[DONE] Completed in {elapsed:.1f}s | "
        f"downloaded={downloaded_count}, skipped={skipped_count}, failed={len(failed_items)} / {total_count}",
        flush=True,
    )
    return 0 if not failed_items else 1


if __name__ == "__main__":
    sys.exit(main())
