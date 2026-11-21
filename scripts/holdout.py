"""固定留出测试集（LoRA 评测）/ Fixed held-out evaluation set for later LoRA training.

Reviewer requirement (round 7, before training): a fixed held-out set of exam
items, with a committed random seed, must not appear in training corpus files
— neither the items themselves nor records generated from them.

  python scripts/holdout.py build    # rewrite data/eval/holdout_v1.json
  python scripts/holdout.py check    # fail if data/train/** leaks holdout items
  python scripts/holdout.py filter --from IN.jsonl --to data/train/OUT.jsonl

This script never calls a model API.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PATH = ROOT / "data/eval/holdout_v1.json"
CRAC_IDS_PATH = ROOT / "data/eval/crac2025_pool_ids.json"
NCVEC_SEEDS = ROOT / "data/seeds/fcc_part97.jsonl"
TRAIN_GLOB = "data/train/**/*.jsonl"
VERSION = "holdout_v1"
RANDOM_SEED = 20261120
FRACTION = 0.10
# Fields that may name a source exam item or a record generated from one.
ID_FIELDS = ("id", "seed_id", "source_id", "parent_id", "from_id", "from_seed")
# fcc-tech-T1A01-flash-open -> fcc-tech-T1A01; cn-cracA-MC1-0172-flash-open similarly.
GENERATED_SUFFIX = re.compile(r"-(?:flash|v4-pro|v4pro|open|closed|gold)(?:-open|-closed)?$", re.I)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ncvec_exams() -> list[dict]:
    rows = []
    for s in load_jsonl(NCVEC_SEEDS):
        if s.get("type") != "exam" or s.get("pool") not in {"technician", "general", "extra"}:
            continue
        sid = str(s.get("source_id") or "")
        rows.append({
            "id": s["id"],
            "source_id": sid,
            "pool": "ncvec-" + s["pool"],
            "stratum": sid[:3],
        })
    return rows


def crac_exams() -> list[dict]:
    inv = json.loads(CRAC_IDS_PATH.read_text(encoding="utf-8"))
    rows = []
    for it in inv["items"]:
        sid = it["source_id"]
        section = str(it.get("section") or "")
        # 2-level official section (e.g. 4.4 from 4.4.2), else the prefix MC1/MC2/...
        parts = section.split(".")
        stratum = ".".join(parts[:2]) if len(parts) >= 2 else (it.get("prefix") or sid.split("-")[0])
        rows.append({
            "id": "cn-crac-" + sid,
            "source_id": sid,
            "pool": "crac-2025",
            "stratum": stratum,
        })
    return rows


def _allocate(counts: dict[str, int], target: int) -> dict[str, int]:
    """Largest-remainder (Hamilton) allocation; ties broken by stratum name."""
    total = sum(counts.values())
    assigned = {}
    remainders = []
    left = target
    for stratum, n in sorted(counts.items()):
        if total == 0 or target == 0:
            assigned[stratum] = 0
            continue
        quota = n * target / total
        floor = min(n, int(quota))
        assigned[stratum] = floor
        left -= floor
        remainders.append((quota - floor, stratum))
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, stratum in remainders:
        if left <= 0:
            break
        if assigned[stratum] < counts[stratum]:
            assigned[stratum] += 1
            left -= 1
    return assigned


def pick_holdout(rows: list[dict], fraction: float, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    for stratum in by:
        by[stratum].sort(key=lambda r: r["id"])
        order = by[stratum][:]
        rng.shuffle(order)
        by[stratum] = order
    target = int(round(len(rows) * fraction))
    counts = {s: len(v) for s, v in by.items()}
    alloc = _allocate(counts, target)
    chosen = []
    for stratum, k in sorted(alloc.items()):
        chosen.extend(by[stratum][:k])
    chosen.sort(key=lambda r: r["id"])
    return chosen


def build_holdout(random_seed: int = RANDOM_SEED, fraction: float = FRACTION) -> dict:
    rng = random.Random(random_seed)
    pools = {
        "ncvec-technician": [r for r in ncvec_exams() if r["pool"] == "ncvec-technician"],
        "ncvec-general": [r for r in ncvec_exams() if r["pool"] == "ncvec-general"],
        "ncvec-extra": [r for r in ncvec_exams() if r["pool"] == "ncvec-extra"],
        "crac-2025": crac_exams(),
    }
    out_pools = {}
    all_chosen: list[dict] = []
    for name, rows in pools.items():
        # Independent stream per pool so adding a pool does not reshuffle the others.
        pool_rng = random.Random(f"{random_seed}:{name}")
        chosen = pick_holdout(rows, fraction, pool_rng)
        out_pools[name] = {
            "n_pool": len(rows),
            "n_holdout": len(chosen),
            "stratum": "subelement" if name.startswith("ncvec-") else "section",
            "ids": [r["id"] for r in chosen],
            "source_ids": [r["source_id"] for r in chosen],
        }
        all_chosen.extend(chosen)
    all_chosen.sort(key=lambda r: r["id"])
    return {
        "version": VERSION,
        "random_seed": random_seed,
        "fraction": fraction,
        "created": "2026-11-20",
        "timezone": "America/New_York",
        "description_zh": (
            "固定留出测试集，用于以后的 LoRA 训练评测。约每库 10%，"
            "NCVEC 按 subelement（如 T1A）分层，CRAC 2025 总题库按官方两级小节分层。"
            "训练语料和由这些题目生成的记录都不得包含下列 id / source_id。"
        ),
        "description_en": (
            "Fixed held-out set for later LoRA evaluation. About 10% of each pool, "
            "stratified by NCVEC subelement (e.g. T1A) and by the official two-level "
            "CRAC 2025 section. Training corpora must not contain these ids, their "
            "source_ids, or records generated from them."
        ),
        "training_glob": TRAIN_GLOB,
        "canonical_crac_id_prefix": "cn-crac-",
        "pools": out_pools,
        "ids": [r["id"] for r in all_chosen],
        "source_ids": sorted({r["source_id"] for r in all_chosen}),
    }


def load_holdout(path: Path = HOLDOUT_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def holdout_keys(spec: dict | None = None) -> set[str]:
    spec = spec or load_holdout()
    keys = set(spec.get("ids") or [])
    keys.update(spec.get("source_ids") or [])
    for pool in (spec.get("pools") or {}).values():
        keys.update(pool.get("ids") or [])
        keys.update(pool.get("source_ids") or [])
    return {str(k) for k in keys if k}


def _strip_generated_suffix(value: str) -> str:
    prev = value
    # Drop one or more trailing mode/model suffixes.
    for _ in range(3):
        nxt = GENERATED_SUFFIX.sub("", prev)
        if nxt == prev:
            break
        prev = nxt
    return prev


def record_identities(rec: dict) -> set[str]:
    keys: set[str] = set()

    def add(val: object) -> None:
        if val is None:
            return
        s = str(val).strip()
        if not s:
            return
        keys.add(s)
        keys.add(_strip_generated_suffix(s))

    for field in ID_FIELDS:
        add(rec.get(field))
    seed = rec.get("seed")
    if isinstance(seed, dict):
        keys |= record_identities(seed)
    return {k for k in keys if k}


def leak_keys(rec: dict, keys: set[str]) -> set[str]:
    found = set()
    idents = record_identities(rec)
    for ident in idents:
        if ident in keys:
            found.add(ident)
            continue
        # cn-cracA-MC1-0172 should match holdout id cn-crac-MC1-0172 / source MC1-0172
        for k in keys:
            if ident == k or ident.endswith("-" + k) or ident.startswith(k + "-"):
                found.add(k)
    return found


def iter_training_files(root: Path = ROOT) -> list[Path]:
    files = sorted(root.glob(TRAIN_GLOB))
    return [p for p in files if p.is_file() and p.suffix == ".jsonl"]


def check_file(path: Path, keys: set[str]) -> list[dict]:
    leaks = []
    for i, rec in enumerate(load_jsonl(path), start=1):
        hit = leak_keys(rec, keys)
        if hit:
            leaks.append({"file": str(path), "line": i, "id": rec.get("id"), "matched": sorted(hit)})
    return leaks


def check_training(root: Path = ROOT, spec: dict | None = None) -> list[dict]:
    keys = holdout_keys(spec)
    leaks: list[dict] = []
    for path in iter_training_files(root):
        leaks.extend(check_file(path, keys))
    return leaks


def filter_records(records: list[dict], keys: set[str] | None = None) -> tuple[list[dict], int]:
    keys = keys if keys is not None else holdout_keys()
    kept, dropped = [], 0
    for rec in records:
        if leak_keys(rec, keys):
            dropped += 1
        else:
            kept.append(rec)
    return kept, dropped


def extract_crac_ids_from_raw(raw_path: Path) -> list[dict]:
    """IDs and section numbers only; never stores stems or choices."""
    items = []
    section = ""
    prefix = ""
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[P]"):
            section = line[3:].strip()
        elif line.startswith("[I]"):
            source_id = line[3:].strip()
            prefix = source_id.split("-")[0] if "-" in source_id else source_id
            items.append({"source_id": source_id, "section": section, "prefix": prefix})
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check the fixed LoRA holdout set")
    parser.add_argument("cmd", choices=("build", "check", "filter", "write-crac-ids"))
    parser.add_argument("--from", dest="src", action="append", default=[], help="jsonl to filter (repeatable)")
    parser.add_argument("--to", dest="dst", help="output jsonl for filter")
    parser.add_argument("--raw", help="gitignored CRAC 总题库 text, used only by write-crac-ids")
    args = parser.parse_args(argv)

    if args.cmd == "write-crac-ids":
        raw = Path(args.raw) if args.raw else ROOT / "data/raw/crac-all.txt"
        items = extract_crac_ids_from_raw(raw)
        write_json(CRAC_IDS_PATH, {
            "pool": "crac-2025",
            "source": "CRAC 2025 总题库 unique [I] ids; official stems and choices are not stored",
            "n": len(items),
            "items": items,
        })
        print(json.dumps({"wrote": str(CRAC_IDS_PATH), "n": len(items)}))
        return 0

    if args.cmd == "build":
        spec = build_holdout()
        write_json(HOLDOUT_PATH, spec)
        summary = {k: {"n_pool": v["n_pool"], "n_holdout": v["n_holdout"]} for k, v in spec["pools"].items()}
        print(json.dumps({"wrote": str(HOLDOUT_PATH), "total": len(spec["ids"]), "pools": summary}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "check":
        leaks = check_training()
        print(json.dumps({"training_files": [str(p) for p in iter_training_files()], "leaks": len(leaks), "examples": leaks[:20]}, ensure_ascii=False, indent=2))
        return 1 if leaks else 0

    if not args.src or not args.dst:
        print("filter requires --from and --to", file=sys.stderr)
        return 2
    keys = holdout_keys()
    kept: list[dict] = []
    dropped = 0
    for src in args.src:
        recs, n_drop = filter_records(load_jsonl(Path(src)), keys)
        kept.extend(recs)
        dropped += n_drop
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"wrote": str(dst), "kept": len(kept), "dropped": dropped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
