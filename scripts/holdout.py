"""固定留出测试集（LoRA 评测）/ Fixed held-out evaluation set for later LoRA training.

Reviewer requirement (round 7, before training): a fixed held-out set of exam
items, with a committed random seed, must not appear in training corpus files
— neither the items themselves nor records generated from them.

  python scripts/holdout.py build    # rewrite data/eval/holdout_v1.json
  python scripts/holdout.py check    # pre-training gate; fails if empty or leaking
  python scripts/holdout.py filter --from IN.jsonl --to data/train/OUT.jsonl

filter keeps only open-book records with verified is True, and drops holdout
leaks (id and content). Never pass closed.jsonl: the 80 closed-book records
are an evaluation set. This script never calls a model API.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PATH = ROOT / "data/eval/holdout_v1.json"
CRAC_IDS_PATH = ROOT / "data/eval/crac2025_pool_ids.json"
NCVEC_SEEDS = ROOT / "data/seeds/fcc_part97.jsonl"
CRAC_RAW = ROOT / "data/raw/crac-all.txt"
TRAIN_GLOB = "data/train/**/*.jsonl"
VERSION = "holdout_v1"
RANDOM_SEED = 20261120
FRACTION = 0.10
NGRAM_N = 8
# Chinese is tokenized per character; 18 CJK tokens approximates 7-8 English words
# and prevents false-positive flags on shared regulatory phrases (review round 9 #2).
CN_NGRAM_N = 18
# Official open-book verified FCC+Part 97 records after dropping holdout items.
# 1,503 open verified minus 141 holdout-derived verified records.
EXPECTED_OPEN_TRAIN_COUNT = 1362

# Trailing mode / rewrite suffixes stripped before an id is compared.
SUFFIX_RE = re.compile(
    r"-(?:flash|v4-pro|v4pro|v4_pro|open|closed|gold|para|paraphrase|rewrite|rev|p\d+)$",
    re.I,
)
# Field names that carry a record's lineage (seed, parent, …), including lists.
ID_FIELD_RE = re.compile(r"(id|ids)$", re.I)
CONTENT_FIELDS = ("question", "stem", "prompt", "source_text", "choices", "options", "answers")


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
        "training_rule_zh": "只导出开卷且 verified 为 True 的记录；闭卷评测集不得进入训练。",
        "training_rule_en": "Export only open-book records with verified is True; never train on the closed-book eval set.",
        "expected_open_train_count": EXPECTED_OPEN_TRAIN_COUNT,
        "pools": out_pools,
        "ids": [r["id"] for r in all_chosen],
        "source_ids": sorted({r["source_id"] for r in all_chosen}),
    }


def load_holdout(path: Path = HOLDOUT_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_id(value: object) -> str:
    """Casefold and strip trailing mode/rewrite suffixes (-para, -pN, -flash-open, …)."""
    s = str(value or "").strip().casefold()
    if not s:
        return ""
    for _ in range(8):
        nxt = SUFFIX_RE.sub("", s)
        if nxt == s:
            break
        s = nxt
    return s


def holdout_keys(spec: dict | None = None) -> set[str]:
    spec = spec or load_holdout()
    raw: set[str] = set(spec.get("ids") or [])
    raw.update(spec.get("source_ids") or [])
    for pool in (spec.get("pools") or {}).values():
        raw.update(pool.get("ids") or [])
        raw.update(pool.get("source_ids") or [])
    return {normalize_id(k) for k in raw if k}


def lineage_values(obj: object, in_id_field: bool = False) -> set[str]:
    """Collect values from every field whose name ends in id/ids, including nested dicts and lists."""
    found: set[str] = set()
    if obj is None:
        return found
    if isinstance(obj, dict):
        for key, val in obj.items():
            name = str(key)
            is_id = bool(ID_FIELD_RE.search(name))
            found |= lineage_values(val, in_id_field=is_id)
        return found
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            found |= lineage_values(item, in_id_field=in_id_field)
        return found
    if in_id_field:
        s = str(obj).strip()
        if s:
            found.add(s)
    return found


def record_identities(rec: dict) -> set[str]:
    keys: set[str] = set()
    for raw in lineage_values(rec):
        keys.add(raw)
        keys.add(normalize_id(raw))
    return {k for k in keys if k}


def _hyphen_chunks(norm: str) -> set[str]:
    """All hyphen-delimited slices of a normalised id (equivalent to (^|-)<key>(-|$))."""
    parts = [p for p in norm.split("-") if p]
    chunks: set[str] = set()
    for i in range(len(parts)):
        acc = parts[i]
        chunks.add(acc)
        for j in range(i + 1, len(parts)):
            acc = acc + "-" + parts[j]
            chunks.add(acc)
    return chunks


def leak_keys(rec: dict, keys: set[str]) -> set[str]:
    """Return the holdout keys (already normalised) that this record's lineage matches."""
    found: set[str] = set()
    # Match a holdout source_id or canonical id as a hyphen-delimited token anywhere.
    # Case-insensitive: both sides are casefolded in normalize_id / holdout_keys.
    for ident in record_identities(rec):
        norm = normalize_id(ident) or ident.casefold()
        if not norm:
            continue
        if norm in keys:
            found.add(norm)
            continue
        found.update(chunk for chunk in _hyphen_chunks(norm) if chunk in keys)
    return found


def has_lineage(rec: dict) -> bool:
    return bool(lineage_values(rec))


def is_closed_record(rec: dict) -> bool:
    mode = str(rec.get("mode") or "").strip().casefold()
    if mode == "closed":
        return True
    for ident in list(lineage_values(rec)) + [str(rec.get("id") or "")]:
        if re.search(r"(^|-)closed($|-)", ident.casefold()):
            return True
    return False


def is_verified(rec: dict) -> bool:
    return rec.get("verified") is True


# ---------------------------------------------------------------------------
# Content-level check: normalised official stems / choices vs training questions
# ---------------------------------------------------------------------------

def normalize_text(text: object) -> str:
    s = str(text or "").casefold().replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^\w\u4e00-\u9fff+./-]+", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(text: object) -> list[str]:
    tokens: list[str] = []
    for tok in normalize_text(text).split():
        for part in re.findall(r"[\u4e00-\u9fff]|[^\u4e00-\u9fff]+", tok):
            part = part.strip()
            if part:
                tokens.append(part)
    return tokens


def _is_cjk_heavy(tokens: list[str]) -> bool:
    if not tokens:
        return False
    cjk = sum(1 for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff")
    return cjk / len(tokens) >= 0.4


def ngram_size(tokens: list[str]) -> int:
    return CN_NGRAM_N if _is_cjk_heavy(tokens) else NGRAM_N


def ngrams(tokens: list[str], n: int | None = None) -> set[tuple[str, ...]]:
    k = ngram_size(tokens) if n is None else n
    if len(tokens) < k:
        return set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def parse_ncvec_source_text(text: str) -> tuple[str, list[str]]:
    stem_parts: list[str] = []
    choices: list[str] = []
    mode = None
    for line in (text or "").splitlines():
        if line.startswith("Q:"):
            mode = "stem"
            stem_parts = [line[2:].strip()]
        elif re.match(r"^[A-Da-d]\.\s", line):
            mode = "choice"
            choices.append(re.sub(r"^[A-Da-d]\.\s*", "", line).strip())
        elif line.startswith("Correct choice") or line.startswith("Official"):
            mode = None
        elif mode == "stem":
            stem_parts.append(line.strip())
        elif mode == "choice" and choices:
            choices[-1] = (choices[-1] + " " + line.strip()).strip()
    return " ".join(p for p in stem_parts if p), [c for c in choices if c]


def parse_crac_raw(raw_path: Path) -> dict[str, tuple[str, list[str]]]:
    """Map source_id -> (stem, choices). Official stems stay in memory; not written out."""
    items: dict[str, tuple[str, list[str]]] = {}
    source_id = ""
    stem = ""
    choices: list[str] = []
    mode = None

    def flush() -> None:
        nonlocal source_id, stem, choices, mode
        if source_id:
            items[source_id] = (stem.strip(), [c for c in choices if c])
        source_id, stem, choices, mode = "", "", [], None

    if not raw_path.exists():
        return items
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[I]"):
            if source_id:
                flush()
            source_id = line[3:].strip()
            stem, choices, mode = "", [], None
        elif line.startswith("[Q]"):
            mode = "stem"
            stem = line[3:].strip()
        elif re.match(r"^\[[A-Da-d]\]", line):
            mode = "choice"
            choices.append(re.sub(r"^\[[A-Da-d]\]", "", line).strip())
        elif line.startswith("[") and re.match(r"^\[[A-Z]\]", line):
            mode = None
        elif mode == "stem":
            stem = (stem + " " + line.strip()).strip()
        elif mode == "choice" and choices:
            choices[-1] = (choices[-1] + " " + line.strip()).strip()
    if source_id:
        flush()
    return items


def _add_text_to_index(index: "ContentIndex", text: str, label: str) -> None:
    norm = normalize_text(text)
    if not norm:
        return
    index.exact[norm].append(label)
    for gram in ngrams(tokenize(text)):
        index.grams[gram].append(label)


@dataclass
class ContentIndex:
    exact: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    grams: dict[tuple[str, ...], list[str]] = field(default_factory=lambda: defaultdict(list))
    warnings: list[str] = field(default_factory=list)
    n_stems: int = 0
    crac_ran: bool = False


def build_content_index(spec: dict | None = None, crac_raw: Path | None = None) -> ContentIndex:
    spec = spec or load_holdout()
    index = ContentIndex()
    hold_source = {str(s) for s in (spec.get("source_ids") or [])}
    hold_ids = {str(s) for s in (spec.get("ids") or [])}
    # NCVEC official stems from committed seeds (public-domain pool text).
    for seed in load_jsonl(NCVEC_SEEDS):
        if seed.get("type") != "exam":
            continue
        sid = str(seed.get("source_id") or "")
        if sid not in hold_source and str(seed.get("id") or "") not in hold_ids:
            continue
        stem, choices = parse_ncvec_source_text(str(seed.get("source_text") or ""))
        label = str(seed.get("id") or sid)
        if stem:
            _add_text_to_index(index, stem, label)
            index.n_stems += 1
        for choice in choices:
            _add_text_to_index(index, choice, label + ":" + choice[:20])
        if stem and choices:
            _add_text_to_index(index, " ".join([stem] + choices), label + ":all")
    # CRAC official stems live only in the gitignored raw file.
    raw_path = Path(crac_raw) if crac_raw is not None else CRAC_RAW
    if raw_path.exists():
        crac = parse_crac_raw(raw_path)
        index.crac_ran = True
        for sid in sorted(hold_source):
            if sid not in crac:
                continue
            stem, choices = crac[sid]
            label = "cn-crac-" + sid
            if stem:
                _add_text_to_index(index, stem, label)
                index.n_stems += 1
            if stem and choices:
                _add_text_to_index(index, " ".join([stem] + choices), label + ":all")
    else:
        index.warnings.append(
            "CRAC 内容查重未运行 / CRAC content check not run "
            f"({raw_path} absent; official stems are gitignored under data/raw/)"
        )
    return index


def record_content_texts(rec: dict) -> list[str]:
    """Question / stem / choice text only — not the generated answer or explanation."""
    texts: list[str] = []

    def take(val: object) -> None:
        if val is None:
            return
        if isinstance(val, dict):
            for v in val.values():
                take(v)
            return
        if isinstance(val, (list, tuple)):
            for v in val:
                take(v)
            return
        s = str(val).strip()
        if s:
            texts.append(s)

    for field in CONTENT_FIELDS:
        if field in rec:
            take(rec.get(field))
    return texts


def content_leaks(rec: dict, index: ContentIndex) -> list[dict]:
    hits: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for text in record_content_texts(rec):
        norm = normalize_text(text)
        if norm and norm in index.exact:
            key = ("content_exact", norm)
            if key not in seen:
                seen.add(key)
                hits.append({"reason": "content_exact", "matched": list(dict.fromkeys(index.exact[norm]))[:5]})
        for gram in ngrams(tokenize(text)):
            if gram in index.grams:
                key = ("content_ngram", gram)
                if key not in seen:
                    seen.add(key)
                    hits.append({
                        "reason": "content_ngram",
                        "matched": list(dict.fromkeys(index.grams[gram]))[:5],
                        "ngram": " ".join(gram),
                    })
                break
    return hits


# ---------------------------------------------------------------------------
# Filter and the pre-training check
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    files: list[str] = field(default_factory=list)
    n_records: int = 0
    issues: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    empty: bool = False

    @property
    def ok(self) -> bool:
        return (not self.empty) and (not self.issues)


def iter_training_files(root: Path = ROOT) -> list[Path]:
    files = sorted(root.glob(TRAIN_GLOB))
    return [p for p in files if p.is_file() and p.suffix == ".jsonl"]


def record_issues(rec: dict, keys: set[str], index: ContentIndex | None, line: int, path: Path) -> list[dict]:
    issues: list[dict] = []
    rec_id = rec.get("id")
    if is_closed_record(rec):
        issues.append({"file": str(path), "line": line, "id": rec_id, "reason": "closed", "matched": []})
    if not is_verified(rec):
        issues.append({"file": str(path), "line": line, "id": rec_id, "reason": "unverified", "matched": []})
    if not has_lineage(rec):
        issues.append({"file": str(path), "line": line, "id": rec_id, "reason": "no_lineage", "matched": []})
    hit = leak_keys(rec, keys)
    if hit:
        issues.append({"file": str(path), "line": line, "id": rec_id, "reason": "holdout_id", "matched": sorted(hit)})
    if index is not None:
        for leak in content_leaks(rec, index):
            issues.append({"file": str(path), "line": line, "id": rec_id, **leak})
    return issues


def check_file(path: Path, keys: set[str], index: ContentIndex | None = None) -> list[dict]:
    issues: list[dict] = []
    for i, rec in enumerate(load_jsonl(path), start=1):
        issues.extend(record_issues(rec, keys, index, i, path))
    return issues


def run_check(root: Path = ROOT, spec: dict | None = None, crac_raw: Path | None = None) -> CheckResult:
    """Pre-training gate. Fails when there are no training files or no records."""
    spec = spec or load_holdout()
    keys = holdout_keys(spec)
    index = build_content_index(spec, crac_raw=crac_raw)
    files = iter_training_files(root)
    result = CheckResult(files=[str(p) for p in files], warnings=list(index.warnings))
    if not files:
        result.empty = True
        result.warnings.append("没有训练文件 / no training files under data/train/")
        return result
    for path in files:
        rows = load_jsonl(path)
        result.n_records += len(rows)
        for i, rec in enumerate(rows, start=1):
            result.issues.extend(record_issues(rec, keys, index, i, path))
    if result.n_records == 0:
        result.empty = True
        result.warnings.append("训练文件是空的 / training files contain 0 records")
    return result


def check_training(root: Path = ROOT, spec: dict | None = None, crac_raw: Path | None = None) -> list[dict]:
    """Compatibility wrapper: issue list only (does not treat an empty dir as an issue row)."""
    return run_check(root, spec, crac_raw=crac_raw).issues


def filter_records(
    records: list[dict],
    keys: set[str] | None = None,
    index: ContentIndex | None = None,
    spec: dict | None = None,
) -> tuple[list[dict], int]:
    """Keep only open-book, verified records that do not leak holdout ids or content."""
    keys = keys if keys is not None else holdout_keys(spec)
    if index is None:
        index = build_content_index(spec)
    kept, dropped = [], 0
    for rec in records:
        if is_closed_record(rec) or not is_verified(rec) or leak_keys(rec, keys) or content_leaks(rec, index):
            dropped += 1
        else:
            kept.append(rec)
    return kept, dropped


def extract_crac_ids_from_raw(raw_path: Path) -> list[dict]:
    """IDs and section numbers only; never stores stems or choices."""
    items = []
    section = ""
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
    parser.add_argument("--raw", help="gitignored CRAC 总题库 text (write-crac-ids / content check)")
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
        raw = Path(args.raw) if args.raw else None
        result = run_check(crac_raw=raw)
        payload = {
            "ok": result.ok,
            "empty": result.empty,
            "training_files": result.files,
            "n_records": result.n_records,
            "issues": len(result.issues),
            "examples": result.issues[:20],
            "warnings": result.warnings,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if result.ok else 1

    if not args.src or not args.dst:
        print("filter requires --from and --to", file=sys.stderr)
        return 2
    keys = holdout_keys()
    index = build_content_index()
    kept: list[dict] = []
    dropped = 0
    skipped_closed = 0
    for src in args.src:
        path = Path(src)
        if path.name == "closed.jsonl" or "closed.jsonl" in path.parts:
            print(f"skipping closed-book eval file (not for training): {path}", file=sys.stderr)
            skipped_closed += 1
            continue
        recs, n_drop = filter_records(load_jsonl(path), keys, index=index)
        kept.extend(recs)
        dropped += n_drop
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({
        "wrote": str(dst),
        "kept": len(kept),
        "dropped": dropped,
        "skipped_closed_files": skipped_closed,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
