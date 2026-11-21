"""Evaluate base Qwen3 8B vs a LoRA adapter on the 281-item holdout set.

Reports accuracy separately for each pool (Technician 41, General 42,
Extra 60, CRAC 138) on the same items and the same decoding settings.
CRAC items are Chinese; this trial trains on English only — that note
is always included in the output. An overall score may be shown in
addition, never alone.

This file imports no torch at module level so unit tests can feed a
fake ``generate`` function.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
from holdout import (  # noqa: E402
    ROOT,
    load_holdout,
    parse_ncvec_source_text,
)

POOL_ORDER = ("ncvec-technician", "ncvec-general", "ncvec-extra", "crac-2025")
POOL_LABELS = {
    "ncvec-technician": "Technician",
    "ncvec-general": "General",
    "ncvec-extra": "Extra",
    "crac-2025": "CRAC",
}
EXPECTED_N = {
    "ncvec-technician": 41,
    "ncvec-general": 42,
    "ncvec-extra": 60,
    "crac-2025": 138,
}
# Identical for base and adapter.
DECODING = {
    "max_new_tokens": 256,
    "temperature": 0.0,
    "do_sample": False,
    "enable_thinking": False,
}
NOTE_ZH = "CRAC 为中文题库，本次 LoRA 试训的语料只有英文；中文准确率只作对照，不能解释为中文训练效果。"
NOTE_EN = "CRAC items are Chinese, and this LoRA trial trains on English only. CRAC accuracy is a transfer check, not a Chinese-training result."


def gold_letter(text: str) -> str:
    """Normalize an official or model answer to a choice key (A, B, AC, …)."""
    t = (text or "").strip()
    # Single letter plus prose: "C. Advancing skills..."
    m = re.match(r"^([A-Da-d])(?:[\.、\)]\s+|\s+)", t)
    if m and not re.match(r"^[A-Da-d]{2,4}(?:[\.、\)]|\s|$)", t):
        return m.group(1).upper()
    if re.fullmatch(r"[A-Da-d]{1,4}", t):
        return t.upper()
    m = re.match(r"^([A-Da-d]{1,4})(?:[\.、\)]|\s|$)", t)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?<![A-Za-z])([A-Da-d]{1,4})(?![A-Za-z])", t)
    return m.group(1).upper() if m else ""


def pred_letter(text: str) -> str:
    return gold_letter(text)


def parse_crac_eval(raw_path: Path) -> dict[str, tuple[str, list[str], str]]:
    """source_id -> (stem, choices, official key from [T]). Stems stay in memory."""
    items: dict[str, tuple[str, list[str], str]] = {}
    source_id = stem = key = ""
    choices: list[str] = []
    mode = None

    def flush() -> None:
        nonlocal source_id, stem, choices, key, mode
        if source_id:
            items[source_id] = (stem.strip(), [c for c in choices if c], key.strip().upper())
        source_id, stem, choices, key, mode = "", "", [], "", None

    path = Path(raw_path)
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[I]"):
            if source_id:
                flush()
            source_id = line[3:].strip()
            stem, choices, key, mode = "", [], "", None
        elif line.startswith("[Q]"):
            mode = "stem"
            stem = line[3:].strip()
        elif line.startswith("[T]"):
            key = line[3:].strip()
            mode = None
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


def load_eval_items(root: Path = ROOT, crac_raw: Path | None = None) -> tuple[list[dict], list[str]]:
    """Build the 281 holdout items (question + gold). Warnings if CRAC raw is missing."""
    spec = load_holdout(Path(root) / "data/eval/holdout_v1.json")
    warnings: list[str] = []
    seeds = {s["id"]: s for s in holdout.load_jsonl(Path(root) / "data/seeds/fcc_part97.jsonl")}
    items: list[dict] = []
    for pool_name in POOL_ORDER:
        pool = spec["pools"][pool_name]
        if pool_name.startswith("ncvec-"):
            for hid, src in zip(pool["ids"], pool["source_ids"]):
                seed = seeds.get(hid)
                if not seed:
                    warnings.append(f"missing seed {hid}")
                    continue
                stem, choices = parse_ncvec_source_text(str(seed.get("source_text") or ""))
                items.append({
                    "id": hid, "source_id": src, "pool": pool_name, "lang": "en",
                    "question": stem, "choices": choices,
                    "gold": gold_letter(str(seed.get("gold_answer") or "")),
                })
        else:
            raw_path = Path(crac_raw) if crac_raw is not None else (Path(root) / "data/raw/crac-all.txt")
            if not raw_path.exists():
                warnings.append("CRAC 题干未加载 / CRAC stems not loaded: " + str(raw_path))
                continue
            crac = parse_crac_eval(raw_path)
            for hid, src in zip(pool["ids"], pool["source_ids"]):
                stem, choices, key = crac.get(src, ("", [], ""))
                items.append({
                    "id": hid, "source_id": src, "pool": pool_name, "lang": "zh",
                    "question": stem, "choices": choices, "gold": gold_letter(key),
                })
    return items, warnings


def score_predictions(items: list[dict], base_preds: dict[str, str], adapter_preds: dict[str, str]) -> dict:
    """Per-pool accuracy for the identical item set. Overall is additional only."""
    by_pool: dict[str, list[dict]] = {p: [] for p in POOL_ORDER}
    for it in items:
        by_pool.setdefault(it["pool"], []).append(it)

    def acc(subset: list[dict], preds: dict[str, str]) -> dict:
        graded = [it for it in subset if it.get("gold")]
        correct = sum(1 for it in graded if pred_letter(preds.get(it["id"]) or "") == it["gold"])
        n = len(graded)
        skipped = len(subset) - n
        return {
            "n": len(subset), "n_graded": n, "n_skipped_no_gold": skipped,
            "correct": correct, "accuracy": (correct / n) if n else None,
        }

    pools = {}
    for name in POOL_ORDER:
        subset = by_pool.get(name) or []
        pools[name] = {
            "label": POOL_LABELS[name],
            "expected_n": EXPECTED_N[name],
            "base": acc(subset, base_preds),
            "adapter": acc(subset, adapter_preds),
        }
    return {
        "note_zh": NOTE_ZH,
        "note_en": NOTE_EN,
        "decoding": dict(DECODING),
        "n_items": len(items),
        "pools": pools,
        "overall": {"base": acc(items, base_preds), "adapter": acc(items, adapter_preds)},
    }


def format_report(result: dict) -> str:
    def fmt(block: dict) -> str:
        acc = block["accuracy"]
        return "—" if acc is None else f"{acc:.3f}"

    lines = [
        "# LoRA holdout eval: base vs adapter (per pool)",
        "",
        result["note_zh"],
        result["note_en"],
        "",
        f"Items: {result['n_items']}. Decoding: {json.dumps(result['decoding'])}.",
        "",
        "| Pool | n | Base correct | Base acc | Adapter correct | Adapter acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in POOL_ORDER:
        p = result["pools"][name]
        b, a = p["base"], p["adapter"]
        lines.append(
            f"| {p['label']} | {b['n']} | {b['correct']}/{b['n_graded']} | {fmt(b)} | "
            f"{a['correct']}/{a['n_graded']} | {fmt(a)} |"
        )
    ob, oa = result["overall"]["base"], result["overall"]["adapter"]
    lines += [
        f"| Overall (additional) | {ob['n']} | {ob['correct']}/{ob['n_graded']} | {fmt(ob)} | "
        f"{oa['correct']}/{oa['n_graded']} | {fmt(oa)} |",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Base vs adapter holdout eval (per pool)")
    parser.add_argument("--base-preds", help="JSON {id: text} for the base model")
    parser.add_argument("--adapter-preds", help="JSON {id: text} for the adapter")
    parser.add_argument("--out", default="reports/lora_holdout_eval.json")
    parser.add_argument("--crac-raw", default="")
    args = parser.parse_args(argv)
    crac = Path(args.crac_raw) if args.crac_raw else None
    items, warnings = load_eval_items(ROOT, crac_raw=crac)
    base = json.loads(Path(args.base_preds).read_text()) if args.base_preds else {}
    adapter = json.loads(Path(args.adapter_preds).read_text()) if args.adapter_preds else {}
    result = score_predictions(items, base, adapter)
    result["warnings"] = warnings
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_report(result))
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
