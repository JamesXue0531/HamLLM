"""Evaluate base Qwen3 8B vs a LoRA adapter on the 281-item holdout set.

  python scripts/lora_eval.py run --adapter data/train_runs/lora_qwen3_8b/adapter \
      --start-time 2026-11-21T11:00:00+08:00
  python scripts/lora_eval.py score --base-preds B.json --adapter-preds A.json

- Prompts come from ``lora_format.mc_messages`` (the training format).
  Choice order is re-laid out deterministically (seed 20261120) and the gold
  key is remapped: within each pool single-answer golds rotate over A–D,
  multi-answer items are shuffled (CRAC lists the correct answer first in
  121/138 items). Base and adapter see the identical prompts.
- Generation is part of this script: ``DECODING`` is what is passed to
  ``model.generate`` for both runs (greedy, no sampling).
- Replies are parsed with ``lora_format.extract_letters`` (uppercase only).
  Unparseable replies count as wrong and are reported per pool.
- Accuracy is reported per pool (Technician 41, General 42, Extra 60,
  CRAC 138) with an always-"A" baseline. Overall is shown only in addition.
- Missing data is fatal (exit 2): a missing seed or CRAC raw file, a pool
  count other than EXPECTED_N, an item without gold/choices, or prediction
  ids that differ from the holdout ids.
- On GPU the cost guard is checked between batches; past the guard the
  partial predictions are saved and the machine powers off.

Heavy imports happen only inside ``run``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
import lora_format as lf  # noqa: E402
from holdout import ROOT, load_holdout, parse_crac_raw  # noqa: E402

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
# Identical for base and adapter; passed verbatim to generate().
DECODING = {"max_new_tokens": 128, "do_sample": False, "num_beams": 1}
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
NOTE_ZH = "四库留出集对比评测（英文 NCVEC Technician / General / Extra 与中文 CRAC 2025），选项按固定种子均匀打乱并重映射标准答案。"
NOTE_EN = ("Four-pool holdout evaluation (English NCVEC Technician / General / Extra and Chinese CRAC 2025); "
           "choices are deterministically balanced/shuffled with remapped gold keys.")
EXIT_DATA = 2
EXIT_BUDGET = 3


class EvalDataError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def parse_crac_keys(raw_path: Path) -> dict[str, str]:
    """source_id -> official key from the [T] line."""
    keys: dict[str, str] = {}
    sid = ""
    for line in Path(raw_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[I]"):
            sid = line[3:].strip()
        elif line.startswith("[T]") and sid:
            keys[sid] = line[3:].strip().upper()
    return keys


def load_eval_items(root: Path = ROOT, crac_raw: Path | None = None,
                    shuffle_seed: int | None = lf.EVAL_SHUFFLE_SEED) -> list[dict]:
    """All 281 holdout items with shuffled choices and remapped gold. Strict."""
    root = Path(root)
    spec = load_holdout(root / "data/eval/holdout_v1.json")
    seeds = {s["id"]: s for s in holdout.load_jsonl(root / "data/seeds/fcc_part97.jsonl")}
    raw_path = Path(crac_raw) if crac_raw is not None else root / "data/raw/crac-all.txt"
    if not raw_path.exists():
        raise EvalDataError(f"CRAC 原始题库缺失 / CRAC raw file missing: {raw_path}")
    crac = parse_crac_raw(raw_path)
    crac_keys = parse_crac_keys(raw_path)
    items: list[dict] = []
    for pool_name in POOL_ORDER:
        pool = spec["pools"][pool_name]
        for hid, src in zip(pool["ids"], pool["source_ids"], strict=True):
            try:
                if pool_name.startswith("ncvec-"):
                    seed = seeds.get(hid)
                    if seed is None:
                        raise EvalDataError(f"missing seed {hid}")
                    stem, choices, key = lf.parse_ncvec_seed(seed)
                    lang = "en"
                else:
                    if src not in crac:
                        raise EvalDataError(f"CRAC item {src} not in raw file")
                    stem, choices = crac[src]
                    key = crac_keys.get(src, "")
                    lang = "zh"
                key = lf.normalize_key(key)
                if not stem or len(choices) < 2:
                    raise EvalDataError(f"{hid}: missing stem or choices")
            except lf.FormatError as exc:
                raise EvalDataError(f"{hid}: {exc}") from exc
            items.append({
                "id": hid, "source_id": src, "pool": pool_name, "lang": lang,
                "question": stem, "choices_official": list(choices), "gold_official": key,
                "multi": len(key) > 1,
            })
    for pool_name in POOL_ORDER:
        subset = [it for it in items if it["pool"] == pool_name]
        if shuffle_seed is None:
            layout = {it["id"]: (list(it["choices_official"]), it["gold_official"],
                                 list(range(len(it["choices_official"])))) for it in subset}
        else:
            layout = lf.balanced_layout(
                [{"id": it["id"], "choices": it["choices_official"], "key": it["gold_official"]} for it in subset],
                seed=shuffle_seed,
            )
        for it in subset:
            it["choices"], it["gold"], it["order"] = layout[it["id"]]
    validate_items(items, spec)
    return items


def validate_items(items: list[dict], spec: dict) -> None:
    counts = {p: 0 for p in POOL_ORDER}
    for it in items:
        counts[it["pool"]] += 1
        if not it.get("gold"):
            raise EvalDataError(f"{it['id']}: no gold key")
    for p in POOL_ORDER:
        if counts[p] != EXPECTED_N[p]:
            raise EvalDataError(f"pool {p}: {counts[p]} items, expected {EXPECTED_N[p]}")
    want = {i for p in POOL_ORDER for i in spec["pools"][p]["ids"]}
    got = [it["id"] for it in items]
    if set(got) != want or len(got) != len(want):
        raise EvalDataError("eval item ids differ from data/eval/holdout_v1.json")


def item_messages(it: dict) -> list[dict]:
    return lf.mc_messages(it["question"], it["choices"], multi=it["multi"])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def check_pred_ids(items: list[dict], preds: dict[str, str], label: str) -> None:
    want = {it["id"] for it in items}
    got = set(preds)
    if got != want:
        missing, extra = sorted(want - got), sorted(got - want)
        raise EvalDataError(
            f"{label} predictions do not cover the eval items: {len(missing)} missing "
            f"{missing[:5]}, {len(extra)} unexpected {extra[:5]}"
        )


def _acc(subset: list[dict], preds: dict[str, str]) -> dict:
    n = len(subset)
    parsed = {it["id"]: lf.extract_letters(preds[it["id"]]) for it in subset}
    correct = sum(1 for it in subset if parsed[it["id"]] == it["gold"])
    failures = sum(1 for it in subset if not parsed[it["id"]])
    return {
        "n": n, "correct": correct, "accuracy": correct / n if n else None,
        "parse_failures": failures, "parse_failure_rate": failures / n if n else None,
    }


def score_predictions(items: list[dict], base_preds: dict[str, str], adapter_preds: dict[str, str]) -> dict:
    check_pred_ids(items, base_preds, "base")
    check_pred_ids(items, adapter_preds, "adapter")
    pools = {}
    for name in POOL_ORDER:
        subset = [it for it in items if it["pool"] == name]
        always_a = sum(1 for it in subset if it["gold"] == "A")
        best_const = max((sum(1 for it in subset if it["gold"] == x) for x in lf.LETTERS), default=0)
        pools[name] = {
            "label": POOL_LABELS[name],
            "expected_n": EXPECTED_N[name],
            "always_a_baseline": always_a / len(subset) if subset else None,
            "best_constant_letter_baseline": best_const / len(subset) if subset else None,
            "official_order_gold_a_share": (
                sum(1 for it in subset if it["gold_official"] == "A") / len(subset) if subset else None
            ),
            "n_multi_answer": sum(1 for it in subset if it["multi"]),
            "base": _acc(subset, base_preds),
            "adapter": _acc(subset, adapter_preds),
        }
    return {
        "note_zh": NOTE_ZH,
        "note_en": NOTE_EN,
        "decoding": dict(DECODING),
        "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        "shuffle_seed": lf.EVAL_SHUFFLE_SEED,
        "n_items": len(items),
        "pools": pools,
        "overall": {"base": _acc(items, base_preds), "adapter": _acc(items, adapter_preds)},
    }


def format_report(result: dict) -> str:
    def pct(x):
        return "—" if x is None else f"{x:.3f}"

    lines = [
        "# LoRA holdout eval: base vs adapter (per pool)",
        "",
        result["note_zh"],
        result["note_en"],
        "",
        f"Items: {result['n_items']}. Decoding: {json.dumps(result['decoding'])}. "
        f"Choices shuffled with seed {result['shuffle_seed']} (gold remapped).",
    ]
    if result.get("smoke"):
        lines += ["", "**SMOKE RUN — tiny model / subset; not a result.**"]
    lines += [
        "",
        "| Pool | n | Always-A | Base correct | Base acc | Base unparsed | "
        "Adapter correct | Adapter acc | Adapter unparsed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in POOL_ORDER:
        p = result["pools"][name]
        b, a = p["base"], p["adapter"]
        lines.append(
            f"| {p['label']} | {b['n']} | {pct(p['always_a_baseline'])} | {b['correct']}/{b['n']} | "
            f"{pct(b['accuracy'])} | {b['parse_failures']} | {a['correct']}/{a['n']} | "
            f"{pct(a['accuracy'])} | {a['parse_failures']} |"
        )
    ob, oa = result["overall"]["base"], result["overall"]["adapter"]
    lines += [
        f"| Overall (additional) | {ob['n']} | — | {ob['correct']}/{ob['n']} | {pct(ob['accuracy'])} | "
        f"{ob['parse_failures']} | {oa['correct']}/{oa['n']} | {pct(oa['accuracy'])} | {oa['parse_failures']} |",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generation (heavy imports inside)
# ---------------------------------------------------------------------------

def generate_predictions(model, tokenizer, items: list[dict], batch_size: int = 8,
                         guard=None, on_budget_stop=None) -> dict[str, str]:
    """Greedy generation with ``DECODING`` for every item, same prompts for any model."""
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    preds: dict[str, str] = {}
    model.eval()
    device = next(model.parameters()).device
    for start in range(0, len(items), batch_size):
        if guard is not None and guard.should_stop():
            if on_budget_stop:
                on_budget_stop(preds)
            raise SystemExit(EXIT_BUDGET)
        batch = items[start:start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(item_messages(it), tokenize=False, add_generation_prompt=True,
                                          **CHAT_TEMPLATE_KWARGS)
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, **DECODING, pad_token_id=tokenizer.pad_token_id)
        for it, row in zip(batch, out):
            preds[it["id"]] = tokenizer.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return preds


def smoke_subset(items: list[dict], per_pool: int) -> list[dict]:
    out = []
    for name in POOL_ORDER:
        out += [it for it in items if it["pool"] == name][:per_pool]
    return out


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_run(args) -> int:
    from lora_guards import CostGuard, parse_start_time

    guard = None
    if not args.cpu:
        guard = CostGuard(
            parse_start_time(args.start_time or os.environ.get("LORA_INSTANCE_START")),
            rate_cny_per_hour=getattr(args, "rate", 6.8),
            cap_cny=args.cap_cny,
            margin_cny=getattr(args, "margin_cny", 3.4),
            max_hours=getattr(args, "max_hours", None),
            poweroff_cmd=getattr(args, "poweroff_cmd", None),
            poweroff=not args.no_poweroff,
        )
        if guard.should_stop():
            raise SystemExit(f"refusing to start eval: {guard.stopped_reason}")
    items = load_eval_items(ROOT, crac_raw=Path(args.crac_raw) if args.crac_raw else None)
    if args.smoke_per_pool:
        if not args.cpu:
            raise SystemExit("--smoke-per-pool is only allowed with --cpu")
        items = smoke_subset(items, args.smoke_per_pool)
    out_dir = Path(args.out_dir)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if args.cpu else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    from lora_train import dtype_kwarg

    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kwarg(dtype))
    if not args.cpu:
        model = model.to("cuda")

    def stop(label):
        def _save(partial):
            _write(out_dir / f"{label}_preds.partial.json", partial)
            guard.power_off()
        return _save

    base = generate_predictions(model, tokenizer, items, args.batch_size, guard, stop("base") if guard else None)
    _write(out_dir / "base_preds.json", base)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        adapter = generate_predictions(model, tokenizer, items, args.batch_size, guard,
                                       stop("adapter") if guard else None)
    else:
        if not args.base_only:
            raise SystemExit("--adapter is required (or --base-only for a base-only smoke check)")
        adapter = dict(base)
    _write(out_dir / "adapter_preds.json", adapter)
    result = score_predictions(items, base, adapter)
    result.update(smoke=bool(args.smoke_per_pool), base_model=args.model, adapter=args.adapter,
                  base_only=bool(args.base_only))
    _write(out_dir / "eval.json", result)
    (out_dir / "eval.md").write_text(format_report(result), encoding="utf-8")
    print(format_report(result))
    return 0


def cmd_score(args) -> int:
    items = load_eval_items(ROOT, crac_raw=Path(args.crac_raw) if args.crac_raw else None)
    base = json.loads(Path(args.base_preds).read_text(encoding="utf-8"))
    adapter = json.loads(Path(args.adapter_preds).read_text(encoding="utf-8"))
    result = score_predictions(items, base, adapter)
    _write(Path(args.out), result)
    print(format_report(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Base vs adapter holdout eval (per pool)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="generate with base and adapter, then score")
    r.add_argument("--model", default="Qwen/Qwen3-8B")
    r.add_argument("--adapter", default="")
    r.add_argument("--base-only", action="store_true")
    r.add_argument("--out-dir", default="reports/lora_eval")
    r.add_argument("--crac-raw", default="")
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--start-time", default="")
    r.add_argument("--rate", type=float, default=6.8)
    r.add_argument("--cap-cny", type=float, default=60.0)
    r.add_argument("--margin-cny", type=float, default=3.4)
    r.add_argument("--max-hours", type=float, default=None)
    r.add_argument("--poweroff-cmd", default=None)
    r.add_argument("--no-poweroff", action="store_true")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--smoke-per-pool", type=int, default=0)
    s = sub.add_parser("score", help="score saved predictions (both files required)")
    s.add_argument("--base-preds", required=True)
    s.add_argument("--adapter-preds", required=True)
    s.add_argument("--out", default="reports/lora_holdout_eval.json")
    s.add_argument("--crac-raw", default="")
    args = parser.parse_args(argv)
    try:
        return cmd_run(args) if args.cmd == "run" else cmd_score(args)
    except EvalDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    raise SystemExit(main())
