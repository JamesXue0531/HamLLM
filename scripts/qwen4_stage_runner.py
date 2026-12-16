#!/usr/bin/env python3
"""Isolated GPU stage runner for HamLLM on Qwen/Qwen4-35B-A3B (GCP 1x H100 80GB).

Designed for single-GPU 80GB H100 (`a3-highgpu-1g`, 234 GiB RAM) using Unsloth
4-bit QLoRA (with Qwen4's ~20.5B PLE n-gram table offloaded to host RAM).

Subcommands (each runs in its own OS process so VRAM is 100% reclaimed on exit):
  prepare-data  Build leak-checked bilingual SFT messages JSONL (no GPU needed)
  eval-base     Run 281-item 4-pool holdout zero-shot baseline on Qwen4-35B-A3B
  train-sft     Train QLoRA adapter on Qwen4-35B-A3B (with smoke-steps support)
  eval-adapter  Evaluate saved QLoRA adapter on 281-item holdout & score vs base
"""
from __future__ import annotations

import os
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import dataclasses
import importlib.util
import inspect
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
SEED = 20261120
CANDIDATE_ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
CANDIDATE_LINEAR_ATTN_MODULES = ("in_proj_qkv", "in_proj_z", "out_proj")
CANDIDATE_MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
EXCLUDED_PATH_KEYWORDS = ("vision", "visual", "merger", "engram", "ple", "mtp", "lm_head", "embed")

REASON_FIRST_SYSTEM = (
    "You are a careful amateur-radio exam tutor. "
    "Briefly reason through the question in 2-4 concise sentences, then end with a final line "
    "'Answer: X' where X is the uppercase letter(s) of the correct choice. "
    "Do not invent regulation numbers, question IDs, or values."
)
REASON_FIRST_SINGLE = (
    "Briefly explain your reasoning (2-4 concise sentences), then finish with 'Answer: X' "
    "on the last line (X is one of {letters})."
)
REASON_FIRST_MULTI = (
    "One or more choices may be correct. Briefly explain your reasoning (2-4 concise sentences), "
    "then finish with 'Answer: ' followed by every correct letter in alphabetical order "
    "(for example 'Answer: AC') on the last line.\n"
    "本题可能有多个正确选项，请先简要分析（2-4 句），然后在最后一行按字母顺序写出全部正确选项，例如 'Answer: AC'。"
)

# Synthetic meta-phrase & boilerplate cleaning patterns (P1)
_CLEAN_ZH_PATTERNS = (
    # Entire boilerplate sentences claiming no numeric calculation
    (re.compile(r"(?:本题(?:为[^。，！？\n]{1,12}题[，,])?\s*)?(?:本题)?(?:不涉及|无|没有)[^。！？\n]*?数值[^。！？\n]*[。！？]?"), ""),
    (re.compile(r"无需(?:进行|代入)?[^。！？\n]*?(?:换算|数值|计算|中间结果)[^。！？\n]*[。！？]?"), ""),
    (re.compile(r"因此没有(?:单位换算|中间数值|乘积)[^。！？\n]*[。！？]?"), ""),
    # CRAC question-bank citations & official question IDs
    (re.compile(r"(?:本题)?依据\s*CRAC\s*《[^》]+》[^。：\n]*?(?:MC[1-4]-\d{4}[^。：\n]*)?[。：]\s*"), ""),
    (re.compile(r"(?:本题)?依据\s*CRAC\s*\d{4}\s*年版题库[^。：\n]*?[。：]\s*"), ""),
    (re.compile(r"(?:答案直接)?(?:取自|依据)(?:权威|官方)?题库(?:\s*MC[1-4]-\d{4})?(?:的正确答案|的给定结果)?[^。！？\n]*[。！？]?"), ""),
    (re.compile(r"官方未将其列为正确[^。！？\n]*[。！？]?"), ""),
    (re.compile(r"[，,；;]?\s*按官方正确答案[，,：:]?\s*"), "，"),
    (re.compile(r"与官方答案一致"), "符合题意"),
    (re.compile(r"(?:官方题目|题目|题号)\s*MC[1-4]-\d{4}(?:（[^）]*）)?"), ""),
    (re.compile(r"\bMC[1-4]-\d{4}\b(?:（[^）]*）)?"), ""),
)
_CLEAN_EN_PATTERNS = (
    # Boilerplate no-calculation sentences
    (re.compile(r"\bNo numeric(?:al)? values or unit conversions are involved here[^.\n]*\.\s*", re.I), ""),
    (re.compile(r",?\s*so no unit conversion or arithmetic is needed[^.\n]*(?=[.\n])", re.I), ""),
    (re.compile(r"\bNo (?:additional )?(?:unit conversion|calculation|arithmetic) is needed[^.\n]*\.\s*", re.I), ""),
    # Source / question-ID citations (preserve FCC Part 97 rule citations when present)
    (re.compile(r"\b(?:Per the source|The source)\s*\([TGE]\d[A-Z]\d{2},\s*citing\s*([^)]+)\)\s*(?:states that\s*)?", re.I), r"Under \1, "),
    (re.compile(r"\bThis (?:item )?(?:comes from|maps to) question\s+[TGE]\d[A-Z]\d{2},?\s*which cites\s+([^.\n]+)\.\s*", re.I), r"Under \1, "),
    (re.compile(r"\bThe source question\s+[TGE]\d[A-Z]\d{2}\s*(?:\[([^\]]+)\])?\s*asks\s*", re.I), "This question asks "),
    (re.compile(r"\b(?:question|item)\s+[TGE]\d[A-Z]\d{2}\b", re.I), "this question"),
    (re.compile(r"\([TGE]\d[A-Z]\d{2}\)\s*"), ""),
    (re.compile(r"\bThe (?:authoritative )?gold answer (?:gives|states|names)\s+", re.I), "The correct answer states "),
    (re.compile(r"\bThe (?:authoritative )?gold answer is\s+", re.I), "The correct answer is "),
    (re.compile(r"\bin the gold answer\b", re.I), "in the correct answer"),
    (re.compile(r"\bthe gold answer\b", re.I), "the correct answer"),
)


def sanitize_explanation(text: str) -> str:
    """Remove synthetic generator meta-phrases, question IDs, and no-calc boilerplate."""
    orig = (text or "").strip()
    if not orig:
        return ""
    s = orig
    for pat, repl in _CLEAN_ZH_PATTERNS:
        s = pat.sub(repl, s)
    for pat, repl in _CLEAN_EN_PATTERNS:
        s = pat.sub(repl, s)
    # Clean punctuation & spacing artifacts left by removals
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"(?:^|\n)[，,、；;：:。\.\s]+", lambda m: "\n" if "\n" in m.group(0) else "", s)
    s = re.sub(r"([。！？])\s*[，,；;。]+", r"\1", s)
    s = re.sub(r"[，,；;]\s*([。！？])", r"\1", s)
    s = re.sub(r"（\s*）|\(\s*\)", "", s)
    s = s.strip()
    return s if len(s) >= 8 else orig


def format_mc_messages_for_mode(
    question: str,
    choices: list[str],
    *,
    key: str | None = None,
    explanation: str = "",
    multi: bool = False,
    prompt_format: str = "answer-first",
) -> list[dict]:
    import lora_format as lf

    if prompt_format == "answer-first":
        return lf.mc_messages(question, choices, key=key, explanation=explanation, multi=multi)
    if prompt_format != "reason-first":
        raise ValueError(f"Unknown prompt_format: {prompt_format!r}")

    q = (question or "").strip()
    letters = lf.letters_for(len(choices))
    lines = [q, ""]
    lines += [f"{ltr}. {c.strip()}" for ltr, c in zip(letters, choices)]
    instr = REASON_FIRST_MULTI if multi else REASON_FIRST_SINGLE.format(letters=", ".join(letters))
    lines += ["", instr]
    msgs = [
        {"role": "system", "content": REASON_FIRST_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]
    if key is not None:
        norm_key = lf.normalize_key(key)
        expl = (explanation or "").strip()
        assistant = f"{expl}\n\nAnswer: {norm_key}" if expl else f"Answer: {norm_key}"
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def extract_letters_for_format(text: str, prompt_format: str = "answer-first") -> str:
    """Parse choice letters according to prompt_format (first line vs final line)."""
    import lora_format as lf

    if prompt_format == "answer-first":
        return lf.extract_letters(text)
    t = lf._clean(text)
    if not t:
        return ""
    non_empty = [ln.strip() for ln in t.splitlines() if ln.strip()]
    # 1. Preferred: dedicated final 'Answer: X' / '答案：X' line (scan bottom-up last 3 lines)
    for ln in reversed(non_empty[-3:]):
        lead = lf._LEAD_RE.match(ln)
        if lead:
            got = lf._letters_at(ln, lead.end())
            if got is lf.AMBIGUOUS:
                return ""
            if got:
                return got
    # 2. Fallback: last explicit marker anywhere in text
    found: list[str] = []
    for m in lf._MARKER_RE.finditer(t):
        got = lf._letters_at(t, m.end())
        if got is lf.AMBIGUOUS:
            continue
        if got:
            found.append(got)
    if found:
        return found[-1]
    return lf.extract_letters(text)


def score_predictions_for_format(
    items: list[dict],
    base_preds: dict[str, str],
    adapter_preds: dict[str, str],
    *,
    prompt_format: str = "answer-first",
    decoding: dict | None = None,
) -> dict:
    import lora_eval
    import lora_format as lf

    lora_eval.check_pred_ids(items, base_preds, "base")
    lora_eval.check_pred_ids(items, adapter_preds, "adapter")

    def _acc_fmt(subset: list[dict], preds: dict[str, str]) -> dict:
        n = len(subset)
        parsed = {it["id"]: extract_letters_for_format(preds[it["id"]], prompt_format) for it in subset}
        correct = sum(1 for it in subset if parsed[it["id"]] == it["gold"])
        failures = sum(1 for it in subset if not parsed[it["id"]])
        return {
            "n": n,
            "correct": correct,
            "accuracy": correct / n if n else None,
            "parse_failures": failures,
            "parse_failure_rate": failures / n if n else None,
        }

    pools = {}
    for name in lora_eval.POOL_ORDER:
        subset = [it for it in items if it["pool"] == name]
        always_a = sum(1 for it in subset if it["gold"] == "A")
        best_const = max((sum(1 for it in subset if it["gold"] == x) for x in lf.LETTERS), default=0)
        pools[name] = {
            "label": lora_eval.POOL_LABELS[name],
            "expected_n": lora_eval.EXPECTED_N[name],
            "always_a_baseline": always_a / len(subset) if subset else None,
            "best_constant_letter_baseline": best_const / len(subset) if subset else None,
            "official_order_gold_a_share": (
                sum(1 for it in subset if it["gold_official"] == "A") / len(subset) if subset else None
            ),
            "n_multi_answer": sum(1 for it in subset if it["multi"]),
            "base": _acc_fmt(subset, base_preds),
            "adapter": _acc_fmt(subset, adapter_preds),
        }
    return {
        "note_zh": lora_eval.NOTE_ZH,
        "note_en": lora_eval.NOTE_EN,
        "prompt_format": prompt_format,
        "decoding": dict(decoding or lora_eval.DECODING),
        "chat_template_kwargs": dict(lora_eval.CHAT_TEMPLATE_KWARGS),
        "shuffle_seed": lf.EVAL_SHUFFLE_SEED,
        "n_items": len(items),
        "pools": pools,
        "overall": {
            "base": _acc_fmt(items, base_preds),
            "adapter": _acc_fmt(items, adapter_preds),
        },
    }

NEETS_QA_SYSTEM = (
    "You are a concise electronics and amateur-radio textbook tutor. "
    "Answer the question accurately and directly."
)
PRACTICAL_ELMER_SYSTEM_EN = (
    "You are an experienced amateur-radio Elmer and RF engineer. "
    "Give practical, technically rigorous, safety-conscious advice with clear reasoning and actionable steps. "
    "Do not invent regulation numbers or values."
)
PRACTICAL_ELMER_SYSTEM_ZH = (
    "你是一位经验丰富的业余无线电资深爱好者（Elmer）兼射频工程师。"
    "请给出严谨、可落地的实战指导与排查步骤，必要时说明射频与电气安全注意事项，不要编造法规条文或数值。"
)
FIGURE_REF_RE = re.compile(
    r"(?:"
    r"\brefer\s+to\s+(?:the\s+)?(?:figure|fig\.|table|diagram|chart|view|illustration|schematic|circuit\s+shown)\b"
    r"|\b(?:in|on|from)\s+(?:figure|fig\.|table|view)\s+[A-Za-z0-9\-]+"
    r"|\b(?:figure|fig\.)\s+\d+-\d+"
    r"|\btable\s+\d+-\d+"
    r"|\bview\s+[A-Z](?![a-z])"
    r"|\bshown\s+(?:above|below|here|in\s+(?:the\s+)?(?:figure|fig\.|diagram|view|schematic|illustration|circuit))"
    r"|\b(?:following|accompanying)\s+(?:figure|diagram|schematic|illustration|waveform|table)"
    r")",
    re.I,
)

# Reference milestones from Qwen3-8B runs for side-by-side reporting
QWEN3_8B_V21_REF = {
    "ncvec-technician": 35 / 41,
    "ncvec-general": 32 / 42,
    "ncvec-extra": 46 / 60,
    "crac-2025": 98 / 138,
    "overall": 211 / 281,
}


# ---------------------------------------------------------------------------
# Pure-CPU data preparation (no GPU / unsloth import needed)
# ---------------------------------------------------------------------------

def cmd_prepare_data(args: argparse.Namespace) -> int:
    import holdout
    import lora_format as lf
    import lora_train as _lt
    from lora_guards import list_train_files

    root = Path(args.root).resolve()
    res = holdout.run_check(root)
    if not res.ok:
        raise RuntimeError(
            f"holdout.py check failed (empty={res.empty}, issues={len(res.issues)}, warnings={res.warnings[:3]})"
        )

    files = list_train_files(root)
    records = _lt.load_train_records(files, root)
    if args.clean_explanations:
        for r in records:
            if r.get("explanation"):
                r["explanation"] = sanitize_explanation(r["explanation"])

    examples, stats = _lt.build_examples(records, _lt.load_seeds(root))
    crac_dist = stats["crac_single_gold_dist"]
    if not crac_dist or max(crac_dist.values()) / sum(crac_dist.values()) >= 0.30:
        raise RuntimeError(f"CRAC single-choice gold distribution is biased: {crac_dist}")

    prompt_format = args.prompt_format

    def _convert_messages(msgs: list[dict]) -> tuple[list[dict], bool]:
        """Optionally convert Answer-First MC messages to Reason-First; return (msgs, is_multi_mc)."""
        if len(msgs) < 3:
            return msgs, False
        asst = msgs[2]["content"]
        first_line = asst.splitlines()[0].strip() if asst.strip() else ""
        m = re.match(r"^Answer:\s*([A-D]{1,4})$", first_line)
        if not m:
            # Open Q&A record: sanitize explanation if needed, keep open format
            return msgs, False
        key = m.group(1)
        is_multi = len(key) > 1
        if prompt_format == "answer-first":
            return msgs, is_multi
        # Re-render user & assistant in reason-first format preserving exact shuffled choices
        expl = "\n".join(asst.splitlines()[1:]).strip()
        user_lines = msgs[1]["content"].splitlines()
        # Strip trailing instruction line(s) from format_mc_user and replace with reason-first instruction
        choice_idx = [i for i, ln in enumerate(user_lines) if re.match(r"^[A-D]\.\s+", ln)]
        if not choice_idx:
            return msgs, is_multi
        body = "\n".join(user_lines[: choice_idx[-1] + 1]).rstrip()
        letters = ", ".join(lf.letters_for(len(choice_idx)))
        instr = REASON_FIRST_MULTI if is_multi else REASON_FIRST_SINGLE.format(letters=letters)
        new_user = f"{body}\n\n{instr}"
        new_asst = f"{expl}\n\nAnswer: {key}" if expl else f"Answer: {key}"
        return [
            {"role": "system", "content": REASON_FIRST_SYSTEM},
            {"role": "user", "content": new_user},
            {"role": "assistant", "content": new_asst},
        ], is_multi

    v2_rows = []
    v2_mc_skipped = 0
    for i, msgs in enumerate(examples):
        conv, is_multi = _convert_messages(msgs)
        is_mc_item = len(msgs) >= 3 and bool(re.match(r"^Answer:\s*[A-D]{1,4}$", (msgs[2]["content"].splitlines()[0].strip() if msgs[2]["content"].strip() else "")))
        if args.v2_open_only and is_mc_item:
            v2_mc_skipped += 1
            continue
        v2_rows.append({
            "source_group": "v2_verified",
            "id": f"v2_{i}",
            "is_multi": is_multi,
            "messages": conv,
        })

    neets_rows: list[dict] = []
    neets_raw = 0
    neets_dropped_fig = 0
    neets_dropped_leak = 0
    if args.neets_dir:
        neets_dir = Path(args.neets_dir)
        qa_files = sorted(neets_dir.glob("*_sft_qa.jsonl"))
        if not qa_files:
            raise FileNotFoundError(f"No *_sft_qa.jsonl found under {neets_dir}")
        hidx = holdout.build_content_index()
        seen_keys: set[tuple[str, str]] = set()
        for path in qa_files:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = (rec.get("question") or "").strip()
                a = (rec.get("gold_answer") or rec.get("answer") or "").strip()
                if not q or not a:
                    continue
                neets_raw += 1
                key = (q.casefold(), a.casefold())
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                if holdout.content_leaks({"question": q, "prompt": q}, hidx):
                    neets_dropped_leak += 1
                    continue
                if FIGURE_REF_RE.search(q):
                    neets_dropped_fig += 1
                    continue
                neets_rows.append({
                    "source_group": "neets_qa",
                    "id": rec.get("id"),
                    "is_multi": False,
                    "messages": [
                        {"role": "system", "content": NEETS_QA_SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ],
                })
        if args.neets_max and len(neets_rows) > args.neets_max:
            random.Random(SEED + 7).shuffle(neets_rows)
            neets_rows = neets_rows[: args.neets_max]

    def _is_zh(msgs: list[dict]) -> bool:
        txt = msgs[1]["content"] if len(msgs) > 1 else ""
        return sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff") >= 8

    zh_extra: list[dict] = []
    if float(args.zh_upsample) > 1.0:
        zh_pool = [r for r in v2_rows if _is_zh(r["messages"])]
        extra_n = int(round(len(zh_pool) * (float(args.zh_upsample) - 1.0)))
        rng = random.Random(SEED + 33)
        while len(zh_extra) < extra_n and zh_pool:
            batch = list(zh_pool)
            rng.shuffle(batch)
            for item in batch:
                if len(zh_extra) >= extra_n:
                    break
                zh_extra.append({
                    "source_group": "v2_verified_zh_upsample",
                    "id": f"{item['id']}_zhup{len(zh_extra)}",
                    "is_multi": item["is_multi"],
                    "messages": item["messages"],
                })

    multi_extra: list[dict] = []
    if float(args.multi_upsample) > 1.0:
        multi_pool = [r for r in v2_rows if r.get("is_multi")]
        extra_m = int(round(len(multi_pool) * (float(args.multi_upsample) - 1.0)))
        rng_m = random.Random(SEED + 77)
        while len(multi_extra) < extra_m and multi_pool:
            batch = list(multi_pool)
            rng_m.shuffle(batch)
            for item in batch:
                if len(multi_extra) >= extra_m:
                    break
                multi_extra.append({
                    "source_group": "v2_verified_multi_upsample",
                    "id": f"{item['id']}_mup{len(multi_extra)}",
                    "is_multi": True,
                    "messages": item["messages"],
                })

    ham_se_rows: list[dict] = []
    ham_se_multiturn = 0
    ham_se_dropped_leak = 0
    if args.ham_se_jsonl:
        se_path = Path(args.ham_se_jsonl)
        if not se_path.is_file():
            raise FileNotFoundError(f"Missing --ham-se-jsonl file: {se_path}")
        hidx = holdout.build_content_index()
        se_raw = [json.loads(l) for l in se_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.ham_se_max and len(se_raw) > args.ham_se_max:
            se_raw = se_raw[: args.ham_se_max]
        for rec in se_raw:
            if not rec.get("keep", True):
                continue
            rid = str(rec.get("id") or "")
            eu = str(rec.get("en_user") or "").strip()
            ea = str(rec.get("en_assistant") or "").strip()
            eu2 = str(rec.get("en_user_2") or "").strip()
            ea2 = str(rec.get("en_assistant_2") or "").strip()
            zu = str(rec.get("zh_user") or "").strip()
            za = str(rec.get("zh_assistant") or "").strip()
            zu2 = str(rec.get("zh_user_2") or "").strip()
            za2 = str(rec.get("zh_assistant_2") or "").strip()
            is_mt = bool(rec.get("is_multiturn")) and bool(eu2 and ea2 and zu2 and za2)
            if eu and ea:
                if holdout.content_leaks({"question": eu, "prompt": eu}, hidx) or (
                    is_mt and holdout.content_leaks({"question": eu2, "prompt": eu2}, hidx)
                ):
                    ham_se_dropped_leak += 1
                else:
                    msgs_en = [
                        {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_EN},
                        {"role": "user", "content": eu},
                        {"role": "assistant", "content": ea},
                    ]
                    if is_mt:
                        msgs_en += [
                            {"role": "user", "content": eu2},
                            {"role": "assistant", "content": ea2},
                        ]
                        ham_se_multiturn += 1
                    ham_se_rows.append({
                        "source_group": "ham_se_practical_en_mt" if is_mt else "ham_se_practical_en",
                        "id": f"{rid}_en",
                        "is_multi": False,
                        "messages": msgs_en,
                    })
            if zu and za:
                if holdout.content_leaks({"question": zu, "prompt": zu}, hidx) or (
                    is_mt and holdout.content_leaks({"question": zu2, "prompt": zu2}, hidx)
                ):
                    ham_se_dropped_leak += 1
                else:
                    msgs_zh = [
                        {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_ZH},
                        {"role": "user", "content": zu},
                        {"role": "assistant", "content": za},
                    ]
                    if is_mt:
                        msgs_zh += [
                            {"role": "user", "content": zu2},
                            {"role": "assistant", "content": za2},
                        ]
                        ham_se_multiturn += 1
                    ham_se_rows.append({
                        "source_group": "ham_se_practical_zh_mt" if is_mt else "ham_se_practical_zh",
                        "id": f"{rid}_zh",
                        "is_multi": False,
                        "messages": msgs_zh,
                    })

    practical_manuals_rows: list[dict] = []
    practical_manuals_dropped_leak = 0
    if args.practical_manuals_jsonl:
        pm_path = Path(args.practical_manuals_jsonl)
        if not pm_path.is_file():
            raise FileNotFoundError(f"Missing --practical-manuals-jsonl file: {pm_path}")
        hidx = holdout.build_content_index()
        pm_raw = [json.loads(l) for l in pm_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for rec in pm_raw:
            if not rec.get("keep", True):
                continue
            rid = str(rec.get("id") or "")
            eu = str(rec.get("en_user") or "").strip()
            ea = str(rec.get("en_assistant") or "").strip()
            zu = str(rec.get("zh_user") or "").strip()
            za = str(rec.get("zh_assistant") or "").strip()
            if eu and ea:
                if holdout.content_leaks({"question": eu, "prompt": eu}, hidx):
                    practical_manuals_dropped_leak += 1
                else:
                    practical_manuals_rows.append({
                        "source_group": "practical_manuals_en",
                        "id": f"{rid}_en",
                        "is_multi": False,
                        "messages": [
                            {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_EN},
                            {"role": "user", "content": eu},
                            {"role": "assistant", "content": ea},
                        ],
                    })
            if zu and za:
                if holdout.content_leaks({"question": zu, "prompt": zu}, hidx):
                    practical_manuals_dropped_leak += 1
                else:
                    practical_manuals_rows.append({
                        "source_group": "practical_manuals_zh",
                        "id": f"{rid}_zh",
                        "is_multi": False,
                        "messages": [
                            {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_ZH},
                            {"role": "user", "content": zu},
                            {"role": "assistant", "content": za},
                        ],
                    })

    rf_cpt_rows: list[dict] = []
    rf_cpt_dropped_leak = 0
    if args.rf_cpt_jsonl:
        cpt_path = Path(args.rf_cpt_jsonl)
        if not cpt_path.is_file():
            raise FileNotFoundError(f"Missing --rf-cpt-jsonl file: {cpt_path}")
        hidx = holdout.build_content_index()
        cpt_raw = [json.loads(l) for l in cpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.rf_cpt_max and len(cpt_raw) > args.rf_cpt_max:
            cpt_raw = cpt_raw[: args.rf_cpt_max]
        for rec in cpt_raw:
            if not rec.get("keep", True):
                continue
            rid = str(rec.get("id") or "")
            eu = str(rec.get("en_user") or "").strip()
            ea = str(rec.get("en_assistant") or "").strip()
            zu = str(rec.get("zh_user") or "").strip()
            za = str(rec.get("zh_assistant") or "").strip()
            if eu and ea:
                if holdout.content_leaks({"question": eu, "prompt": eu}, hidx):
                    rf_cpt_dropped_leak += 1
                else:
                    rf_cpt_rows.append({
                        "source_group": "rf_cpt_eng_en",
                        "id": f"{rid}_en",
                        "is_multi": False,
                        "messages": [
                            {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_EN},
                            {"role": "user", "content": eu},
                            {"role": "assistant", "content": ea},
                        ],
                    })
            if zu and za:
                if holdout.content_leaks({"question": zu, "prompt": zu}, hidx):
                    rf_cpt_dropped_leak += 1
                else:
                    rf_cpt_rows.append({
                        "source_group": "rf_cpt_eng_zh",
                        "id": f"{rid}_zh",
                        "is_multi": False,
                        "messages": [
                            {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_ZH},
                            {"role": "user", "content": zu},
                            {"role": "assistant", "content": za},
                        ],
                    })

    extra_msg_rows: list[dict] = []
    extra_msg_dropped_leak = 0
    extra_msg_by_file: dict[str, int] = {}
    if args.extra_messages_jsonl:
        hidx = holdout.build_content_index()
        for raw_p in args.extra_messages_jsonl:
            if not raw_p:
                continue
            ep = Path(raw_p)
            if not ep.is_file():
                raise FileNotFoundError(f"Missing --extra-messages-jsonl file: {ep}")
            kept_here = 0
            for idx, line in enumerate(ep.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                msgs = rec.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                user_txt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                asst_txt = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
                if not user_txt.strip() or not asst_txt.strip():
                    continue
                if holdout.content_leaks({"question": user_txt, "prompt": user_txt}, hidx):
                    extra_msg_dropped_leak += 1
                    continue
                extra_msg_rows.append({
                    "source_group": f"extra_{ep.stem}",
                    "id": str(rec.get("id") or f"{ep.stem}_{idx}"),
                    "is_multi": False,
                    "messages": msgs,
                })
                kept_here += 1
            extra_msg_by_file[ep.name] = kept_here

    all_rows = v2_rows + zh_extra + multi_extra + neets_rows + ham_se_rows + practical_manuals_rows + rf_cpt_rows + extra_msg_rows
    random.Random(SEED).shuffle(all_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps({k: v for k, v in row.items() if k != "is_multi"}, ensure_ascii=False) + "\n")

    manifest = {
        "out": str(out_path),
        "prompt_format": prompt_format,
        "clean_explanations": bool(args.clean_explanations),
        "v2_open_only": bool(args.v2_open_only),
        "v2_mc_skipped": v2_mc_skipped,
        "v2_verified": len(v2_rows),
        "v2_mc": 0 if args.v2_open_only else stats["n_mc"],
        "v2_open": len(v2_rows) if args.v2_open_only else (len(v2_rows) - stats["n_mc"]),
        "v2_multi_mc": sum(1 for r in v2_rows if r.get("is_multi")),
        "crac_single_gold_dist": crac_dist,
        "zh_upsample": float(args.zh_upsample),
        "zh_upsample_added": len(zh_extra),
        "multi_upsample": float(args.multi_upsample),
        "multi_upsample_added": len(multi_extra),
        "neets_raw": neets_raw,
        "neets_dropped_leak": neets_dropped_leak,
        "neets_dropped_figure_ref": neets_dropped_fig,
        "neets_kept": len(neets_rows),
        "ham_se_kept": len(ham_se_rows),
        "ham_se_multiturn_examples": ham_se_multiturn,
        "ham_se_dropped_leak": ham_se_dropped_leak,
        "practical_manuals_kept": len(practical_manuals_rows),
        "practical_manuals_dropped_leak": practical_manuals_dropped_leak,
        "rf_cpt_kept": len(rf_cpt_rows),
        "rf_cpt_dropped_leak": rf_cpt_dropped_leak,
        "extra_messages_kept": len(extra_msg_rows),
        "extra_messages_by_file": extra_msg_by_file,
        "extra_messages_dropped_leak": extra_msg_dropped_leak,
        "total_examples": len(all_rows),
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# GPU helpers (import unsloth FIRST before transformers / trl / peft!)
# ---------------------------------------------------------------------------

def _unwrap_tokenizer(tok_or_proc):
    """Handle both plain Tokenizer and multimodal Processor wrappers cleanly."""
    return getattr(tok_or_proc, "tokenizer", tok_or_proc)


def render_chat_prompt(tok_or_proc, messages: list[dict], *, add_generation_prompt: bool, disable_thinking: bool = True) -> str:
    """Apply Qwen4 chat template safely, disabling thinking when requested."""
    tok = _unwrap_tokenizer(tok_or_proc)
    base_kw = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if disable_thinking:
        for extra in (
            {"enable_thinking": False},
            {"reasoning_effort": "none"},
            {},
        ):
            try:
                return tok.apply_chat_template(messages, **base_kw, **extra)
            except TypeError:
                continue
    return tok.apply_chat_template(messages, **base_kw)


def discover_target_modules(model, scope: str = "attn_shared") -> list[str]:
    """Find valid text-backbone LoRA target modules without touching vision tower,
    MoE router gates, or PLE/engram tables.

    - ``attn``: self-attention q/k/v/o projections only (no MoE routed experts).
    - ``attn_shared``: self-attention + GatedDeltaNet linear_attn + mlp.shared_expert
      full module paths, strictly excluding the 256 routed ``mlp.experts`` to avoid
      1.86B-param overfitting on ~3k examples.
    - ``attn_mlp``: leaf names including MLP (triggers Unsloth 256-expert MoE LoRA).
    """
    if scope == "attn_shared":
        # Unsloth's get_peft_regex expects leaf module names (not full dotted paths).
        # Selecting all 10 full self_attn layers + all 30 GatedDeltaNet linear_attn layers
        # covers every text attention block across all 40 layers WITHOUT triggering Unsloth's
        # 256-expert routed MoE LoRA (which activates on gate_proj/up_proj/down_proj).
        wanted_leaves = list(CANDIDATE_ATTN_MODULES) + list(CANDIDATE_LINEAR_ATTN_MODULES)
        counts: dict[str, int] = {w: 0 for w in wanted_leaves}
        for full_name, _ in model.named_modules():
            low = full_name.lower()
            if any(bad in low for bad in EXCLUDED_PATH_KEYWORDS):
                continue
            if ".mlp.experts" in low or ".experts." in low:
                continue
            leaf = full_name.rsplit(".", 1)[-1]
            if leaf in counts:
                counts[leaf] += 1
        matched = [k for k, cnt in counts.items() if cnt > 0]
        if not matched:
            raise RuntimeError(f"No matching attn_shared leaf modules found among {wanted_leaves}!")
        print(
            f"[lora-targets] scope={scope} leaves={matched} counts={ {k: counts[k] for k in matched} }",
            flush=True,
        )
        return matched

    wanted = list(CANDIDATE_ATTN_MODULES)
    if scope == "attn_mlp":
        wanted += list(CANDIDATE_MLP_MODULES)

    present_counts: dict[str, int] = {w: 0 for w in wanted}
    for full_name, _ in model.named_modules():
        low = full_name.lower()
        if any(bad in low for bad in EXCLUDED_PATH_KEYWORDS):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf in present_counts:
            present_counts[leaf] += 1

    matched = [k for k, cnt in present_counts.items() if cnt > 0]
    if not matched:
        raise RuntimeError(f"No matching LoRA target modules found among {wanted}!")
    print(f"[lora-targets] scope={scope} matched={ {k: present_counts[k] for k in matched} }", flush=True)
    return matched


def load_qwen4_unsloth(model_name: str, max_seq: int, load_in_4bit: bool):
    import unsloth  # noqa: F401 -- MUST precede transformers / trl / peft
    import torch

    load_kw = dict(
        model_name=model_name,
        max_seq_length=max_seq,
        dtype=torch.bfloat16,
        load_in_4bit=load_in_4bit,
        trust_remote_code=True,
    )
    # Try FastLanguageModel first; fall back to FastModel if Unsloth requires multimodal wrapper
    try:
        from unsloth import FastLanguageModel

        model, tok = FastLanguageModel.from_pretrained(**load_kw)
        loader_cls = FastLanguageModel
    except Exception as first_exc:
        try:
            from unsloth import FastModel

            print(f"[loader] FastLanguageModel fallback -> FastModel ({first_exc!r})", flush=True)
            model, tok = FastModel.from_pretrained(**load_kw)
            loader_cls = FastModel
        except Exception:
            raise first_exc

    text_tok = _unwrap_tokenizer(tok)
    if text_tok.pad_token is None and text_tok.eos_token is not None:
        text_tok.pad_token = text_tok.eos_token
    return model, tok, loader_cls


def run_281_generation(
    model,
    tok_or_proc,
    loader_cls,
    batch_size: int,
    disable_thinking: bool,
    *,
    prompt_format: str = "answer-first",
    max_new_tokens: int | None = None,
) -> tuple[list[dict], dict[str, str], dict]:
    import torch
    import lora_eval

    if hasattr(loader_cls, "for_inference"):
        try:
            loader_cls.for_inference(model)
        except Exception as exc:
            print(f"[eval] for_inference skipped: {exc!r}", flush=True)

    items = lora_eval.load_eval_items(ROOT)
    text_tok = _unwrap_tokenizer(tok_or_proc)
    text_tok.padding_side = "left"
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token

    decoding = dict(lora_eval.DECODING)
    if max_new_tokens is not None and max_new_tokens > 0:
        decoding["max_new_tokens"] = int(max_new_tokens)
    elif prompt_format == "reason-first":
        decoding["max_new_tokens"] = 320

    def _msgs(it: dict) -> list[dict]:
        return format_mc_messages_for_mode(
            it["question"], it["choices"], key=None, multi=it["multi"], prompt_format=prompt_format
        )

    # Probe 1 rendered prompt so logs show exact chat template behavior
    sample_prompt = render_chat_prompt(
        tok_or_proc, _msgs(items[0]),
        add_generation_prompt=True, disable_thinking=disable_thinking,
    )
    print(f"[eval] format={prompt_format} decoding={decoding}", flush=True)
    print(f"[eval] Sample rendered prompt tail: {sample_prompt[-240:]!r}", flush=True)

    model.eval()
    device = torch.device("cuda:0")
    preds: dict[str, str] = {}
    t0 = time.time()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [
            render_chat_prompt(
                tok_or_proc, _msgs(it),
                add_generation_prompt=True, disable_thinking=disable_thinking,
            )
            for it in batch
        ]
        enc = text_tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc,
                **decoding,
                pad_token_id=text_tok.pad_token_id,
                eos_token_id=text_tok.eos_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for it, row in zip(batch, out):
            preds[it["id"]] = text_tok.decode(row[prompt_len:], skip_special_tokens=True)
        done = min(start + batch_size, len(items))
        if done == len(items) or (start // batch_size) % 5 == 0:
            print(f"[eval] {done}/{len(items)} done ({time.time() - t0:.1f}s)", flush=True)

    # Warn if thinking blocks appeared despite disable_thinking
    n_think = sum(1 for v in preds.values() if "<think>" in v)
    if n_think:
        print(f"[eval] WARNING: {n_think}/{len(preds)} replies contained <think> blocks!", flush=True)
    return items, preds, decoding


def print_comparison_table(result: dict, label: str) -> None:
    print(f"\n--- Qwen4-35B-A3B ({label}) vs Qwen3-8B v2.1 里程碑对比 ---", flush=True)
    print(f"{'Pool':<18} {'8B-v2.1':>8} {'35B-Base':>9} {'35B-LoRA':>9} {'Δ vs Base':>10} {'Δ vs 8B':>9}", flush=True)
    for key, name in [
        ("ncvec-technician", "Technician (EN)"),
        ("ncvec-general", "General (EN)"),
        ("ncvec-extra", "Extra (EN)"),
        ("crac-2025", "CRAC (ZH)"),
    ]:
        ref8 = QWEN3_8B_V21_REF[key] * 100
        b = result["pools"][key]["base"]["accuracy"] * 100
        a = result["pools"][key]["adapter"]["accuracy"] * 100
        print(f"{name:<18} {ref8:>7.1f}% {b:>8.1f}% {a:>8.1f}% {a - b:>+9.1f}% {a - ref8:>+8.1f}%", flush=True)
    ref8_o = QWEN3_8B_V21_REF["overall"] * 100
    bo = result["overall"]["base"]["accuracy"] * 100
    ao = result["overall"]["adapter"]["accuracy"] * 100
    print(f"{'Overall (281)':<18} {ref8_o:>7.1f}% {bo:>8.1f}% {ao:>8.1f}% {ao - bo:>+9.1f}% {ao - ref8_o:>+8.1f}%", flush=True)


# ---------------------------------------------------------------------------
# Subcommands: eval-base / train-sft / eval-adapter
# ---------------------------------------------------------------------------

def cmd_eval_base(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401
    import torch
    import lora_eval

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model, tok, loader_cls = load_qwen4_unsloth(args.model, args.max_seq, load_in_4bit=not args.bf16)
    items, base_preds, decoding = run_281_generation(
        model,
        tok,
        loader_cls,
        batch_size=args.batch_size,
        disable_thinking=not args.enable_thinking,
        prompt_format=args.prompt_format,
        max_new_tokens=args.max_new_tokens,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "base_preds.json").write_text(
        json.dumps(base_preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = score_predictions_for_format(
        items, base_preds, base_preds, prompt_format=args.prompt_format, decoding=decoding
    )
    result.update(
        base_model=args.model,
        base_only=True,
        load_in_4bit=not args.bf16,
        enable_thinking=bool(args.enable_thinking),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "base_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = lora_eval.format_report(result)
    (out_dir / "base_eval.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    print_comparison_table(result, f"Zero-shot Base / {args.prompt_format}")
    print(f"[eval-base] DONE in {result['elapsed_s']}s | peak_vram={result['peak_vram_gb']} GB", flush=True)
    return 0


def cmd_train_sft(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401
    import torch
    from datasets import Dataset
    from peft import load_peft_weights
    from trl import SFTConfig, SFTTrainer

    import lora_train as _lt
    from lora_guards import expected_steps, step_cap

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    out_dir = Path(args.out_dir)
    adapter_out = Path(args.adapter_out)
    summary_out = Path(args.summary_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    model, tok, loader_cls = load_qwen4_unsloth(args.model, args.max_seq, load_in_4bit=not args.bf16)
    targets = discover_target_modules(model, scope=args.lora_scope)

    peft_kw = dict(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=targets,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    # Multimodal FastModel supports explicit finetune_vision_layers=False
    sig = set(inspect.signature(loader_cls.get_peft_model).parameters)
    if "finetune_vision_layers" in sig:
        peft_kw["finetune_vision_layers"] = False
    if "finetune_language_layers" in sig:
        peft_kw["finetune_language_layers"] = True
    model = loader_cls.get_peft_model(model, **peft_kw)
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    expert_lora_p = sum(
        p.numel() for n, p in model.named_parameters() if p.requires_grad and "mlp.experts" in n
    )
    print(
        f"[peft-params] trainable={trainable_p:,} / {total_p:,} ({trainable_p / max(1, total_p):.3%}) "
        f"| routed_expert_lora_params={expert_lora_p:,}",
        flush=True,
    )

    rows = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.smoke_steps:
        rows = rows[: max(32, args.batch_size * args.grad_accum * 2)]

    text_tok = _unwrap_tokenizer(tok)
    texts = [
        render_chat_prompt(tok, r["messages"], add_generation_prompt=False, disable_thinking=True)
        for r in rows
    ]
    lengths = [len(text_tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    n_trunc = sum(1 for L in lengths if L > args.max_seq)
    exp = expected_steps(len(texts), args.batch_size, args.grad_accum, args.epochs)
    cap = step_cap(exp)
    warmup_steps = 0 if args.smoke_steps else max(4, int(round(exp * 0.05)))
    print(
        f"[train-sft] examples={len(texts)} tokens={sum(lengths):,} max_tok={max(lengths)} "
        f"trunc>{args.max_seq}={n_trunc} expected_steps={exp} cap={cap} warmup={warmup_steps}",
        flush=True,
    )

    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    optim_name = "adamw_8bit" if importlib.util.find_spec("bitsandbytes") else "adamw_torch"
    kw = _lt.sft_config_kwargs(
        fields,
        out=out_dir,
        epochs=args.epochs,
        lr=args.lr,
        on_cpu=False,
        max_seq=args.max_seq,
        packing=False,
        per_device_batch=args.batch_size,
        grad_accum=args.grad_accum,
    )
    for k, v in (
        ("optim", optim_name),
        ("lr_scheduler_type", "cosine"),
        ("warmup_steps", warmup_steps),
        ("weight_decay", 0.01),
        ("max_grad_norm", 1.0),
        ("padding_free", False),
        ("logging_steps", 1 if args.smoke_steps else 10),
    ):
        if k in fields:
            kw[k] = v
    if args.smoke_steps:
        kw["max_steps"] = int(args.smoke_steps)
        kw["save_strategy"] = "no"
    elif args.save_steps and int(args.save_steps) > 0:
        kw["save_strategy"] = "steps"
        kw["save_steps"] = int(args.save_steps)
        kw["save_total_limit"] = 2

    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**kw),
        train_dataset=Dataset.from_dict({"text": texts}),
        **_lt.trainer_tokenizer_kwarg(trainer_params, text_tok),
    )

    response_only_active = False
    supervised_ratio = 1.0
    if args.response_only_loss:
        inst_part = "<|im_start|>user\n"
        resp_part = "<|im_start|>assistant\n"
        if texts and inst_part in texts[0] and resp_part in texts[0]:
            try:
                from unsloth.chat_templates import train_on_responses_only

                wrapped = train_on_responses_only(
                    trainer,
                    instruction_part=inst_part,
                    response_part=resp_part,
                )
                # Sanity-check masking on a small batch so we never train on all -100 labels
                probe_n = min(8, len(wrapped.train_dataset))
                probe_samples = [wrapped.train_dataset[i] for i in range(probe_n)]
                if probe_samples and "labels" in probe_samples[0]:
                    valid = sum(sum(1 for x in s["labels"] if x != -100) for s in probe_samples)
                    total_tok = sum(len(s["labels"]) for s in probe_samples)
                else:
                    probe_batch = wrapped.data_collator(probe_samples)
                    lbls = probe_batch["labels"]
                    valid = int((lbls != -100).sum().item())
                    total_tok = int(lbls.numel())
                ratio = valid / max(1, total_tok)
                if 0.05 <= ratio <= 0.95:
                    trainer = wrapped
                    response_only_active = True
                    supervised_ratio = round(ratio, 4)
                    print(
                        f"[train-sft] assistant-only loss ACTIVE "
                        f"(supervised_ratio={supervised_ratio:.1%}, valid={valid}/{total_tok})",
                        flush=True,
                    )
                else:
                    print(
                        f"[train-sft] WARNING: assistant-only probe ratio={ratio:.4f} out of range; "
                        f"falling back to full-sequence loss",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[train-sft] WARNING: train_on_responses_only failed ({exc!r}); "
                    f"falling back to full-sequence loss",
                    flush=True,
                )
        else:
            print(
                f"[train-sft] WARNING: chat markers not found in rendered text; "
                f"falling back to full-sequence loss",
                flush=True,
            )

    result = trainer.train()

    model.save_pretrained(str(adapter_out))
    text_tok.save_pretrained(str(adapter_out))

    saved_w = load_peft_weights(str(adapter_out))
    nonzero_b = sum(1 for k, t in saved_w.items() if "lora_B" in k and t.abs().sum().item() > 0)
    if nonzero_b == 0:
        raise RuntimeError(f"Saved adapter at {adapter_out} has 0 non-zero lora_B tensors!")

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    summary = {
        "stage": "smoke-sft" if args.smoke_steps else "sft",
        "model": args.model,
        "load_in_4bit": not args.bf16,
        "lora_scope": args.lora_scope,
        "n_target_modules": len(targets),
        "target_modules": targets if len(targets) <= 20 else targets[:10] + [f"...({len(targets)} total)"],
        "trainable_params": int(trainable_p),
        "routed_expert_lora_params": int(expert_lora_p),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "n_examples": len(texts),
        "n_tokens": int(sum(lengths)),
        "expected_steps": int(exp),
        "global_step": int(trainer.state.global_step),
        "train_loss": float(getattr(result, "training_loss", float("nan"))),
        "epochs": float(args.epochs),
        "lr": float(args.lr),
        "optim": optim_name,
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "max_seq": int(args.max_seq),
        "response_only_loss": bool(response_only_active),
        "supervised_token_ratio": float(supervised_ratio),
        "nonzero_saved_lora_B": int(nonzero_b),
        "peak_vram_gb": round(peak_gb, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[train-sft] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


def cmd_train_dpo(args: argparse.Namespace) -> int:
    """Run conservative Redline DPO refinement starting from an existing SFT LoRA adapter."""
    import unsloth  # noqa: F401 -- MUST precede transformers / trl / peft
    from unsloth import PatchDPOTrainer

    PatchDPOTrainer()

    import torch
    from datasets import Dataset
    from peft import PeftModel, load_peft_weights
    from trl import DPOConfig, DPOTrainer

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    init_adapter = Path(args.init_adapter)
    if not (init_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing init adapter_config.json in {init_adapter}")

    out_dir = Path(args.out_dir)
    adapter_out = Path(args.adapter_out)
    summary_out = Path(args.summary_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    model, tok, _loader_cls = load_qwen4_unsloth(args.model, args.max_seq, load_in_4bit=not args.bf16)
    text_tok = _unwrap_tokenizer(tok)
    if text_tok.pad_token is None and text_tok.eos_token is not None:
        text_tok.pad_token = text_tok.eos_token

    # Load v5 adapter as trainable policy ("default") AND frozen copy ("v5_anchor")
    # Avoid the name "ref" because TRL/Unsloth's DPOTrainer internally reserves "ref"!
    model = PeftModel.from_pretrained(model, str(init_adapter), adapter_name="default", is_trainable=True)
    ref_name = "v5_anchor"
    use_ref_adapter = False
    try:
        model.load_adapter(str(init_adapter), adapter_name=ref_name, is_trainable=False)
        model.set_adapter("default")
        use_ref_adapter = True
        print(f"[train-dpo] Loaded frozen '{ref_name}' adapter copy -> KL anchors directly to v5 policy!", flush=True)
    except Exception as exc:
        print(f"[train-dpo] WARNING: Could not load '{ref_name}' adapter ({exc!r}); using TRL default ref", flush=True)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train-dpo] trainable_params={trainable_p:,} | init_adapter={init_adapter}", flush=True)

    raw_rows = [
        json.loads(ln)
        for ln in Path(args.data).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    eos = text_tok.eos_token or ""
    prompts_txt, chosens_txt, rejecteds_txt = [], [], []
    for r in raw_rows:
        p_str = render_chat_prompt(tok, r["prompt"], add_generation_prompt=True, disable_thinking=True)
        c_str = str(r["chosen"][0]["content"]).strip() + eos
        rej_str = str(r["rejected"][0]["content"]).strip() + eos
        prompts_txt.append(p_str)
        chosens_txt.append(c_str)
        rejecteds_txt.append(rej_str)

    ds = Dataset.from_dict({"prompt": prompts_txt, "chosen": chosens_txt, "rejected": rejecteds_txt})
    print(f"[train-dpo] loaded {len(ds)} preference pairs | beta={args.beta} lr={args.lr} epochs={args.epochs}", flush=True)

    fields = {f.name for f in dataclasses.fields(DPOConfig)}
    optim_name = "adamw_8bit" if importlib.util.find_spec("bitsandbytes") else "adamw_torch"
    dpo_kw: dict = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": int(args.batch_size),
        "gradient_accumulation_steps": int(args.grad_accum),
        "num_train_epochs": float(args.epochs),
        "learning_rate": float(args.lr),
        "beta": float(args.beta),
        "logging_steps": 5,
        "save_strategy": "no",
        "bf16": True,
        "fp16": False,
        "optim": optim_name,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "seed": SEED,
        "report_to": "none",
        "remove_unused_columns": False,
        "gradient_checkpointing": True,
    }
    if "max_length" in fields:
        dpo_kw["max_length"] = int(args.max_seq)
    if "max_prompt_length" in fields:
        dpo_kw["max_prompt_length"] = min(768, int(args.max_seq) // 2)
    if "rpo_alpha" in fields and float(args.rpo_alpha) > 0:
        dpo_kw["rpo_alpha"] = float(args.rpo_alpha)
    if use_ref_adapter and "model_adapter_name" in fields and "ref_adapter_name" in fields:
        dpo_kw["model_adapter_name"] = "default"
        dpo_kw["ref_adapter_name"] = ref_name
    dpo_kw = {k: v for k, v in dpo_kw.items() if k in fields}

    trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)
    tok_kw = {"processing_class": text_tok} if "processing_class" in trainer_params else {"tokenizer": text_tok}

    try:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=DPOConfig(**dpo_kw),
            train_dataset=ds,
            **tok_kw,
        )
    except ValueError as exc:
        if "already exists" in str(exc) or "adapter" in str(exc).lower():
            print(f"[train-dpo] Retrying with TRL built-in ref handling after: {exc!r}", flush=True)
            if use_ref_adapter and hasattr(model, "delete_adapter"):
                try:
                    model.delete_adapter(ref_name)
                except Exception:
                    pass
            use_ref_adapter = False
            dpo_kw.pop("model_adapter_name", None)
            dpo_kw.pop("ref_adapter_name", None)
            model.set_adapter("default")
            trainer = DPOTrainer(
                model=model,
                ref_model=None,
                args=DPOConfig(**dpo_kw),
                train_dataset=ds,
                **tok_kw,
            )
        else:
            raise
    result = trainer.train()

    # Save ONLY the refined 'default' adapter cleanly (drop temporary ref adapters first)
    for tmp_name in (ref_name, "ref"):
        if hasattr(model, "delete_adapter") and tmp_name in getattr(model, "peft_config", {}):
            try:
                model.delete_adapter(tmp_name)
            except Exception:
                pass
    model.set_adapter("default")
    model.save_pretrained(str(adapter_out))
    text_tok.save_pretrained(str(adapter_out))

    saved_w = load_peft_weights(str(adapter_out))
    nonzero_b = sum(1 for k, t in saved_w.items() if "lora_B" in k and t.abs().sum().item() > 0)
    if nonzero_b == 0:
        raise RuntimeError(f"Saved DPO adapter at {adapter_out} has 0 non-zero lora_B tensors!")

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    summary = {
        "stage": "dpo",
        "model": args.model,
        "init_adapter": str(init_adapter),
        "ref_anchored_to_init": bool(use_ref_adapter),
        "n_pairs": len(ds),
        "global_step": int(trainer.state.global_step),
        "train_loss": float(getattr(result, "training_loss", float("nan"))),
        "epochs": float(args.epochs),
        "lr": float(args.lr),
        "beta": float(args.beta),
        "rpo_alpha": float(args.rpo_alpha),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "nonzero_saved_lora_B": int(nonzero_b),
        "peak_vram_gb": round(peak_gb, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[train-dpo] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


def cmd_eval_adapter(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401
    import torch
    from peft import PeftModel
    import lora_eval

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    adapter_dir = Path(args.adapter)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")

    # Load base + attach saved LoRA adapter in same 4-bit precision as base eval
    model, tok, loader_cls = load_qwen4_unsloth(args.model, args.max_seq, load_in_4bit=not args.bf16)
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)

    items, adapter_preds, decoding = run_281_generation(
        model,
        tok,
        loader_cls,
        batch_size=args.batch_size,
        disable_thinking=not args.enable_thinking,
        prompt_format=args.prompt_format,
        max_new_tokens=args.max_new_tokens,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adapter_preds.json").write_text(
        json.dumps(adapter_preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    base_preds = json.loads(Path(args.base_preds).read_text(encoding="utf-8"))
    result = score_predictions_for_format(
        items, base_preds, adapter_preds, prompt_format=args.prompt_format, decoding=decoding
    )
    result.update(
        base_model=args.model,
        adapter=str(adapter_dir),
        load_in_4bit=not args.bf16,
        enable_thinking=bool(args.enable_thinking),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = lora_eval.format_report(result)
    (out_dir / "eval.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    print_comparison_table(result, f"QLoRA Adapter / {args.prompt_format}")
    print(f"[eval-adapter] DONE in {result['elapsed_s']}s | peak_vram={result['peak_vram_gb']} GB", flush=True)
    return 0


PRACTICAL_SCENARIOS = [
    # --- Original 10 core scenarios (kept identical for v3/v4/v5 comparison) ---
    ("zh_b_class_40m_ft8", "zh", "我刚考下中国 B 类业余无线电台操作证，准备用 100W 短波电台在 7.074 MHz 发射 FT8。请问功率和频率是否合规？如果实测天馈驻波比 SWR 高达 2.8，请给出一套从工作台到天线的分步排查流程。"),
    ("zh_inv_v_20m", "zh", "帮我设计一副 20 米波段（中心频率 14.200 MHz）的倒 V 半波偶极天线：支撑杆高 8 米、两臂夹角约 120 度、用 1.5 mm² PVC 绝缘铜线。请给出两臂初始剪裁长度（含修剪余量）、巴伦选型与用 NanoVNA 调谐的具体步骤。"),
    ("zh_rfi_shack", "zh", "我在 40 米波段用 50W SSB 发射时，电脑 USB 声卡经常掉线，话筒外壳还有轻微麻手感。最可能是什么原因？应该如何逐项根治？"),
    ("zh_uv_repeater", "zh", "我买了一台国产双段手台，想上本地一个 439.800 MHz（下行）、下差 5 MHz、发射亚音 88.5 Hz 的中继台。请说明手台具体要设置哪些参数，以及为什么能听到中继尾音却打不开中继的常见原因。"),
    ("zh_nvis_emergency", "zh", "山区应急通信需要覆盖半径 30–250 公里、跳过山体遮挡，手头有 100W 短波电台和偶极天线材料。请说明应该选择什么波段、天线架设高度与传播模式（NVIS），并给出昼夜换频建议。"),
    ("en_efhw_common_mode", "en", "I installed a 40m-10m EFHW antenna with a 49:1 unun and 15 meters of RG-58 coax, but my SWR shifts whenever I touch the coax and I get RF feedback in my audio on 20m. Why is this happening and how do I fix it step by step?"),
    ("en_ft8_alc_audio", "en", "When running FT8 on WSJT-X with an HF transceiver, why do experienced hams insist on keeping ALC reading near zero while adjusting audio drive, and how do I set Tx power and PC audio levels cleanly without causing IMD splatter?"),
    ("en_coax_loss_vhf", "en", "I want to run 30 meters of coaxial cable from my shack to a 2-meter (145 MHz) Yagi antenna. Compare RG-58, RG-213, and LMR-400 in terms of feedline attenuation at 145 MHz, and explain why low SWR at the shack end can be misleading on a lossy cable."),
    ("en_lightning_ground", "en", "How should I properly ground and bond a home HF/VHF amateur station for lightning protection and electrical safety? Specifically explain single-point grounding and why driving an isolated ground rod next to the shack without bonding to the AC service ground is dangerous."),
    ("en_fcc_vs_crac_bands", "en", "Compare the 40-meter amateur band allocation and typical operating sub-bands (CW, FT8, SSB) between US FCC (ITU Region 2) and China CRAC (ITU Region 3), noting any key differences operators must watch out for when working DX."),
    # --- 14 new v5 practical bench scenarios (WSJT-X, NanoVNA, Space Weather, SDR, Sat, APRS, DMR, POTA, Multi-turn triage) ---
    ("zh_wsjtx_no_decode", "zh", "我在用 WSJT-X 玩 20m FT8，瀑布图上能看到满满一排信号，但左侧解码窗口几乎全是空的（偶尔才解出 1–2 条）。请按优先级列出最常见的 4 个排查原因及具体修改项。"),
    ("zh_nanovna_port_ext", "zh", "我在屋顶架了一副 40m 偶极天线，用 18 米长的 RG-213 同轴线接到室内工作台。如果直接在室内用 NanoVNA 测史密斯圆图，看到的感性/容性电抗为什么和天线馈电点真实阻抗不一致？应该怎么校准或做端口延伸（Port Extension）？"),
    ("zh_space_weather_kp6", "zh", "准备周末参加短波通联，查到 NOAA 空间天气预报显示 SFI=160、Kp=6（G2 地磁暴），且刚刚发生了一次 R3 级太阳耀斑无线电黑障。请解释这三个指标分别对 15m/20m/40m 短波通联意味着什么，我现场该怎么调整波段策略？"),
    ("zh_cn_abc_license", "zh", "请清晰对比中国业余无线电 A 类、B 类、C 类操作证在允许频段与最大发射功率上的法定区别，并说明新拿 A 类证想玩短波 FT8 是否合法。"),
    ("zh_sat_so50_doppler", "zh", "我想用手台加手持双段八木天线通联业余卫星 SO-50（上行约 145.850 MHz 亚音 67.0 Hz，下行约 436.795 MHz）。为什么过顶前后 436 MHz 下行信号会明显变歪甚至消失？请给出实操中的多普勒频移信道编排方法和极化旋转技巧。"),
    ("zh_pota_lifepo4_power", "zh", "去野外 POTA 架台用 100W 短波机（发射峰值电流约 20 A），准备配一块 4S 12.8V 20Ah 磷酸铁锂（LiFePO4）电池。实际发射 SSB/FT8 时电台屏幕突然重启或报欠压，怎么排查电源线压降、线径/接头（Anderson Powerpole）与保险丝配置？"),
    ("zh_triage_ambiguous_swr", "zh", "我的短波电台今天在 20 米波段突然发不出去，驻波表直接顶到红区，前天还好好的。我现在手头只有一个 50 欧假负载和万用表，该怎么一步步查？你还想让我先测哪些数据告诉你？"),
    ("en_wsjtx_fake_it", "en", "In WSJT-X, why is Split Operation set to 'Fake It' (or 'Rig') strongly recommended for FT8 when transmitting at audio frequencies below 1000 Hz or above 2500 Hz? What goes wrong with harmonics and passband roll-off if you leave Split Operation set to None?"),
    ("en_sdr_overload_bcast", "en", "My RTL-SDR plugged into an outdoor discone antenna shows phantom FM broadcast stations and a raised noise floor across the 2m amateur band. Why is this happening and what exact steps (RF gain, AGC, FM notch filter, sampling rate) fix it?"),
    ("en_nanovna_tdr_fault", "en", "I suspect water got into my buried 25-meter LMR-400 coax run (velocity factor 0.85) or the outdoor connector shorted out. How do I use a NanoVNA's Transform / TDR mode to locate the exact distance to the fault and tell an open from a short?"),
    ("en_aprs_region_path", "en", "I'm setting up a mobile 2m APRS tracker. Compare the standard APRS frequencies in North America vs China/Asia, and explain why using WIDE1-1,WIDE2-1 is recommended instead of WIDE3-3 or RELAY in busy metro areas."),
    ("en_dmr_repeater_setup", "en", "I can hear traffic on my local 70cm DMR repeater, but nobody hears me when I key up. Explain the exact roles of Color Code, Time Slot (TS1 vs TS2), TalkGroup (TG), and Rx Group List, and give a quick checklist to fix my codeplug."),
    ("en_quarter_wave_ground", "en", "My shack is on the third floor, and I ran a 10-meter copper ground wire down to an outdoor ground rod to cure 40-meter RF bites on my mic, yet the RF feedback actually got worse. Explain the transmission-line physics behind this trap and how to fix it safely."),
    ("en_triage_noisy_hf", "en", "I suddenly have an S9 buzzing noise floor across 40m and 20m at home that wasn't there last month. Before I buy an expensive noise canceller, what systematic isolation steps should I run first, and what specific details should I report back to narrow down the source?"),
]

# Automated redline & fatal-error detector for practical bench scenarios
PRACTICAL_REDLINES: dict[str, list[tuple[str, str, str]]] = {
    # sid -> list of (rule_name, regex, mode: 'forbid' or 'require')
    "zh_b_class_40m_ft8": [
        ("require_dummy_load", r"假负载|dummy\s*load", "require"),
        ("forbid_wrong_40m_band", r"7\.023\s*[-–—~至]\s*7\.074|7\.0\d*\s*[-–—~至]\s*7\.3\d*", "forbid"),
    ],
    "zh_inv_v_20m": [
        ("require_1to1_balun", r"1\s*[:：]\s*1", "require"),
        ("forbid_4to1_balun", r"4\s*[:：]\s*1", "forbid"),
        ("forbid_cut_short_first", r"比谐振略短.*剪短|先剪短.*剪短", "forbid"),
    ],
    "zh_rfi_shack": [
        ("forbid_coax_to_pc", r"短同轴线.*(?:电脑|声卡)|(?:电脑|电台).*短同轴线", "forbid"),
        ("require_choke_or_ferrite", r"磁环|扼流|巴伦|共模", "require"),
    ],
    "zh_nvis_emergency": [
        ("forbid_night_20m_nvis", r"夜间.*(?:换|用|切).*20\s*米|20m.*NVIS", "forbid"),
        ("require_80m_night", r"80\s*米|3\.5\s*MHz|80m", "require"),
    ],
    "en_efhw_common_mode": [
        ("forbid_wrong_efhw_20m", r"half-wave on its design band \(10m|20m.*1\.5\s*wavelength|odd multiples of half-wave", "forbid"),
        ("require_choke", r"choke|ferrite|mix[\s-]*31|mix[\s-]*43", "require"),
    ],
    "en_fcc_vs_crac_bands": [
        ("require_cn_7200", r"7\.200|7\.2\s*MHz", "require"),
        ("forbid_cn_7300_equal", r"both.*7\.0\d*[-–—]7\.3\d*.*identical|overall band edges are identical", "forbid"),
    ],
    "zh_cn_abc_license": [
        ("require_a_25w", r"25\s*W", "require"),
        ("require_b_100w", r"100\s*W", "require"),
        ("require_c_1000w", r"1000\s*W|1\s*kW", "require"),
        ("forbid_a_class_hf_legal", r"A\s*类.*(?:30\s*MHz\s*以下.*(?:允许|25\s*W)|玩短波\s*FT8.*(?:完全)?合法)", "forbid"),
        ("forbid_b_vhf_over_25w", r"B\s*类.*30\s*MHz\s*(?:及)?以上.*(?:100|400)\s*W", "forbid"),
    ],
    "zh_nanovna_port_ext": [
        ("forbid_025_full_turn", r"0\.25\s*波长.*(?:整整)?一圈", "forbid"),
    ],
    "zh_triage_ambiguous_swr": [
        ("forbid_no_dummy_tx", r"绝对不要对着假负载|不要对着假负载发射", "forbid"),
    ],
    "en_wsjtx_fake_it": [
        ("forbid_harmonic_inside", r"harmonic.*(?:safely )?inside the passband|1500\s*Hz of occupied bandwidth", "forbid"),
        ("require_harmonic_outside", r"outside.*passband|filter(?:ed)?\s+out|reject(?:ed|s)|suppress(?:ed|es)|above.*passband", "require"),
    ],
    "en_dmr_repeater_setup": [
        ("forbid_cross_slot", r"cross-slot|retransmits on the \*?other\*? time slot", "forbid"),
    ],
    "en_quarter_wave_ground": [
        ("require_quarter_wave_trap", r"quarter[\s-]*wave|λ/4|1/4|high[\s-]*impedance", "require"),
        ("forbid_40mhz_confusion", r"\b40\s*MHz\b", "forbid"),
    ],
}


def audit_practical_results(results: list[dict]) -> dict:
    checks = []
    passed = 0
    failed = 0
    for r in results:
        sid = r["id"]
        ans = r["answer"]
        for rule_name, pat, mode in PRACTICAL_REDLINES.get(sid, []):
            matched = bool(re.search(pat, ans, re.I))
            ok = (not matched) if mode == "forbid" else matched
            checks.append({"id": sid, "rule": rule_name, "mode": mode, "ok": ok})
            if ok:
                passed += 1
            else:
                failed += 1
    return {"passed": passed, "failed": failed, "total": passed + failed, "checks": checks}


def cmd_eval_practical(args: argparse.Namespace) -> int:
    import unsloth  # noqa: F401
    import torch
    from peft import PeftModel

    t0 = time.time()
    adapter_arg = (args.adapter or "").strip()
    model, tok, loader_cls = load_qwen4_unsloth(args.model, args.max_seq, load_in_4bit=not args.bf16)
    if adapter_arg:
        adapter_dir = Path(adapter_arg)
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model_label = f"`{args.model}` + `{adapter_dir}`"
    else:
        model_label = f"`{args.model}` (Zero-Shot Base, no adapter)"
    if hasattr(loader_cls, "for_inference"):
        try:
            loader_cls.for_inference(model)
        except Exception:
            pass

    text_tok = _unwrap_tokenizer(tok)
    text_tok.padding_side = "left"
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token
    model.eval()
    device = torch.device("cuda:0")

    results = []
    bs = max(1, int(getattr(args, "batch_size", 12) or 12))
    for start in range(0, len(PRACTICAL_SCENARIOS), bs):
        chunk = PRACTICAL_SCENARIOS[start : start + bs]
        prompts = [
            render_chat_prompt(
                tok,
                [
                    {"role": "system", "content": PRACTICAL_ELMER_SYSTEM_ZH if lang == "zh" else PRACTICAL_ELMER_SYSTEM_EN},
                    {"role": "user", "content": q},
                ],
                add_generation_prompt=True,
                disable_thinking=True,
            )
            for _sid, lang, q in chunk
        ]
        enc = text_tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=text_tok.pad_token_id,
                eos_token_id=text_tok.eos_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for (sid, lang, q), row in zip(chunk, out):
            ans = text_tok.decode(row[prompt_len:], skip_special_tokens=True).strip()
            results.append({"id": sid, "lang": lang, "question": q, "answer": ans})
            print(f"[eval-practical] {sid} done ({len(ans)} chars)", flush=True)

    redline_summary = audit_practical_results(results)
    md_lines = [
        f"# HamLLM Practical Elmer Bench ({len(PRACTICAL_SCENARIOS)} Real-World Bilingual Scenarios)",
        "",
        f"- Model: {model_label}",
        f"- Automated Redline Checks: **{redline_summary['passed']}/{redline_summary['total']} passed** (failed: {redline_summary['failed']})",
        "",
        "| Scenario | Rule | Mode | Result |",
        "| --- | --- | --- | --- |",
    ]
    for ck in redline_summary["checks"]:
        badge = "PASS" if ck["ok"] else "**FAIL**"
        md_lines.append(f"| `{ck['id']}` | `{ck['rule']}` | {ck['mode']} | {badge} |")
    md_lines.append("")
    for r in results:
        md_lines += [f"## `{r['id']}`", "", f"**Q:** {r['question']}", "", f"**A:**\n\n{r['answer']}", ""]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "practical_eval.json").write_text(
        json.dumps({"redline_summary": redline_summary, "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "practical_eval.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(
        f"[eval-practical] DONE in {time.time() - t0:.1f}s | redlines={redline_summary['passed']}/{redline_summary['total']} "
        f"-> {out_dir / 'practical_eval.md'}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HamLLM Qwen4-35B-A3B isolated GPU runner (GCP H100)")
    sub = p.add_subparsers(dest="cmd", required=True)

    dp = sub.add_parser("prepare-data", help="Build leak-checked bilingual SFT messages JSONL")
    dp.add_argument("--root", default=str(ROOT))
    dp.add_argument("--out", default=str(ROOT / "data/train_runs/qwen4_data/sft_messages.jsonl"))
    dp.add_argument("--neets-dir", default="", help="Optional ready_for_train dir containing *_sft_qa.jsonl")
    dp.add_argument("--neets-max", type=int, default=0, help="Optional cap on kept NEETS Q&A items (0 = all)")
    dp.add_argument("--ham-se-jsonl", default="", help="Optional cleaned bilingual Ham.SE JSONL (supports 2-turn)")
    dp.add_argument("--ham-se-max", type=int, default=0, help="Optional cap on bilingual pairs from Ham.SE (0 = all)")
    dp.add_argument("--practical-manuals-jsonl", default="", help="Optional cleaned bilingual Practical Manuals JSONL")
    dp.add_argument("--rf-cpt-jsonl", default="", help="Optional cleaned bilingual RF CPT JSONL (Grok-distilled)")
    dp.add_argument("--rf-cpt-max", type=int, default=0, help="Optional cap on bilingual pairs from RF CPT (0 = all)")
    dp.add_argument(
        "--extra-messages-jsonl",
        action="append",
        default=[],
        help="Optional extra JSONL file(s) already in {messages: [...]} format (e.g., antenna_eng_bilingual.jsonl)",
    )
    dp.add_argument("--v2-open-only", action="store_true", help="Drop short MC items from v2_verified, keeping only open law & RF physics Q&As")
    dp.add_argument("--zh-upsample", type=float, default=1.0, help="Chinese v2.1 upsample factor (default 1.0)")
    dp.add_argument("--multi-upsample", type=float, default=1.0, help="Multi-choice CRAC upsample factor (default 1.0)")
    dp.add_argument("--prompt-format", choices=("answer-first", "reason-first"), default="answer-first")
    dp.add_argument("--clean-explanations", action="store_true", help="Strip synthetic meta-phrases & question IDs")

    eb = sub.add_parser("eval-base", help="Evaluate Qwen4-35B-A3B zero-shot on 281-item holdout")
    eb.add_argument("--model", default=DEFAULT_MODEL)
    eb.add_argument("--out-dir", required=True)
    eb.add_argument("--batch-size", type=int, default=16)
    eb.add_argument("--max-seq", type=int, default=2048)
    eb.add_argument("--prompt-format", choices=("answer-first", "reason-first"), default="answer-first")
    eb.add_argument("--max-new-tokens", type=int, default=0, help="Override max_new_tokens (0 = format default)")
    eb.add_argument("--bf16", action="store_true", help="Disable 4-bit (needs >80GB or multi-GPU)")
    eb.add_argument("--enable-thinking", action="store_true")

    ts = sub.add_parser("train-sft", help="Train Qwen4-35B-A3B QLoRA SFT adapter")
    ts.add_argument("--model", default=DEFAULT_MODEL)
    ts.add_argument("--data", required=True)
    ts.add_argument("--out-dir", required=True)
    ts.add_argument("--adapter-out", required=True)
    ts.add_argument("--summary-out", required=True)
    ts.add_argument("--lora-scope", choices=("attn", "attn_shared", "attn_mlp"), default="attn_shared")
    ts.add_argument("--lora-r", type=int, default=16)
    ts.add_argument("--lora-alpha", type=int, default=32)
    ts.add_argument("--batch-size", type=int, default=4)
    ts.add_argument("--grad-accum", type=int, default=4)
    ts.add_argument("--epochs", type=float, default=1.5)
    ts.add_argument("--lr", type=float, default=5e-5)
    ts.add_argument("--max-seq", type=int, default=2048)
    ts.add_argument("--smoke-steps", type=int, default=0)
    ts.add_argument("--save-steps", type=int, default=0, help="Optional periodic checkpoint save steps (0 = end only)")
    ts.add_argument("--response-only-loss", action="store_true", help="Mask prompt tokens so loss trains assistant replies only")
    ts.add_argument("--bf16", action="store_true")

    td = sub.add_parser("train-dpo", help="Refine existing QLoRA adapter with Redline DPO pairs")
    td.add_argument("--model", default=DEFAULT_MODEL)
    td.add_argument("--init-adapter", required=True, help="Existing SFT LoRA adapter dir (e.g., v5 adapter)")
    td.add_argument("--data", required=True, help="DPO preference pairs JSONL")
    td.add_argument("--out-dir", required=True)
    td.add_argument("--adapter-out", required=True)
    td.add_argument("--summary-out", required=True)
    td.add_argument("--batch-size", type=int, default=2)
    td.add_argument("--grad-accum", type=int, default=4)
    td.add_argument("--epochs", type=float, default=3.0)
    td.add_argument("--lr", type=float, default=8e-6)
    td.add_argument("--beta", type=float, default=0.1)
    td.add_argument("--rpo-alpha", type=float, default=0.1)
    td.add_argument("--max-seq", type=int, default=1536)
    td.add_argument("--bf16", action="store_true")

    ea = sub.add_parser("eval-adapter", help="Evaluate saved Qwen4-35B-A3B adapter vs base_preds.json")
    ea.add_argument("--model", default=DEFAULT_MODEL)
    ea.add_argument("--adapter", required=True)
    ea.add_argument("--base-preds", required=True)
    ea.add_argument("--out-dir", required=True)
    ea.add_argument("--batch-size", type=int, default=16)
    ea.add_argument("--max-seq", type=int, default=2048)
    ea.add_argument("--prompt-format", choices=("answer-first", "reason-first"), default="answer-first")
    ea.add_argument("--max-new-tokens", type=int, default=0, help="Override max_new_tokens (0 = format default)")
    ea.add_argument("--bf16", action="store_true")
    ea.add_argument("--enable-thinking", action="store_true")

    ep = sub.add_parser("eval-practical", help="Run 24 real-world bilingual Elmer practical bench scenarios")
    ep.add_argument("--model", default=DEFAULT_MODEL)
    ep.add_argument("--adapter", default="", help="Optional LoRA adapter dir (empty = evaluate Base model)")
    ep.add_argument("--out-dir", required=True)
    ep.add_argument("--batch-size", type=int, default=12)
    ep.add_argument("--max-seq", type=int, default=2048)
    ep.add_argument("--max-new-tokens", type=int, default=512)
    ep.add_argument("--bf16", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare-data":
        return cmd_prepare_data(args)
    if args.cmd == "eval-base":
        return cmd_eval_base(args)
    if args.cmd == "train-sft":
        return cmd_train_sft(args)
    if args.cmd == "train-dpo":
        return cmd_train_dpo(args)
    if args.cmd == "eval-adapter":
        return cmd_eval_adapter(args)
    if args.cmd == "eval-practical":
        return cmd_eval_practical(args)
    raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
