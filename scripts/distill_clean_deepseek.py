#!/usr/bin/env python3
"""100% Open-License / Commercial-Safe Bilingual SFT Distiller using DeepSeek API (MIT teacher).

Designed to run standalone locally, on a cloud VM, or inside an online runner/bot
(requires only Python 3.10+ and `httpx`, plus `DEEPSEEK_API_KEY` env var).

Tasks:
  --task rf_cpt             416 chunks from ARMY ATP 6-02.53 + NEETS M10/11/12 + Wiki (PD + CC BY-SA)
  --task practical_manuals  291 chunks from WSJT-X + NOAA + CN Reg + Wiki (auto-skips PySDR NC!)
  --task ham_se             1,937 Tier-1 (+ optional 1,047 Tier-2) Ham.SE Q&As (CC BY-SA 4.0, w/ 2-turn)

Examples:
  # Dry-run token & cost estimate (spends $0):
  python scripts/distill_clean_deepseek.py --task all --dry-run

  # Run recommended hybrid (Ham.SE -> deepseek-flash, Manuals/CPT -> deepseek-v4-pro):
  export DEEPSEEK_API_KEY="sk-..."
  python scripts/distill_clean_deepseek.py --task rf_cpt --model deepseek-v4-pro --concurrency 24 --cap-usd 5.0
  python scripts/distill_clean_deepseek.py --task practical_manuals --model deepseek-v4-pro --concurrency 24 --cap-usd 4.0
  python scripts/distill_clean_deepseek.py --task ham_se --model deepseek-flash --concurrency 32 --cap-usd 3.5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import httpx
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Please install httpx first: pip install httpx") from exc

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://api.deepseek.com/chat/completions"

# Off-peak USD per 1M tokens (peak Mon-Fri 01-04 & 06-10 UTC is 2x)
OFFPEAK_PRICES = {
    "deepseek-flash": {"in_miss": 0.15, "in_hit": 0.003, "out": 0.60},
    "deepseek-v4-pro": {"in_miss": 0.66, "in_hit": 0.022, "out": 1.98},
    "deepseek-chat": {"in_miss": 0.15, "in_hit": 0.003, "out": 0.60},
}

SHARED_REDLINES = """【物理与法规零幻觉红线（严禁踩坑！）】
- 地区法规严格区分：中国（工信部 67/62 号令，ITU 3 区）40m 业余频段为 7.000–7.200 MHz（绝不能写成 7.0–7.3 MHz，美国 ITU 2 区才是 7.0–7.3 MHz）；80m 为 3.500–3.900 MHz；70cm 为 430–440 MHz；APRS 国内 144.640 MHz、北美 144.390 MHz。
- 中国操作证功率上限：A 类仅限 30–3000 MHz 指定频段 ≤ 25 W（严禁任何 30 MHz 以下短波发射！）；B 类 30 MHz 以下 ≤ 100 W、30 MHz 以上 ≤ 25 W；C 类 30 MHz 以下 ≤ 1000 W、30 MHz 以上 ≤ 25 W。美国独有规则必须在 en_user 和 zh_user 显式注明“在美国（FCC Part 97）”。
- 天馈与实操物理铁律：
  1) 倒 V / 半波偶极初始剪线必须留长（初始谐振偏低）再对称剪短/折返调高；120° 倒 V 馈阻 ~50–60 Ω 只用 1:1 电流巴伦（严禁推荐 4:1 巴伦）；
  2) EFHW 谐振在最低波段基频的整数倍半波（如 40m 基频对应 20m=1.0λ、15m=1.5λ、10m=2.0λ），无独立地网时共模扼流圈放在距 49:1 unun 约 0.05λ（~2–4 m）处而非紧贴 unun；
  3) WSJT-X FT8 带宽仅 ~50 Hz（连续高占空比，实操建议降额至 30%–50% 且 ALC 归零）；Split=Fake It 把音频搬到 1500–2000 Hz 目的是让 2 次谐波（3000–4000 Hz）落在 SSB 发射滤波器通带之外被滤除；
  4) 史密斯圆图每 0.5λ 旋转整整一圈（360°），0.25λ 旋转半圈（180°）；TDR 短路呈负脉冲、开路呈正脉冲；
  5) NVIS 白天主力 40m（7 MHz），夜间必须往下降频到 80m（3.5 MHz），严禁夜间 NVIS 切 20m；
  6) 排查高 SWR/RFI 第一步先接 50 Ω 假负载切分室内外故障；DMR 中继上下行永远同一时隙（非跨时隙）。
- 绝对禁止重复套话尾句与内部 ID：禁止在回答末尾加“记录日志/一次调一个变量/欢迎补充/注意当地法规”等万能收尾句，禁止出现任何 chunk_id / ham-se-XXX / Figure X / 如图 X。讲完最后一个技术动作立刻干脆结束。"""

PROMPT_MANUAL_CPT = f"""你是一位资深业余无线电老火腿（Elmer）兼射频与天线工程师。请把下面这段开源技术教材/野战手册/操作指南段落，提炼成 2～3 条可直接用于 SFT 微调的高含金量中英双语实战工程问答。

输出必须是严格 JSON 对象（禁止 Markdown 代码块）：
{{
  "items": [
    {{
      "keep": true,
      "drop_reason": "",
      "category": "antenna|transmission_line|propagation_nvis|rf_filter_matching|microwave_waveguide|modulation_rf|oscillator_pll|digital_modes|space_weather|cn_us_regulations|operating_emcomm|rf_safety",
      "en_user": "...",
      "en_assistant": "...",
      "zh_user": "...",
      "zh_assistant": "..."
    }}
  ]
}}

要求：
1. 拒绝名词解释闪卡，必须改写成真实火腿在架天线、调匹配、用 WSJT-X/NanoVNA、看 NOAA 空间天气、野外 NVIS 或排障时的具体场景问题。
2. en_assistant 150–300 词，zh_assistant 220–460 汉字；先给明确结论，再讲物理机制与带具体数值/步骤的实操方案。中文用地道火腿术语。
3. 若整段仅为目录、致谢、历史沿革或强依赖缺失插图无法自洽，返回 {{"items": [{{"keep": false, "drop_reason": "..."}}]}}。
{SHARED_REDLINES}"""

PROMPT_HAM_SE = f"""你是一位实战经验极丰富的业余无线电老火腿（Elmer）兼射频排障工程师。请把下面这条真实 Amateur Radio Stack Exchange 求助帖与高票回答，提炼为 1 条干净、去论坛水话的中英双语实战 SFT 对话。

输出必须是严格 JSON 对象（禁止 Markdown 代码块）：
{{
  "keep": true,
  "drop_reason": "",
  "category": "antenna|feedline_matching|troubleshooting|rfi_grounding|vhf_uhf_repeater|digital_modes|sdr_receiver|rf_circuit_diy|operating_portable|regulations|power_safety",
  "is_multiturn": false,
  "en_user": "...",
  "en_assistant": "...",
  "en_user_2": "",
  "en_assistant_2": "",
  "zh_user": "...",
  "zh_assistant": "...",
  "zh_user_2": "",
  "zh_assistant_2": ""
}}

要求：
1. 若原帖依赖缺失图片/电路图、为纯站点规则帖或回答不可靠，设 "keep": false 并写明 drop_reason。
2. 对属于“现场排障 / 天线调谐 / 打不开中继 / RFI 查干扰 / 条件不全选型”的条目（约 40%），设 "is_multiturn": true 且 4 个 *_2 字段全部非空：第 1 轮给最可能根因排序 + 关键隔离测试（如假负载/扫频）并追问 1～2 个实测读数；第 2 轮用户报出具体实测读数，老火腿据此一锤定音给根治方案。其余条目设 "is_multiturn": false 且 4 个 *_2 字段为空字符串。
3. 去论坛寒暄，绝不出现 "Stack Exchange / accepted answer / OP / 原帖" 等元话术。
{SHARED_REDLINES}"""

ID_LEAK_RE = re.compile(r"__p\d+|ham-se-\d+|prac-[A-Za-z]|chunk_id|数据块|蒸馏记录", re.I)


def clean_reply_text(text: str, is_zh: bool) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    splitter = (lambda t: [x.strip() for x in re.split(r"(?<=[。！？])", t) if x.strip()]) if is_zh else (
        lambda t: [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]
    )
    joiner = "" if is_zh else " "
    out = []
    for sent in splitter(s):
        if ID_LEAK_RE.search(sent):
            continue
        if out and out[-1] == sent:
            continue
        out.append(sent)
    return joiner.join(out).strip()


def load_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    env_file = ROOT / ".env"
    if env_file.is_file():
        for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln.startswith("DEEPSEEK_API_KEY="):
                return ln.split("=", 1)[1].strip().strip("\"'")
    return ""


def parse_json_obj(raw: str) -> dict:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def load_task_inputs(
    task: str,
    include_se_tier2: bool,
    include_pysdr: bool,
    input_root: str = "",
    out_dir_arg: str = "",
) -> tuple[list[dict], Path, str]:
    # Support both repo layout (data/raw/...) and flat Google Drive bundle (script sibling dirs)
    script_dir = Path(__file__).resolve().parent
    if input_root:
        raw_root = Path(input_root)
    elif (script_dir / "rf_cpt_for_grok").is_dir():
        raw_root = script_dir
    else:
        raw_root = ROOT / "data" / "raw"

    if out_dir_arg:
        out_dir = Path(out_dir_arg)
    elif (script_dir / "rf_cpt_for_grok").is_dir():
        out_dir = script_dir.parent / "deepseek_open_v1"
    else:
        out_dir = ROOT / "data" / "verified" / "deepseek_open_v1"

    if task == "rf_cpt":
        files = sorted((raw_root / "rf_cpt_for_grok").glob("rf_cpt_batch_*.jsonl"))
        rows = [json.loads(l) for p in files for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return rows, out_dir / "rf_cpt_deepseek.jsonl", "chunk"
    if task == "practical_manuals":
        files = sorted((raw_root / "practical_manuals_for_grok").glob("practical_manual_batch_*.jsonl"))
        rows = [json.loads(l) for p in files for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not include_pysdr:
            rows = [r for r in rows if r.get("domain") != "pysdr_hands_on"]
        return rows, out_dir / "practical_manuals_deepseek.jsonl", "chunk"
    if task == "ham_se":
        rows = [
            json.loads(l)
            for l in (raw_root / "ham_stackexchange" / "ham_se_qa_raw.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        if include_se_tier2:
            t2_files = sorted((raw_root / "ham_se_tier2_for_grok").glob("ham_se_tier2_batch_*.jsonl"))
            seen = {r["id"] for r in rows}
            for p in t2_files:
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        r = json.loads(l)
                        if r["id"] not in seen:
                            seen.add(r["id"])
                            rows.append(r)
        return rows, out_dir / "ham_se_deepseek.jsonl", "se"
    raise ValueError(f"Unknown task: {task}")


def build_user_msg(row: dict, mode: str) -> str:
    if mode == "chunk":
        return (
            f"Domain: {row.get('domain', '')} | Source: {row.get('source_file', '')} | Lang: {row.get('lang', 'en')}\n\n"
            f"[Technical Passage]\n{row['text']}"
        )
    ru = row.get("runner_up_answer")
    ru_txt = f"\n\n[Additional High-Vote Answer (Score {ru['score']})]\n{ru['text']}" if ru else ""
    return (
        f"Tags: {', '.join(row.get('tags') or [])} | Q-Score: {row.get('q_score', 0)} | A-Score: {row.get('a_score', 0)}\n\n"
        f"[Title]\n{row['title']}\n\n[Question]\n{row['question_body']}\n\n[Top Answer]\n{row['answer_body']}{ru_txt}"
    )


def run_task(args: argparse.Namespace, task: str) -> None:
    rows, out_path, mode = load_task_inputs(
        task, args.include_se_tier2, args.include_pysdr, args.input_root, args.out_dir
    )
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    key_field = "chunk_id" if mode == "chunk" else "id"
    done_keys: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_keys.add(str(json.loads(ln).get(key_field) or ""))
                except Exception:
                    pass

    todo = [r for r in rows if str(r[key_field]) not in done_keys]
    sys_prompt = PROMPT_MANUAL_CPT if mode == "chunk" else PROMPT_HAM_SE
    prices = OFFPEAK_PRICES.get(args.model, OFFPEAK_PRICES["deepseek-flash"])
    est_in = sum((len(sys_prompt) + len(build_user_msg(r, mode))) // 3 for r in todo)
    est_out = len(todo) * (2000 if mode == "chunk" else 1200)
    est_usd = (est_in / 1e6) * prices["in_miss"] + (est_out / 1e6) * prices["out"]
    print(
        f"[{task}] model={args.model} total={len(rows)} done={len(done_keys)} todo={len(todo)} "
        f"| est_in={est_in:,} est_out={est_out:,} est_offpeak_usd=${est_usd:.2f} (cap=${args.cap_usd:.2f})",
        flush=True,
    )
    if args.dry_run or not todo:
        return

    api_key = load_api_key()
    if not api_key:
        raise SystemExit("Missing DEEPSEEK_API_KEY in environment or .env")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stop_ev = threading.Event()
    totals = {"in_miss": 0, "in_hit": 0, "out": 0, "done": 0, "kept_rows": 0, "err": 0}
    t0 = time.time()

    def _cost() -> float:
        return (
            (totals["in_miss"] / 1e6) * prices["in_miss"]
            + (totals["in_hit"] / 1e6) * prices["in_hit"]
            + (totals["out"] / 1e6) * prices["out"]
        )

    client = httpx.Client(
        timeout=httpx.Timeout(120.0, connect=20.0),
        limits=httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )

    def _worker(row: dict) -> None:
        if stop_ev.is_set():
            return
        user_msg = build_user_msg(row, mode)
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.25,
            "max_tokens": 3600 if mode == "chunk" else 2400,
            "response_format": {"type": "json_object"},
        }
        last_err = None
        for attempt in range(4):
            if stop_ev.is_set():
                return
            try:
                resp = client.post(API_URL, json=payload)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                data = parse_json_obj(content)
                usage = body.get("usage") or {}
                hit_t = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
                miss_t = int(usage.get("prompt_cache_miss_tokens", 0) or max(0, int(usage.get("prompt_tokens", 0)) - hit_t))
                out_t = int(usage.get("completion_tokens", 0) or 0)

                out_records: list[dict] = []
                if mode == "chunk":
                    items = data.get("items") if isinstance(data.get("items"), list) else []
                    for idx, it in enumerate(items, 1):
                        if not isinstance(it, dict):
                            continue
                        keep = bool(it.get("keep", True))
                        eu = str(it.get("en_user") or "").strip()
                        ea = clean_reply_text(str(it.get("en_assistant") or ""), is_zh=False)
                        zu = str(it.get("zh_user") or "").strip()
                        za = clean_reply_text(str(it.get("zh_assistant") or ""), is_zh=True)
                        if keep and (len(ea.split()) < 45 or len(za) < 80 or not eu or not zu):
                            keep = False
                        out_records.append(
                            {
                                "id": f"ds-{task}-{row['chunk_id']}-{idx}",
                                "chunk_id": row["chunk_id"],
                                "source_file": row.get("source_file", ""),
                                "domain": row.get("domain", ""),
                                "teacher_model": args.model,
                                "keep": keep,
                                "drop_reason": str(it.get("drop_reason") or ""),
                                "category": str(it.get("category") or "other"),
                                "en_user": eu if keep else "",
                                "en_assistant": ea if keep else "",
                                "zh_user": zu if keep else "",
                                "zh_assistant": za if keep else "",
                            }
                        )
                    if not out_records:
                        out_records.append({"id": f"ds-{task}-{row['chunk_id']}-0", "chunk_id": row["chunk_id"], "keep": False, "drop_reason": "empty_items"})
                else:
                    keep = bool(data.get("keep", True))
                    eu = str(data.get("en_user") or "").strip()
                    ea = clean_reply_text(str(data.get("en_assistant") or ""), is_zh=False)
                    zu = str(data.get("zh_user") or "").strip()
                    za = clean_reply_text(str(data.get("zh_assistant") or ""), is_zh=True)
                    eu2 = str(data.get("en_user_2") or "").strip()
                    ea2 = clean_reply_text(str(data.get("en_assistant_2") or ""), is_zh=False)
                    zu2 = str(data.get("zh_user_2") or "").strip()
                    za2 = clean_reply_text(str(data.get("zh_assistant_2") or ""), is_zh=True)
                    is_mt = bool(data.get("is_multiturn")) and bool(eu2 and ea2 and zu2 and za2)
                    if keep and (len(ea.split()) < 40 or len(za) < 70 or not eu or not zu):
                        keep = False
                    out_records.append(
                        {
                            "id": row["id"],
                            "source": "ham.stackexchange.com",
                            "license": "CC-BY-SA-4.0",
                            "teacher_model": args.model,
                            "keep": keep,
                            "drop_reason": str(data.get("drop_reason") or ""),
                            "category": str(data.get("category") or "other"),
                            "is_multiturn": is_mt if keep else False,
                            "en_user": eu if keep else "",
                            "en_assistant": ea if keep else "",
                            "en_user_2": eu2 if (keep and is_mt) else "",
                            "en_assistant_2": ea2 if (keep and is_mt) else "",
                            "zh_user": zu if keep else "",
                            "zh_assistant": za if keep else "",
                            "zh_user_2": zu2 if (keep and is_mt) else "",
                            "zh_assistant_2": za2 if (keep and is_mt) else "",
                        }
                    )

                with lock:
                    totals["in_miss"] += miss_t
                    totals["in_hit"] += hit_t
                    totals["out"] += out_t
                    totals["done"] += 1
                    totals["kept_rows"] += sum(1 for r in out_records if r.get("keep"))
                    with out_path.open("a", encoding="utf-8") as f:
                        for rec in out_records:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cur_usd = _cost()
                    if totals["done"] % 20 == 0 or totals["done"] == len(todo):
                        print(
                            f"[{task}] {totals['done']}/{len(todo)} kept={totals['kept_rows']} err={totals['err']} "
                            f"hit={totals['in_hit']:,} miss={totals['in_miss']:,} out={totals['out']:,} "
                            f"est_usd=${cur_usd:.3f} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                    if cur_usd >= args.cap_usd:
                        print(f"[{task}] Reached budget cap ${cur_usd:.2f} >= ${args.cap_usd:.2f}, stopping.", flush=True)
                        stop_ev.set()
                return
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))

        with lock:
            totals["err"] += 1
            print(f"[{task}] ERROR on {row[key_field]}: {last_err!r}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(_worker, todo))
    client.close()

    # Export keep_only convenience file alongside full output
    keep_only_path = out_path.with_name(out_path.stem + "_keep_only.jsonl")
    all_lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept_lines = [r for r in all_lines if r.get("keep")]
    with keep_only_path.open("w", encoding="utf-8") as f:
        for r in kept_lines:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "task": task,
        "model": args.model,
        "out_all": str(out_path),
        "out_keep_only": str(keep_only_path),
        "kept_pairs": len(kept_lines),
        "errors": totals["err"],
        "tokens": {"in_hit": totals["in_hit"], "in_miss": totals["in_miss"], "out": totals["out"]},
        "estimated_offpeak_usd": round(_cost(), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Commercial-safe DeepSeek (MIT) bilingual SFT distiller")
    ap.add_argument("--task", choices=("rf_cpt", "practical_manuals", "ham_se", "all"), required=True)
    ap.add_argument("--model", default="deepseek-flash", help="deepseek-flash or deepseek-v4-pro")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--cap-usd", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on input rows (0 = all)")
    ap.add_argument("--include-se-tier2", action="store_true", help="Also include 1,047 Tier-2 Ham.SE posts")
    ap.add_argument("--include-pysdr", action="store_true", help="Include PySDR chunks (CC BY-NC-SA 4.0; default excluded for commercial safety)")
    ap.add_argument("--input-root", default="", help="Optional folder containing rf_cpt_for_grok/, practical_manuals_for_grok/, ham_stackexchange/")
    ap.add_argument("--out-dir", default="", help="Optional output folder for distilled JSONLs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tasks = ["rf_cpt", "practical_manuals", "ham_se"] if args.task == "all" else [args.task]
    for t in tasks:
        run_task(args, t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
