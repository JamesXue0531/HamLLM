#!/usr/bin/env python3
"""Re-score existing generation records locally (no API calls)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (  # noqa: E402
    ALL_PATH, FLASH_PATH, PRO_PATH, SEEDS_PATH, VERIFIED_DIR, load_jsonl, write_jsonl,
)
from run_pilot import (  # noqa: E402
    assemble_record, gold_agrees, numeric_checks, spice_check, python_spice_agree, write_report,
)


def main() -> int:
    seeds = {s["id"]: s for s in load_jsonl(SEEDS_PATH)}
    records = load_jsonl(ALL_PATH)
    cost = json.loads((VERIFIED_DIR / "cost.json").read_text())
    updated = []
    for r in records:
        seed = seeds[r["seed_id"]]
        # Rebuild verdicts from stored generation + existing judge fields
        dummy_gen = {
            "question": r.get("question"),
            "answer": r.get("answer"),
            "explanation": r.get("explanation"),
            "netlist": r.get("netlist"),
        }
        v = r.get("verdicts") or {}
        dummy_judge = {
            # Overall model verdict is ignored by assemble_record; steps are authoritative.
            "verdict": v.get("model_overall_ignored", {}).get("verdict") if isinstance(v.get("model_overall_ignored"), dict) else v.get("cross_model", "unsure"),
            "fabrication": v.get("fabrication", False),
            "notes": v.get("notes", ""),
            "steps": v.get("judge_steps") or v.get("steps") or [],
            "final_correct": v.get("judge_final_correct"),
            "explanation_error": v.get("judge_explanation_error"),
        }
        new = assemble_record(
            seed,
            r["generator_model"],
            dummy_gen,
            dummy_judge,
            r.get("latency_ms_generate") or 0,
            r.get("latency_ms_judge") or 0,
        )
        # Keep original judge notes only in addition to new scorer notes
        updated.append(new)
    write_jsonl(ALL_PATH, updated)
    write_jsonl(FLASH_PATH, [r for r in updated if r["generator_model"] == "deepseek-flash"])
    write_jsonl(PRO_PATH, [r for r in updated if r["generator_model"] == "deepseek-v4-pro"])
    write_report(list(seeds.values()), updated, cost)
    # Annotate that this table was re-scored locally
    from common import RESULTS_PATH
    md = RESULTS_PATH.read_text(encoding="utf-8")
    note = (
        "\n**核验更正 Scoring correction：** 第一轮本地 ngspice 探针在部分电路上接错（例如在电压源节点上看频响，"
        "或把匹配网络的电压当成阻抗），导致电路核验通过率偏低。上表已用同一批模型输出在本地重算，**没有重新调用 API**。\n"
        "**Scoring correction:** The first local ngspice pass used the wrong probe on some circuits "
        "(for example looking at the voltage-source node, or treating a source voltage as Zin). "
        "The table above was recomputed locally from the same model outputs; **no API calls were repeated**.\n"
    )
    # insert after hard-cap line
    needle = "**硬顶 Hard cap：**"
    i = md.find(needle)
    if i >= 0:
        j = md.find("\n", i)
        md = md[: j + 1] + note + md[j + 1 :]
        RESULTS_PATH.write_text(md, encoding="utf-8")
        Path("/workspace/hamllm/reports/RESULTS.md").write_text(md, encoding="utf-8")
    print(f"reverified {len(updated)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
