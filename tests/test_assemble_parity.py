"""三份 assemble 的判定必须一致 / All three assemble() copies must agree on the verdict.

Guards the refactor that moves shared verdict logic into common.py
(code review round 2, data/fcc-part97). Offline only.
为把判定逻辑合并到 common.py 的重构加保护：同样的输入，三个脚本的判定必须一致。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_jsonl, SEEDS_PATH, VERIFIED_DIR  # noqa: E402
import run_pilot  # noqa: E402
import run_round2  # noqa: E402
import run_fcc_part97  # noqa: E402

SEEDS = {s["id"]: s for s in load_jsonl(SEEDS_PATH)}
R2 = {}
for name in ("open.jsonl", "closed.jsonl"):
    for r in load_jsonl(VERIFIED_DIR / "round2" / name):
        R2[r["id"]] = r

REC_IDS = ["ckt-bias-17-flash-closed", "ckt-oscillator-13-flash-closed"]


def _inputs(rec_id):
    rec = R2[rec_id]
    gen = {k: rec.get(k) for k in ("question", "answer", "explanation", "netlist")}
    return SEEDS[rec["seed_id"]], gen, rec["verdicts"]["judge_steps"]


def _variants(steps):
    return {
        "real_steps": {"steps": steps},
        "none": None,
        "empty": {},
        "fabrication_flag": {"fabrication": True, "steps": steps},
        "one_step_fail": {"steps": list(steps) + [{"step": "x", "verdict": "fail", "reason": "bad"}]},
        "one_step_unsure": {"steps": list(steps) + [{"step": "x", "verdict": "unsure"}]},
        "missing_verdict": {"steps": [{"step": "x"}]},
    }


def _run_all(seed, gen, judge):
    out = {
        "pilot": run_pilot.assemble_record(copy.deepcopy(seed), "deepseek-v4-pro", dict(gen), copy.deepcopy(judge), 0, 0),
        "round2": run_round2.assemble(copy.deepcopy(seed), dict(gen), copy.deepcopy(judge), "closed", 0, 0),
        "fcc": run_fcc_part97.assemble(copy.deepcopy(seed), dict(gen), copy.deepcopy(judge), "closed", 0, 0),
    }
    return {k: (v["verdicts"]["cross_model"], v["verified"]) for k, v in out.items()}


CASES = [(r, v) for r in REC_IDS for v in _variants([{}]).keys()]


@pytest.mark.parametrize("rec_id,variant", CASES, ids=[f"{r}:{v}" for r, v in CASES])
def test_three_assembles_agree(rec_id, variant):
    seed, gen, steps = _inputs(rec_id)
    judge = _variants(steps)[variant]
    res = _run_all(seed, gen, judge)
    assert len(set(res.values())) == 1, res


@pytest.mark.parametrize("judge_kind", ["real_steps", "none"])
def test_fake_part97_citation_fails_in_all_three(judge_kind):
    seed, gen, steps = _inputs("ckt-bias-17-flash-closed")
    gen = dict(gen)
    gen["explanation"] = (gen["explanation"] or "") + " See 47 CFR 97.999z."
    judge = _variants(steps)[judge_kind]
    res = _run_all(seed, gen, judge)
    assert all(not verified for _, verified in res.values()), res
    assert len(set(res.values())) == 1, res
