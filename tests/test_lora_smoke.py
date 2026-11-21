"""CPU smoke test of the real training and eval code paths (round 10 #8).

Runs ``scripts/lora_train.py --cpu`` (plain PEFT, tiny random Qwen3) for 2
optimizer steps on real data/train records through the real guards, then
``scripts/lora_eval.py run --cpu`` generates on 2 holdout items per pool with
base and adapter. Needs torch/transformers/trl/peft/datasets; set
HAMLLM_ML_PYTHON to a Python that has them (see requirements-lora.txt), or run
pytest from such an environment. Skipped otherwise. Downloads a public tiny
model (~10 MB) on first run; no GPU, no paid API.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import holdout

ROOT = Path(__file__).resolve().parents[1]
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
CHECK = "import torch, transformers, trl, peft, datasets"

pytestmark = pytest.mark.slow


def _ml_python() -> str | None:
    cand = os.environ.get("HAMLLM_ML_PYTHON") or sys.executable
    ok = subprocess.run([cand, "-c", CHECK], capture_output=True).returncode == 0
    return cand if ok else None


@pytest.fixture(scope="module")
def ml_python():
    py = _ml_python()
    if not py:
        pytest.skip("ML deps missing; set HAMLLM_ML_PYTHON (see requirements-lora.txt)")
    return py


@pytest.fixture(scope="module")
def smoke_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke_root")
    (root / "data/train").mkdir(parents=True)
    kept, _ = holdout.filter_records(holdout.load_jsonl(ROOT / "data/verified/fcc_part97/open.jsonl"))
    rows = [r for r in kept if r["type"] == "exam"][:30] + [r for r in kept if r["type"] == "regulation"][:4]
    with (root / "data/train/smoke.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return root


def test_cpu_smoke_train_then_eval(ml_python, smoke_root, tmp_path):
    out = tmp_path / "run"
    start = str(int(time.time()) - 60)
    train = subprocess.run(
        [ml_python, str(ROOT / "scripts/lora_train.py"), "--cpu", "--model", TINY, "--root", str(smoke_root),
         "--start-time", start, "--smoke-steps", "2", "--max-seq", "512", "--out", str(out)],
        capture_output=True, text=True, timeout=900,
    )
    assert train.returncode == 0, train.stderr[-3000:]
    summary = json.loads(train.stdout.strip().splitlines()[-1])
    assert summary["global_step"] == 2
    assert summary["planned_steps"] <= summary["hard_step_cap"] <= 2 * summary["expected_steps"]
    assert summary["stopped"].startswith("step cap")
    assert (out / "adapter" / "adapter_config.json").exists()
    cfg = json.loads((out / "run_config.json").read_text())
    assert cfg["n_examples"] == 34 and cfg["n_mc"] == 30 and cfg["versions"]["trl"]

    if not (ROOT / "data/raw/crac-all.txt").exists():
        pytest.skip("CRAC raw absent; eval part of the smoke test needs it")
    ev = subprocess.run(
        [ml_python, str(ROOT / "scripts/lora_eval.py"), "run", "--cpu", "--model", TINY,
         "--adapter", str(out / "adapter"), "--smoke-per-pool", "2", "--batch-size", "4",
         "--out-dir", str(tmp_path / "eval")],
        capture_output=True, text=True, timeout=900,
    )
    assert ev.returncode == 0, ev.stderr[-3000:]
    res = json.loads((tmp_path / "eval" / "eval.json").read_text())
    assert res["smoke"] is True
    for pool in res["pools"].values():
        assert pool["base"]["n"] == pool["adapter"]["n"] == 2
    base = json.loads((tmp_path / "eval" / "base_preds.json").read_text())
    assert len(base) == 8 and all(isinstance(v, str) for v in base.values())
