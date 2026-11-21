"""Eval: strict data checks, shuffled prompts, per-pool report (round 10 #4, #5)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

import lora_eval as le
import lora_format as lf

ROOT = Path(__file__).resolve().parents[1]
CRAC_RAW = ROOT / "data/raw/crac-all.txt"
needs_crac = pytest.mark.skipif(not CRAC_RAW.exists(), reason="gitignored CRAC raw file absent")


def _items():
    items = []
    for pool, n in le.EXPECTED_N.items():
        for i in range(n):
            items.append({"id": f"{pool}-{i}", "pool": pool, "gold": "BC" if pool == "crac-2025" and i < 5 else "B",
                          "gold_official": "A", "multi": False, "choices": ["a", "b", "c", "d"]})
    return items


def test_missing_crac_raw_is_fatal(tmp_path):
    with pytest.raises(le.EvalDataError, match="CRAC"):
        le.load_eval_items(ROOT, crac_raw=tmp_path / "absent.txt")


def test_main_exits_nonzero_on_missing_data(tmp_path, capsys):
    preds = tmp_path / "p.json"
    preds.write_text("{}", encoding="utf-8")
    rc = le.main(["score", "--base-preds", str(preds), "--adapter-preds", str(preds),
                  "--crac-raw", str(tmp_path / "absent.txt"), "--out", str(tmp_path / "o.json")])
    assert rc == le.EXIT_DATA
    assert not (tmp_path / "o.json").exists()


def test_score_requires_both_prediction_files():
    with pytest.raises(SystemExit):
        le.main(["score", "--base-preds", "x.json"])


def test_pred_ids_must_match_items():
    items = _items()
    full = {it["id"]: "Answer: B" for it in items}
    missing = dict(full)
    missing.pop(items[0]["id"])
    with pytest.raises(le.EvalDataError, match="missing"):
        le.score_predictions(items, missing, full)
    extra = {**full, "intruder": "Answer: A"}
    with pytest.raises(le.EvalDataError, match="unexpected"):
        le.score_predictions(items, full, extra)


def test_validate_items_count_and_gold():
    spec = {"pools": {p: {"ids": [f"{p}-{i}" for i in range(n)]} for p, n in le.EXPECTED_N.items()}}
    items = _items()
    le.validate_items(items, spec)
    with pytest.raises(le.EvalDataError, match="expected"):
        le.validate_items(items[1:], spec)
    bad = [dict(it) for it in items]
    bad[3]["gold"] = ""
    with pytest.raises(le.EvalDataError, match="gold"):
        le.validate_items(bad, spec)
    swapped = [dict(it) for it in items]
    swapped[0]["id"] = "other"
    with pytest.raises(le.EvalDataError, match="differ"):
        le.validate_items(swapped, spec)


def test_report_per_pool_parse_failures_and_baselines():
    items = _items()
    base = {it["id"]: "Answer: B" for it in items}
    adapter = {it["id"]: "a dummy load" for it in items}  # unparseable → wrong + counted
    for it in items:
        if it["gold"] == "BC":
            base[it["id"]] = "答案：B、C"
    r = le.score_predictions(items, base, adapter)
    for name, n in le.EXPECTED_N.items():
        p = r["pools"][name]
        assert p["base"]["n"] == p["adapter"]["n"] == n
        assert p["base"]["accuracy"] == 1.0
        assert p["adapter"]["correct"] == 0 and p["adapter"]["parse_failures"] == n
        assert p["always_a_baseline"] == 0.0 and p["official_order_gold_a_share"] == 1.0
        assert "best_constant_letter_baseline" in p
    rep = le.format_report(r)
    for label in ("Technician", "General", "Extra", "CRAC"):
        assert f"| {label} |" in rep
    assert "Always-A" in rep and "unparsed" in rep
    assert le.NOTE_ZH in rep and le.NOTE_EN in rep
    assert r["decoding"] == le.DECODING and r["decoding"]["do_sample"] is False


@needs_crac
def test_real_holdout_items_complete_and_gold_remapped():
    items = le.load_eval_items(ROOT)
    assert Counter(it["pool"] for it in items) == Counter(le.EXPECTED_N)
    for it in items:
        off = {it["choices_official"]["ABCD".index(c)] for c in it["gold_official"]}
        new = {it["choices"]["ABCD".index(c)] for c in it["gold"]}
        assert off == new
        assert sorted(it["choices"]) == sorted(it["choices_official"])
    crac = [it for it in items if it["pool"] == "crac-2025"]
    assert sum(it["gold_official"] == "A" for it in crac) == 121
    # After re-layout no single letter dominates a pool.
    for pool in le.POOL_ORDER:
        sub = [it for it in items if it["pool"] == pool and not it["multi"]]
        top = Counter(it["gold"] for it in sub).most_common(1)[0][1]
        assert top <= len(sub) // 4 + 1
    # Deterministic: a second load gives identical prompts.
    again = le.load_eval_items(ROOT)
    assert [le.item_messages(a) for a in items] == [le.item_messages(b) for b in again]


@needs_crac
def test_generate_predictions_uses_shared_prompt_and_decoding():
    """Fake model/tokenizer: the prompt is the shared format and DECODING reaches generate()."""
    torch = pytest.importorskip("torch")
    items = le.smoke_subset(le.load_eval_items(ROOT), 1)
    seen = {}

    class Tok:
        pad_token = None
        eos_token = "<e>"
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
            seen.setdefault("kw", kw)
            seen.setdefault("msgs", []).append(msgs)
            return msgs[1]["content"]

        def __call__(self, prompts, **kw):
            class Enc(dict):
                def to(self, device):
                    return self
            return Enc(input_ids=torch.zeros((len(prompts), 3), dtype=torch.long))

        def decode(self, row, skip_special_tokens):
            return "Answer: B"

    class Model:
        def eval(self):
            return self

        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kw):
            seen["gen"] = {k: v for k, v in kw.items() if k in le.DECODING}
            return torch.zeros((kw["input_ids"].shape[0], 5), dtype=torch.long)

    preds = le.generate_predictions(Model(), Tok(), items, batch_size=2)
    assert set(preds) == {it["id"] for it in items}
    assert seen["gen"] == le.DECODING
    assert seen["kw"] == le.CHAT_TEMPLATE_KWARGS
    assert seen["msgs"][0] == lf.mc_messages(items[0]["question"], items[0]["choices"], multi=items[0]["multi"])
