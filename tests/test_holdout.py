"""固定留出测试集不得泄漏进训练语料 / Held-out exam items must not leak into training files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402


def test_committed_holdout_matches_builder():
    spec = holdout.load_holdout()
    rebuilt = holdout.build_holdout(random_seed=spec["random_seed"], fraction=spec["fraction"])
    assert spec["ids"] == rebuilt["ids"]
    assert spec["source_ids"] == rebuilt["source_ids"]
    assert spec["random_seed"] == 20261120
    assert spec["fraction"] == 0.10
    assert spec["version"] == "holdout_v1"


def test_holdout_is_about_ten_percent_per_pool():
    spec = holdout.load_holdout()
    expected = {
        "ncvec-technician": (409, 41),
        "ncvec-general": (423, 42),
        "ncvec-extra": (599, 60),
        "crac-2025": (1375, 138),
    }
    total = 0
    for name, (n_pool, n_hold) in expected.items():
        pool = spec["pools"][name]
        assert pool["n_pool"] == n_pool
        assert pool["n_holdout"] == n_hold
        assert pool["n_holdout"] == len(pool["ids"]) == len(pool["source_ids"])
        assert abs(n_hold / n_pool - 0.10) < 0.002
        total += n_hold
    assert len(spec["ids"]) == total == len(set(spec["ids"]))
    assert len(spec["source_ids"]) == total


def test_holdout_is_stratified():
    # Every NCVEC subelement with at least one item contributes at least one holdout
    # when floor(n*0.1) or the remainder gives it a seat; with ~11-item subelements
    # the allocation is 1 or 2. Check no subelement is over-sampled above 2 for NCVEC.
    exams = holdout.ncvec_exams()
    spec = holdout.load_holdout()
    for pool_name in ("ncvec-technician", "ncvec-general", "ncvec-extra"):
        rows = [r for r in exams if r["pool"] == pool_name]
        hold_ids = set(spec["pools"][pool_name]["ids"])
        by = {}
        for r in rows:
            by.setdefault(r["stratum"], []).append(r["id"])
        for stratum, ids in by.items():
            n_h = sum(1 for i in ids if i in hold_ids)
            assert n_h <= max(2, int(round(len(ids) * 0.10) + 1))
            assert n_h >= 1  # all current subelements are large enough to get a seat


def test_crac_inventory_is_ids_only():
    inv = json.loads(holdout.CRAC_IDS_PATH.read_text(encoding="utf-8"))
    assert inv["n"] == len(inv["items"]) == 1375
    ids = [it["source_id"] for it in inv["items"]]
    assert len(set(ids)) == 1375
    for it in inv["items"]:
        assert set(it) <= {"source_id", "section", "prefix"}
        assert it["source_id"].startswith("MC")
        # No official stem or choice text.
        for v in it.values():
            assert len(str(v)) <= 16


def test_leakage_checker_flags_holdout_and_generated_records(tmp_path, monkeypatch):
    spec = holdout.load_holdout()
    hid = spec["ids"][0]
    src = spec["source_ids"][0]
    # Point the training glob at a temp tree.
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    leaking = train / "bad.jsonl"
    clean = train / "clean.jsonl"
    recs = [
        {"id": hid + "-flash-open", "seed_id": hid, "answer": "generated from holdout"},
        {"id": "ok-1", "seed_id": "fcc-tech-NOTREAL", "source_id": "ZZZ99"},
        {"id": "cn-cracA-" + spec["pools"]["crac-2025"]["source_ids"][0] + "-flash-open",
         "source_id": spec["pools"]["crac-2025"]["source_ids"][0]},
    ]
    leaking.write_text(json.dumps(recs[0]) + "\n" + json.dumps(recs[2]) + "\n", encoding="utf-8")
    clean.write_text(json.dumps(recs[1]) + "\n", encoding="utf-8")
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    leaks = holdout.check_training(tmp_path, spec)
    assert len(leaks) == 2
    assert all(x["file"].endswith("bad.jsonl") for x in leaks)
    # A clean file in the same tree is not listed.
    assert holdout.check_file(clean, holdout.holdout_keys(spec)) == []


def test_repo_training_dir_has_no_holdout_leak():
    leaks = holdout.check_training()
    assert leaks == []


def test_filter_drops_holdout_records():
    spec = holdout.load_holdout()
    hid = spec["ids"][0]
    recs = [
        {"id": hid, "seed_id": hid},
        {"id": "keep-me", "seed_id": "fcc-tech-NOTREAL", "source_id": "ZZZ99"},
    ]
    kept, dropped = holdout.filter_records(recs, holdout.holdout_keys(spec))
    assert dropped == 1 and len(kept) == 1 and kept[0]["id"] == "keep-me"
