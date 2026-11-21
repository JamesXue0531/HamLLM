"""固定留出测试集不得泄漏进训练语料 / Held-out exam items must not leak into training files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402


def _spec():
    return holdout.load_holdout()


def _keys(spec=None):
    return holdout.holdout_keys(spec or _spec())


def _open_ok(**extra):
    rec = {
        "id": "fcc-tech-NOTREAL-flash-open",
        "seed_id": "fcc-tech-NOTREAL",
        "source_id": "ZZZ99",
        "verified": True,
        "mode": "open",
        "question": "A unique training prompt about an invented circuit not in any official pool.",
    }
    rec.update(extra)
    return rec


def _train_tree(tmp_path: Path, records: list[dict], name: str = "train.jsonl") -> Path:
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True, exist_ok=True)
    path = train / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def test_committed_holdout_matches_builder():
    spec = _spec()
    rebuilt = holdout.build_holdout(random_seed=spec["random_seed"], fraction=spec["fraction"])
    assert spec["ids"] == rebuilt["ids"]
    assert spec["source_ids"] == rebuilt["source_ids"]
    assert spec["random_seed"] == 20261120
    assert spec["fraction"] == 0.10
    assert spec["version"] == "holdout_v1"


def test_holdout_is_about_ten_percent_per_pool():
    spec = _spec()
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
    exams = holdout.ncvec_exams()
    spec = _spec()
    for pool_name in ("ncvec-technician", "ncvec-general", "ncvec-extra"):
        rows = [r for r in exams if r["pool"] == pool_name]
        hold_ids = set(spec["pools"][pool_name]["ids"])
        by = {}
        for r in rows:
            by.setdefault(r["stratum"], []).append(r["id"])
        for stratum, ids in by.items():
            n_h = sum(1 for i in ids if i in hold_ids)
            assert n_h <= max(2, int(round(len(ids) * 0.10) + 1))
            assert n_h >= 1


def test_crac_inventory_is_ids_only():
    inv = json.loads(holdout.CRAC_IDS_PATH.read_text(encoding="utf-8"))
    assert inv["n"] == len(inv["items"]) == 1375
    ids = [it["source_id"] for it in inv["items"]]
    assert len(set(ids)) == 1375
    for it in inv["items"]:
        assert set(it) <= {"source_id", "section", "prefix"}
        assert it["source_id"].startswith("MC")
        for v in it.values():
            assert len(str(v)) <= 16


def test_leakage_checker_flags_holdout_and_generated_records(tmp_path, monkeypatch):
    spec = _spec()
    hid = spec["ids"][0]
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    leaking = train / "bad.jsonl"
    clean = train / "clean.jsonl"
    recs = [
        {**_open_ok(), "id": hid + "-flash-open", "seed_id": hid},
        _open_ok(),
        {**_open_ok(), "id": "cn-cracA-" + spec["pools"]["crac-2025"]["source_ids"][0] + "-flash-open",
         "source_id": spec["pools"]["crac-2025"]["source_ids"][0]},
    ]
    leaking.write_text(json.dumps(recs[0]) + "\n" + json.dumps(recs[2]) + "\n", encoding="utf-8")
    clean.write_text(json.dumps(recs[1]) + "\n", encoding="utf-8")
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    result = holdout.run_check(tmp_path, spec, crac_raw=tmp_path / "missing-crac.txt")
    assert result.ok is False
    assert len([i for i in result.issues if i["reason"] == "holdout_id"]) == 2
    assert all(str(i["file"]).endswith("bad.jsonl") for i in result.issues if i["reason"] == "holdout_id")
    clean_issues = holdout.check_file(clean, _keys(spec), holdout.ContentIndex())
    assert clean_issues == []


def test_filter_drops_holdout_records():
    spec = _spec()
    hid = spec["ids"][0]
    recs = [
        {**_open_ok(), "id": hid, "seed_id": hid},
        _open_ok(id="keep-me"),
    ]
    kept, dropped = holdout.filter_records(recs, _keys(spec), index=holdout.ContentIndex())
    assert dropped == 1 and len(kept) == 1 and kept[0]["id"] == "keep-me"


def test_filter_excludes_closed_book_records():
    recs = [
        _open_ok(id="keep-open"),
        {**_open_ok(), "id": "fcc-tech-NOTREAL-flash-closed", "mode": "closed"},
        {**_open_ok(), "id": "some-item-closed", "mode": "open"},  # closed-eval id
    ]
    kept, dropped = holdout.filter_records(recs, _keys(), index=holdout.ContentIndex())
    assert dropped == 2 and [r["id"] for r in kept] == ["keep-open"]


def test_filter_and_check_reject_unverified(tmp_path, monkeypatch):
    bad = _open_ok(id="keep-shape", verified=False)
    good = _open_ok(id="ok-verified")
    kept, dropped = holdout.filter_records([bad, good], _keys(), index=holdout.ContentIndex())
    assert dropped == 1 and kept[0]["id"] == "ok-verified"
    _train_tree(tmp_path, [bad])
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    result = holdout.run_check(tmp_path, crac_raw=tmp_path / "missing-crac.txt")
    assert result.ok is False
    assert any(i["reason"] == "unverified" for i in result.issues)


def test_check_fails_when_training_dir_is_empty(tmp_path, monkeypatch):
    (tmp_path / "data" / "train").mkdir(parents=True)
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    result = holdout.run_check(tmp_path, crac_raw=tmp_path / "missing-crac.txt")
    assert result.empty and result.ok is False and result.n_records == 0
    # 0-record jsonl is also empty
    _train_tree(tmp_path, [])
    result = holdout.run_check(tmp_path, crac_raw=tmp_path / "missing-crac.txt")
    assert result.empty and result.ok is False and result.n_records == 0


def test_repo_training_dir_is_empty_so_check_fails():
    """Until a real export is written, the pre-training gate must not pass vacuously."""
    result = holdout.run_check(crac_raw=Path("/nonexistent/crac-all.txt"))
    if not list(holdout.iter_training_files()):
        assert result.empty and result.ok is False
    else:
        assert result.n_records > 0


def test_paraphrase_suffix_and_embedded_source_id_are_caught():
    spec = _spec()
    src = spec["pools"]["crac-2025"]["source_ids"][0]
    rec = _open_ok(id=f"cn-cracA-{src}-para", seed_id=f"cn-cracA-{src}-para", source_id=None)
    # Drop source_id so only the rewritten id is available.
    rec.pop("source_id", None)
    rec.pop("seed_id", None)
    rec["id"] = f"cn-cracA-{src}-para"
    hits = holdout.leak_keys(rec, _keys(spec))
    assert hits, f"expected leak for cn-cracA-{src}-para, got {hits}"


def test_nested_meta_seed_id_and_parent_ids_list_are_caught():
    spec = _spec()
    hid = spec["ids"][0]
    src = spec["source_ids"][0]
    nested = _open_ok(id="rewrite-1")
    nested.pop("seed_id", None)
    nested.pop("source_id", None)
    nested["meta"] = {"seed_id": hid}
    listed = _open_ok(id="rewrite-2")
    listed.pop("seed_id", None)
    listed.pop("source_id", None)
    listed["parent_ids"] = [src, "unrelated"]
    keys = _keys(spec)
    assert holdout.leak_keys(nested, keys)
    assert holdout.leak_keys(listed, keys)
    issues = holdout.record_issues(nested, keys, holdout.ContentIndex(), 1, Path("x.jsonl"))
    assert any(i["reason"] == "holdout_id" for i in issues)


def test_lowercase_source_id_is_caught():
    spec = _spec()
    src = spec["pools"]["ncvec-technician"]["source_ids"][0]
    rec = _open_ok(id="rewritten-item", seed_id=None, source_id=src.casefold())
    rec["seed_id"] = "other-new-id"
    hits = holdout.leak_keys(rec, _keys(spec))
    assert src.casefold() in hits or holdout.normalize_id(src) in hits


def test_same_stem_new_id_is_caught_by_content_check():
    spec = _spec()
    # Official stem of a held-out NCVEC item, but a brand-new id.
    hid = spec["pools"]["ncvec-technician"]["ids"][0]
    seeds = {s["id"]: s for s in holdout.load_jsonl(holdout.NCVEC_SEEDS)}
    stem, choices = holdout.parse_ncvec_source_text(seeds[hid]["source_text"])
    assert stem
    rec = _open_ok(id="brand-new-id", seed_id="brand-new-id", source_id="ZZZ99", question=stem)
    index = holdout.build_content_index(spec, crac_raw=Path("/nonexistent/crac-all.txt"))
    leaks = holdout.content_leaks(rec, index)
    assert any(x["reason"] == "content_exact" for x in leaks)
    # Near-copy: official stem with a short prefix still shares an 8-gram.
    rec2 = _open_ok(id="brand-new-id-2", seed_id="brand-new-id-2", source_id="ZZZ99",
                    question="Please answer: " + stem)
    leaks2 = holdout.content_leaks(rec2, index)
    assert any(x["reason"] in {"content_exact", "content_ngram"} for x in leaks2)


def test_check_warns_when_crac_raw_is_absent(tmp_path, monkeypatch):
    _train_tree(tmp_path, [_open_ok()])
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    result = holdout.run_check(tmp_path, crac_raw=tmp_path / "missing-crac.txt")
    assert result.ok is True  # the one record is clean
    assert any("CRAC" in w and "未运行" in w for w in result.warnings)


def test_filter_of_official_open_jsonl_keeps_1362_verified_records():
    recs = holdout.load_jsonl(ROOT / "data/verified/fcc_part97/open.jsonl")
    kept, dropped = holdout.filter_records(recs)
    assert len(kept) == holdout.EXPECTED_OPEN_TRAIN_COUNT == 1362
    assert dropped == len(recs) - 1362
    assert all(r.get("verified") is True for r in kept)
    assert all(str(r.get("mode") or "").lower() != "closed" for r in kept)
    assert all(not holdout.is_closed_record(r) for r in kept)


def test_cli_skips_closed_jsonl(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "out.jsonl"
    # Do not write closed records even if the path is passed.
    closed = ROOT / "data/verified/fcc_part97/closed.jsonl"
    open_p = ROOT / "data/verified/fcc_part97/open.jsonl"
    rc = holdout.main(["filter", "--from", str(closed), "--from", str(open_p), "--to", str(dest)])
    assert rc == 0
    rows = holdout.load_jsonl(dest)
    assert len(rows) == 1362
    dest.unlink()
