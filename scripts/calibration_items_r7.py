"""第 7 轮校准用例 / Round-7 calibration items (no network).

Reads the probe files read-only through their syntax tree (they are never
executed or modified): review_probe_r6.py (代码评审), probe_r5_regulation.py and
probe_r6_regulation.py (测试工程师). Adds our regression negatives / equivalents,
the six manually confirmed bad real records, and the real Part 97 records the
rules currently pass.

Each item: id, group (counterexample | known_good | real), source, seed (dict
for score_record), answer, explanation.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_jsonl  # noqa: E402

PROBES = {
    "review_r6": Path("/workspace/review_probe_r6.py"),
    "probe_r5": Path("/workspace/probe_r5_regulation.py"),
    "probe_r6": Path("/workspace/probe_r6_regulation.py"),
}
_CJK = __import__("re").compile(r"[\u4e00-\u9fff]")


def synthetic_seed(official: str) -> dict:
    """Same seed shape the probes use (review_probe_r6.seed)."""
    s = {"id": "fcc-part97-97.999-test", "type": "regulation", "pool": "part97", "source_id": "97.999",
         "source_text": "§ 97.999 Test.\n" + official, "gold_answer": official, "gold_values": {}}
    if _CJK.search(official):
        s["source_text"] = official
    return s


def _tree(name: str) -> ast.Module:
    return ast.parse(PROBES[name].read_text(encoding="utf-8"))


def _assign(tree: ast.Module, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def review_r6_items() -> list[dict]:
    out = []
    for i, (o, a, e) in enumerate(_assign(_tree("review_r6"), "cases")):
        out.append({"id": f"review_r6-{i:02d}", "group": "counterexample" if e else "known_good",
                    "source": "review_probe_r6", "seed": synthetic_seed(o), "answer": a, "explanation": ""})
    return out


def probe_r6_items() -> list[dict]:
    tree = _tree("probe_r6")
    texts = {"EN": _assign(tree, "EN"), "ZH": _assign(tree, "ZH")}
    out, n = [], 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run"
                and len(node.args) == 3 and isinstance(node.args[0], ast.Name)):
            off = texts[node.args[0].id]
            exp = ast.literal_eval(node.args[1])
            for a in ast.literal_eval(node.args[2]):
                out.append({"id": f"probe_r6-{n:02d}", "group": "counterexample" if exp == "fail" else "known_good",
                            "source": "probe_r6_regulation", "seed": synthetic_seed(off), "answer": a,
                            "explanation": ""})
                n += 1
    return out


def probe_r5_items(seeds: dict) -> list[dict]:
    tree = _tree("probe_r5")
    out, n = [], 0
    for node in tree.body:
        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.List):
            continue
        try:
            rows = ast.literal_eval(node.iter)
        except ValueError:
            continue
        body = ast.unparse(node.body[0]) if node.body else ""
        if body.startswith("swap(*a"):
            bad = "expect_bad=False" not in body
            for sid, a, b in rows:
                seed = seeds["fcc-part97-" + sid]
                g = seed["gold_answer"]
                if a not in g:
                    continue
                out.append({"id": f"probe_r5-{n:02d}", "group": "counterexample" if bad else "known_good",
                            "source": "probe_r5_regulation", "seed": seed, "answer": g.replace(a, b, 1),
                            "explanation": "", "note": f"{sid}: {a!r}->{b!r}"})
                n += 1
        elif "sc(sid, a)" in body:
            for sid, a in rows:
                out.append({"id": f"probe_r5-{n:02d}", "group": "known_good", "source": "probe_r5_regulation",
                            "seed": seeds["fcc-part97-" + sid], "answer": a, "explanation": "",
                            "note": f"{sid}: short paraphrase"})
                n += 1
    off = _assign(tree, "OFF")
    for exp, lst in _assign(tree, "cases").items():
        for a in lst:
            out.append({"id": f"probe_r5-{n:02d}", "group": "counterexample" if exp == "fail" else "known_good",
                        "source": "probe_r5_regulation", "seed": synthetic_seed(off), "answer": a,
                        "explanation": ""})
            n += 1
    return out


def regression_items() -> list[dict]:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_regulation_r5b as t  # noqa: E402  (only its MUST_FAIL / MUST_PASS lists)

    out = []
    for i, (o, a) in enumerate(t.MUST_FAIL):
        out.append({"id": f"regr-neg-{i:02d}", "group": "counterexample", "source": "test_regulation_r5b.MUST_FAIL",
                    "seed": synthetic_seed(o), "answer": a, "explanation": ""})
    for i, (o, a) in enumerate(t.MUST_PASS):
        out.append({"id": f"regr-pos-{i:02d}", "group": "known_good", "source": "test_regulation_r5b.MUST_PASS",
                    "seed": synthetic_seed(o), "answer": a, "explanation": ""})
    return out


BAD_RECORDS = [  # tests/test_part97_regressions.py: manually confirmed contradictions
    "fcc-part97-97.401-flash-closed", "fcc-part97-97.513-flash-closed",
    "fcc-part97-97.303-a-e-flash-closed", "fcc-part97-97.311-flash-closed",
    "fcc-part97-97.407-d-flash-closed", "fcc-part97-97.301-c-d-flash-open",
]


def real_items(seeds: dict) -> tuple[list[dict], list[dict]]:
    recs = {}
    for m in ("open", "closed"):
        for r in load_jsonl(ROOT / f"data/verified/fcc_part97/{m}.jsonl"):
            recs[r["id"]] = r
    bad = [{"id": rid, "group": "counterexample", "source": "confirmed bad real record",
            "seed": seeds[recs[rid]["seed_id"]], "answer": recs[rid].get("answer") or "",
            "explanation": recs[rid].get("explanation") or ""} for rid in BAD_RECORDS]
    # Frozen list: the records the rules passed before round 7 (the rescore
    # later fails some of them, which must not shrink the calibration set).
    frozen = ROOT / "data/verified/fcc_part97/model_calibration_r7/real_ids.json"
    if frozen.exists():
        ids = json.loads(frozen.read_text(encoding="utf-8"))["ids"]
    else:
        ids = [r["id"] for r in recs.values() if r.get("pool") == "part97" and r.get("verified")]
    real = [{"id": recs[i]["id"], "group": "real", "source": f"fcc_part97/{recs[i].get('mode')}",
             "seed": seeds[recs[i]["seed_id"]], "answer": recs[i].get("answer") or "",
             "explanation": recs[i].get("explanation") or ""} for i in ids]
    return bad, real


def all_items() -> list[dict]:
    seeds = {s["id"]: s for s in load_jsonl(ROOT / "data/seeds/fcc_part97.jsonl")}
    bad, real = real_items(seeds)
    return review_r6_items() + probe_r5_items(seeds) + probe_r6_items() + regression_items() + bad + real
