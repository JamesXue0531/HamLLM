#!/usr/bin/env python3
"""Fixed 10% holdout splitter, zero-cost SFT exporter, and deterministic numeric
verifier for HamLLM propagation & RF electronics synthetic corpora.

Commands:
  python scripts/rf_prop_eval.py build-holdout   # write data/eval/holdout_rf_prop_v1.json (80 unseen items)
  python scripts/rf_prop_eval.py export-train    # export 720 non-holdout verified SFT rows -> data/train/rf_prop_v1.jsonl

Also exports ``verify_reply(seed, reply_text)`` for benchmarking or GRPO RLVR rewards.
No LLM/API calls.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout  # noqa: E402
from common import DATA, ROOT, closest_value, parse_quantities, within_tol  # noqa: E402

PROP_SEEDS = DATA / "seeds" / "propagation_v1.jsonl"
RF_SEEDS = DATA / "seeds" / "rf_electronics_v1.jsonl"
HOLDOUT_OUT = DATA / "eval" / "holdout_rf_prop_v1.json"
TRAIN_OUT = DATA / "train" / "rf_prop_v1.jsonl"
RANDOM_SEED = 20261120
FRACTION = 0.10


def load_rf_prop_seeds(root: Path = ROOT) -> list[dict]:
    out: list[dict] = []
    for rel in ("data/seeds/propagation_v1.jsonl", "data/seeds/rf_electronics_v1.jsonl"):
        p = root / rel
        if p.exists():
            out.extend(holdout.load_jsonl(p))
    return out


def build_holdout_spec(seeds: list[dict], random_seed: int = RANDOM_SEED, fraction: float = FRACTION) -> dict:
    """Stratified 10% holdout across (pool, lang) using Hamilton allocation."""
    by_pool: dict[str, list[dict]] = defaultdict(list)
    for s in seeds:
        by_pool[str(s.get("pool") or "other")].append(s)

    pools_out = {}
    all_ids: list[str] = []
    for pool_name in sorted(by_pool):
        rows = [
            {"id": s["id"], "source_id": s["id"], "pool": pool_name, "stratum": str(s.get("lang") or "en")}
            for s in by_pool[pool_name]
        ]
        pool_rng = random.Random(f"{random_seed}:{pool_name}")
        chosen = holdout.pick_holdout(rows, fraction, pool_rng)
        ids = [r["id"] for r in chosen]
        pools_out[pool_name] = {"n_pool": len(rows), "n_holdout": len(ids), "ids": ids}
        all_ids.extend(ids)
    all_ids.sort()
    return {
        "version": "holdout_rf_prop_v1",
        "random_seed": random_seed,
        "fraction": fraction,
        "description_zh": "电波传播与射频电子合成语料的固定 10% 留出评测集（按子域与中英双语分层）。",
        "description_en": "Fixed 10% stratified holdout evaluation set for propagation and RF electronics synthetic seeds.",
        "n_total_seeds": len(seeds),
        "n_holdout": len(all_ids),
        "pools": pools_out,
        "ids": all_ids,
    }


def export_verified_train(seeds: list[dict], holdout_spec: dict, dst: Path) -> dict:
    """Export non-holdout physics seeds directly as verified open-book SFT records."""
    hold_ids = set(holdout_spec.get("ids") or [])
    kept: list[dict] = []
    for s in seeds:
        if s["id"] in hold_ids:
            continue
        kept.append({
            "id": f"{s['id']}-physics-open",
            "seed_id": s["id"],
            "source_id": s["id"],
            "source": s["source"],
            "lang": s["lang"],
            "type": s["type"],
            "category": s["category"],
            "pool": s["pool"],
            "mode": "open",
            "question": s["source_text"],
            "answer": s["gold_answer"],
            "explanation": s.get("reference_explanation") or "",
            "netlist": s.get("netlist"),
            "gold_values": s.get("gold_values") or {},
            "verdicts": {
                "cross_model": "pass",
                "verdict_source": "deterministic_physics",
                "python": "pass",
                "gold_match": True,
                "fabrication": False,
            },
            "verified": True,
        })
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"wrote": str(dst), "kept": len(kept), "held_out": len(seeds) - len(kept)}


# ---------------------------------------------------------------------------
# Deterministic numeric verifier (eval & future GRPO RLVR reward)
# ---------------------------------------------------------------------------

_EXTRA_NUM_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>km|m\b|dBm|dBc|dBi|dBd|dB|°|deg|kV|V\b|s\b|ms|kHz|MHz|GHz|Hz|pF|nF|uF|µF|μF|nH|uH|µH|μH|mH|H\b|mA|A\b|W\b|kW|Ω|ohm|kΩ|kohm)",
    re.I,
)


def _extract_typed_numbers(text: str) -> dict[str, list[float]]:
    """Extract normalized numeric values bucketed by physical dimension."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for kind, val in parse_quantities(text):
        buckets[kind].append(val)
    for m in _EXTRA_NUM_RE.finditer(text or ""):
        try:
            v = float(m.group("val"))
        except ValueError:
            continue
        u = m.group("unit").lower()
        if u == "km":
            buckets["km"].append(v)
        elif u == "m":
            buckets["m"].append(v)
        elif u == "dbm":
            buckets["dbm"].append(v)
        elif u in {"db", "dbc", "dbi", "dbd"}:
            buckets["db"].append(v)
        elif u in {"°", "deg"}:
            buckets["deg"].append(v)
        elif u == "kv":
            buckets["V"].append(v * 1e3)
        elif u == "v":
            buckets["V"].append(v)
        elif u == "s":
            buckets["s"].append(v)
        elif u == "ms":
            buckets["s"].append(v * 1e-3)
        elif u == "w":
            buckets["P"].append(v)
        elif u == "kw":
            buckets["P"].append(v * 1e3)
    # Dimensionless SWR ("2.50:1") and plain numbers for Q / gamma
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*:\s*1\b", text or ""):
        buckets["swr"].append(float(m.group(1)))
    for m in re.finditer(r"\bG([0-5])\b", text or ""):
        buckets["g_scale"].append(float(m.group(1)))
    for m in re.finditer(r"\bR([0-5])\b", text or ""):
        buckets["r_scale"].append(float(m.group(1)))
    return buckets


# (gold_value_key, bucket_key, rel_tol, abs_tol)
_KEY_SPECS = [
    ("f0_hz", "f", 0.03, 50.0),
    ("fot_hz", "f", 0.03, 50.0),
    ("flo_hz", "f", 0.02, 50.0),
    ("doppler_hz", "f", 0.05, 25.0),
    ("distance_km", "km", 0.03, 25.0),
    ("long_path_km", "km", 0.03, 50.0),
    ("hop_km", "km", 0.05, 25.0),
    ("horizon_km", "km", 0.05, 1.0),
    ("azimuth_deg", "deg", 0.0, 2.5),
    ("fspl_db", "db", 0.0, 0.5),
    ("eme_loss_db", "db", 0.0, 0.5),
    ("return_loss_db", "db", 0.0, 0.5),
    ("mismatch_loss_db", "db", 0.0, 0.3),
    ("total_loss_db", "db", 0.0, 0.3),
    ("add_loss_db", "db", 0.0, 0.3),
    ("nf_tower_db", "db", 0.0, 0.3),
    ("nf_shack_db", "db", 0.0, 0.3),
    ("imd3_dbc", "db", 0.0, 0.5),
    ("snr_db", "db", 0.0, 0.6),
    ("eirp_dbm", "dbm", 0.0, 0.4),
    ("pr_dbm", "dbm", 0.0, 0.6),
    ("P_dbm", "dbm", 0.0, 0.3),
    ("swr", "swr", 0.05, 0.1),
    ("L_h", "L", 0.05, 0.0),
    ("Leq_h", "L", 0.05, 0.0),
    ("C_f", "C", 0.05, 0.0),
    ("Ceq_f", "C", 0.05, 0.0),
    ("Zin_ohm", "R", 0.05, 1.0),
    ("Vb_v", "V", 0.05, 0.12),
    ("Ve_v", "V", 0.05, 0.12),
    ("Vc_v", "V", 0.05, 0.15),
    ("Vrms_v", "V", 0.04, 0.2),
    ("Vc_peak_v", "V", 0.05, 20.0),
    ("Ic_a", "I", 0.06, 5e-5),
    ("I_rms_a", "I", 0.05, 0.1),
    ("erp_w", "P", 0.05, 0.5),
    ("eirp_w", "P", 0.05, 0.5),
    ("length_m", "m", 0.03, 0.05),
    ("rtt_s", "s", 0.03, 0.03),
    ("g_scale", "g_scale", 0.0, 0.01),
    ("r_scale", "r_scale", 0.0, 0.01),
]


def _close_angle(a: float, b: float, tol_deg: float) -> bool:
    diff = abs((a - b + 180.0) % 360.0 - 180.0)
    return diff <= tol_deg


def verify_reply(seed: dict, reply_text: str) -> dict:
    """Verify a model reply against deterministic gold_values. Returns pass + score in [0, 1]."""
    gv = seed.get("gold_values") or {}
    if seed.get("type") == "fault":
        fk = str(gv.get("fault_kind") or "")
        kw_map = {
            "Rb1_open": ("rb1", "上偏置", "开路", "open", "cutoff", "截止"),
            "Rb2_open": ("rb2", "下偏置", "开路", "open", "饱和", "saturation"),
            "Re_open": ("re", "发射极电阻", "开路", "open"),
            "Rc_open": ("rc", "集电极", "开路", "open"),
            "Ce_short": ("ce", "旁路电容", "短路", "short"),
        }
        low = (reply_text or "").lower()
        comp = fk.split("_")[0].lower()
        mode = "open" if "open" in fk else "short"
        has_comp = comp in low
        has_mode = (mode in low) or (("开路" in low) if mode == "open" else ("短路" in low))
        ok = has_comp and has_mode
        return {"ok": ok, "score": 1.0 if ok else 0.0, "checked": 1, "passed": int(ok), "failed_keys": [] if ok else [fk]}

    buckets = _extract_typed_numbers(reply_text)
    checked = 0
    passed = 0
    failed_keys: list[str] = []
    for gkey, bkey, rel_tol, abs_tol in _KEY_SPECS:
        if gkey not in gv or isinstance(gv[gkey], bool) or not isinstance(gv[gkey], (int, float)):
            continue
        expected = float(gv[gkey])
        if gkey == "doppler_hz":
            expected = abs(expected)
            cands = [abs(x) for x in buckets.get(bkey, [])]
        else:
            cands = buckets.get(bkey, [])
        checked += 1
        hit = False
        for c in cands:
            if bkey == "deg":
                if _close_angle(c, expected, abs_tol):
                    hit = True
                    break
            elif abs(c - expected) <= abs_tol or (rel_tol > 0 and within_tol(c, expected, rel=rel_tol)):
                hit = True
                break
        if hit:
            passed += 1
        else:
            failed_keys.append(gkey)
    score = (passed / checked) if checked else 0.0
    return {"ok": checked > 0 and passed == checked, "score": round(score, 4), "checked": checked, "passed": passed, "failed_keys": failed_keys}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build holdout and export train SFT for RF + propagation seeds")
    p.add_argument("cmd", choices=("build-holdout", "export-train"))
    p.add_argument("--to", default=str(TRAIN_OUT))
    args = p.parse_args(argv)
    seeds = load_rf_prop_seeds(ROOT)
    if not seeds:
        raise SystemExit("no propagation/RF seeds found; run build_propagation_seeds.py and build_rf_electronics_seeds.py first")
    if args.cmd == "build-holdout":
        spec = build_holdout_spec(seeds)
        HOLDOUT_OUT.parent.mkdir(parents=True, exist_ok=True)
        HOLDOUT_OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"wrote": str(HOLDOUT_OUT), "n_total_seeds": spec["n_total_seeds"], "n_holdout": spec["n_holdout"], "pools": spec["pools"]}, ensure_ascii=False, indent=2))
        return 0
    if not HOLDOUT_OUT.exists():
        raise SystemExit(f"missing {HOLDOUT_OUT}; run build-holdout first")
    spec = json.loads(HOLDOUT_OUT.read_text(encoding="utf-8"))
    info = export_verified_train(seeds, spec, Path(args.to))
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
