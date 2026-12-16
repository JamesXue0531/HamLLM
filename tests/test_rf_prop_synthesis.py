"""Offline unit tests for propagation/RF physics synthesis, numeric verifier, and CN holdout n-grams."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_propagation_seeds as bps  # noqa: E402
import build_rf_electronics_seeds as brf  # noqa: E402
import holdout  # noqa: E402
import lora_format as lf  # noqa: E402
import rf_prop_eval as rpe  # noqa: E402


def test_propagation_physics_kernels():
    lat_bj, lon_bj = bps.maidenhead_to_latlon("OM89ex")
    assert 39.5 <= lat_bj <= 40.5 and 116.0 <= lon_bj <= 117.0
    lat_ty, lon_ty = bps.maidenhead_to_latlon("PM95vq")
    gc = bps.great_circle(lat_bj, lon_bj, lat_ty, lon_ty)
    assert 2050 <= gc["distance_km"] <= 2150
    assert gc["distance_km"] + gc["long_path_km"] == pytest.approx(bps.CIRCUMFERENCE_KM, rel=1e-6)
    assert (gc["azimuth_deg"] + 180.0) % 360.0 == pytest.approx(gc["long_path_azimuth_deg"], abs=1e-6)

    # NVIS high elevation -> MUF close to foF2, short hop
    nvis = bps.iono_secant_hop(5.0, 300.0, 82.0)
    assert nvis["is_nvis"] == 1.0
    assert 5.0 <= nvis["muf_mhz"] <= 5.2
    assert nvis["hop_km"] < 200.0
    # Low-angle DX -> MUF >> foF2, long hop
    dx = bps.iono_secant_hop(5.0, 300.0, 10.0)
    assert dx["is_nvis"] == 0.0
    assert dx["muf_mhz"] > 14.0
    assert dx["hop_km"] > 2000.0

    # FSPL at 144 MHz, 100 km ≈ 115.61 dB
    assert bps.fspl_db(144.0, 100.0) == pytest.approx(115.61, abs=0.1)
    assert bps.radio_horizon_km(25.0, 16.0) == pytest.approx(4.12 * 9.0, abs=0.05)
    # 435 MHz satellite approaching at 7000 m/s -> ~+10.16 kHz
    assert bps.doppler_shift_hz(435e6, 7000.0) == pytest.approx(10157.0, abs=5.0)
    assert bps.eme_path_loss_db(144.0, 384_400.0) == pytest.approx(252.3, abs=0.01)


def test_rf_electronics_physics_kernels():
    # Colpitts Ceq = C1*C2/(C1+C2)
    ceq, f0 = brf.colpitts_freq_hz(10e-6, 100e-12, 100e-12)
    assert ceq == pytest.approx(50e-12)
    assert f0 == pytest.approx(1.0 / (2 * math.pi * math.sqrt(10e-6 * 50e-12)), rel=1e-6)

    # Hartley with coupling
    m, leq, _ = brf.hartley_freq_hz(10e-6, 10e-6, 100e-12, k=0.2)
    assert m == pytest.approx(2e-6) and leq == pytest.approx(24e-6)

    # Pure 100 ohm load on 50 ohm line -> |Gamma|=1/3, SWR=2:1, RL=9.54 dB
    rm = brf.reflection_metrics(complex(100.0, 0.0), 50.0)
    assert rm["gamma_mag"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert rm["swr"] == pytest.approx(2.0, abs=1e-5)
    assert rm["return_loss_db"] == pytest.approx(9.542, abs=0.01)

    # Low-pass L-match complex Zin exactness
    lm = brf.l_match_lowpass(50.0, 200.0, 14.2e6)
    assert lm["Zin_ohm"] == pytest.approx(50.0, abs=0.05)
    assert abs(lm["Zin_im"]) < 0.05

    # Friis: tower LNA (15 dB, 0.8 dB NF) before 4 dB coax + 10 dB RX -> 2.934 dB vs 5.723 dB shack
    nf_tower = brf.friis_noise_figure_db([(15.0, 0.8), (-4.0, 4.0), (0.0, 10.0)])
    nf_shack = brf.friis_noise_figure_db([(-4.0, 4.0), (15.0, 0.8), (0.0, 10.0)])
    assert nf_tower == pytest.approx(2.934, abs=0.01)
    assert nf_shack == pytest.approx(5.723, abs=0.01)
    assert nf_tower < nf_shack - 2.5


def test_verifier_catches_unit_errors_and_wrong_faults():
    seeds = rpe.load_rf_prop_seeds(ROOT)
    assert len(seeds) == 800
    # 100% self-verification invariant across all 800 seeds
    for s in seeds:
        res = rpe.verify_reply(s, s["gold_answer"] + "\n" + (s.get("reference_explanation") or ""))
        assert res["ok"] is True, f"{s['id']} failed self-verify: {res}"

    # 1000x frequency unit error must fail (e.g. writing kHz instead of MHz)
    osc = next(s for s in seeds if s["id"] == "rf-osc-colpitts-001")
    wrong_freq_khz = osc["gold_values"]["f0_hz"] / 1e6  # numerically 1000x too small if labeled kHz
    bad_reply = f"Ceq = {osc['gold_values']['Ceq_f']*1e12:.2f} pF, f0 = {wrong_freq_khz:.3f} kHz"
    assert rpe.verify_reply(osc, bad_reply)["ok"] is False

    # Wrong fault component must fail
    flt = next(s for s in seeds if s["type"] == "fault" and s["gold_values"]["fault_kind"] == "Rb1_open")
    assert rpe.verify_reply(flt, "故障是 Ce 短路。")["ok"] is False
    assert rpe.verify_reply(flt, "最可能是 Rb1 开路导致截止。")["ok"] is True


def test_rf_prop_holdout_split_and_zero_leak():
    seeds = rpe.load_rf_prop_seeds(ROOT)
    spec = json.loads((ROOT / "data/eval/holdout_rf_prop_v1.json").read_text(encoding="utf-8"))
    rebuilt = rpe.build_holdout_spec(seeds)
    assert spec["ids"] == rebuilt["ids"]
    assert spec["n_holdout"] == 80 and spec["n_total_seeds"] == 800

    train_p = ROOT / "data/train/rf_prop_v1.jsonl"
    if train_p.exists():
        rows = holdout.load_jsonl(train_p)
        assert len(rows) == 720
        assert not ({r["seed_id"] for r in rows} & set(spec["ids"]))
        for rec in rows[:20]:
            msgs = lf.record_to_messages(rec, {})
            assert len(msgs) == 3 and msgs[2]["content"]


def test_chinese_holdout_ngram_calibration():
    assert holdout.ngram_size(holdout.tokenize("A standard English amateur radio question about antennas")) == 8
    assert holdout.ngram_size(holdout.tokenize("我国依法负责对业余无线电台实施监督管理的机构是")) == 18
    if holdout.CRAC_RAW.exists():
        spec = holdout.load_holdout()
        idx = holdout.build_content_index(spec, crac_raw=holdout.CRAC_RAW)
        crac = holdout.parse_crac_raw(holdout.CRAC_RAW)
        # Exact copy of a held-out CRAC stem with a new ID is still caught
        held_sid = spec["pools"]["crac-2025"]["source_ids"][0]
        stem, _ = crac[held_sid]
        assert holdout.content_leaks({"question": stem}, idx)
        # Short shared boilerplate phrase (10 chars) should NOT trigger a false leak
        assert not holdout.content_leaks({"question": "关于业余无线电台操作技术能力的一个全新物理问题。"}, idx)
