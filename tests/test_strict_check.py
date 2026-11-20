import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from strict_check import eval_snippet, check_equality_chain, strict_check

def _seeds():
    d = {}
    for line in (Path(__file__).resolve().parents[1] / "data" / "seeds" / "seeds.jsonl").open():
        s = json.loads(line)
        d[s["id"]] = s
    return d

def _rows():
    return [json.loads(l) for l in (Path(__file__).resolve().parents[1] / "data" / "verified" / "all.jsonl").open()]

def test_eval_identities():
    f, _ = eval_snippet("1/(2π × 10^-7.5)")
    assert abs(f - 5032921.21) / 5032921.21 < 0.001
    f2, _ = eval_snippet("1/(2π√(10^-15))")
    assert abs(f2 - f) / f < 1e-9
    v, _ = eval_snippet("100 × 10^-12 F")
    assert abs(v - 1e-10) / 1e-10 < 1e-9
    v, _ = eval_snippet("5.033 MHz.")
    assert abs(v - 5.033e6) / 5.033e6 < 1e-4

def test_lc_chain_accepts_10_to_minus_7_5():
    sent = (
        "L = 10 uH = 10 × 10^-6 H and C = 100 pF = 100 × 10^-12 F, "
        "we get f0 = 1/(2π√(10 × 10^-6 × 100 × 10^-12)) = 1/(2π√(10^-15)) "
        "= 1/(2π × 10^-7.5) ≈ 5.033 × 10^6 Hz = 5.033 MHz."
    )
    steps = check_equality_chain(sent)
    assert steps, "expected evaluable steps"
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]

def test_known_lc_v4pro_is_mathematically_correct():
    seeds, rows = _seeds(), _rows()
    r = next(x for x in rows if x["id"] == "ckt-lc_filter-01-v4-pro")
    res = strict_check(seeds["ckt-lc_filter-01"], r["answer"], r["explanation"])
    assert res["explanation_error"] is False
    assert res["n_failed"] == 0

def test_known_bias_v4pro_is_caught():
    seeds, rows = _seeds(), _rows()
    r = next(x for x in rows if x["id"] == "ckt-bias-17-v4-pro")
    res = strict_check(seeds["ckt-bias-17"], r["answer"], r["explanation"])
    assert res["explanation_error"] is True
    assert any("0.45" in (s["text"] + s["reason"]) for s in res["steps"] if s["ok"] is False)

def test_flash_bias_not_false_positive():
    seeds, rows = _seeds(), _rows()
    r = next(x for x in rows if x["id"] == "ckt-bias-17-flash")
    res = strict_check(seeds["ckt-bias-17"], r["answer"], r["explanation"])
    assert res["explanation_error"] is False


def test_comma_separated_bias_values_are_not_one_chain():
    sent = "The gold values are: Vb = 1.895 V ≈ 1.90 V, Ve = 1.216 V ≈ 1.22 V, Vc = 6.366 V ≈ 6.37 V."
    steps = check_equality_chain(sent)
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]

def test_lc_product_after_comma_is_new_chain():
    sent = "With L=10 uH = 10e-6 H and C=100 pF = 100e-12 F, LC = 10e-6 × 100e-12 = 1e-15 s²."
    steps = check_equality_chain(sent)
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]

def test_vbe_and_beta_not_compared():
    sent = "The closed-form method assumes VBE=0.7 V and neglects base current, while the simulation uses BF=100 and VAF=1000 V."
    steps = check_equality_chain(sent)
    failed = [s for s in steps if s.ok is False]
    assert not failed, [s.reason for s in failed]

def test_ve_minus_vbe_is_not_a_vbe_claim():
    seeds = _seeds()
    seed = seeds["ckt-bias-17"]
    expl = "The emitter voltage is Ve = Vb − VBE ≈ 2.34 − 0.7 = 1.64 V (ngspice gives 1.66 V)."
    res = strict_check(seed, "Ve ≈ 1.15 V", expl)
    assert not any("1.64" in (s.get("reason") or "") or "BE-drop claim 1.64" in (s.get("reason") or "") for s in res["steps"])

def test_milliamp_unit_label_on_bare_expression():
    sent = "Ie ≈ 0.004437 A = 4.437 mA. Ib = 4.437/151 ≈ 0.02938 mA, and Ic = 150·0.02938 ≈ 4.407 mA."
    steps = check_equality_chain(sent)
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]


def test_mw_to_w_conversion():
    steps = check_equality_chain("40 dBm = 10^(40/10) mW = 10^4 mW = 10,000 mW = 10 W.")
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]

def test_image_freq_alternatives_are_separate_chains():
    sent = "本振频率可能为 f+IF=435.00+58.525=493.525 MHz，也可能为 f−IF=435.00−58.525=376.475 MHz。"
    steps = check_equality_chain(sent)
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]

def test_ellipsis_scientific_notation():
    steps = check_equality_chain("sqrt(7.03401358e-17) = 8.386899...e-9 s.")
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]


def test_reciprocal_clause_after_comma_and_is_new_chain():
    sent = "These are reciprocal operations: 1 / 1.64 ≈ 0.6098, and 1.64 × 0.6098 ≈ 1.000."
    steps = check_equality_chain(sent)
    assert steps
    assert all(s.ok for s in steps), [s.reason for s in steps if not s.ok]


def test_frequency_band_width_conversions_are_separate_chains():
    sent = (
        "144-146 MHz (width 146 - 144 = 2 MHz), 2400-2450 MHz (width 2450 - 2400 = 50 MHz), "
        "5.83-5.85 GHz (width 5.85 - 5.83 = 0.02 GHz = 20 MHz), "
        "10.45-10.50 GHz (width 10.50 - 10.45 = 0.05 GHz = 50 MHz)."
    )
    steps = check_equality_chain(sent)
    failed = [s for s in steps if s.ok is False]
    assert not failed, [(s.text, s.reason) for s in failed]
    # The GHz-to-MHz conversions must still be checked (0.02 GHz = 20 MHz, etc.).
    assert any(s.ok for s in steps)


def test_two_min_examples_after_and_if_are_separate_chains():
    sent = (
        "if full output is 1.0 kW, the test level is min(1.5 kW, 1.0 kW) = 1.0 kW, "
        "and if full output is 2.0 kW, the test level is min(1.5 kW, 2.0 kW) = 1.5 kW."
    )
    steps = check_equality_chain(sent)
    failed = [s for s in steps if s.ok is False]
    assert not failed, [(s.text, s.reason) for s in failed]


def test_team_size_and_minimum_age_are_not_one_chain():
    sent = "The numeric substitutions are simply team size = 3 and minimum age = 18."
    steps = check_equality_chain(sent)
    failed = [s for s in steps if s.ok is False]
    assert not failed, [(s.text, s.reason) for s in failed]


def test_real_arithmetic_error_still_fails():
    sent = "12 / 3 = 5."
    steps = check_equality_chain(sent)
    assert any(s.ok is False for s in steps)
