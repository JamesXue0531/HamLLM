#!/usr/bin/env python3
"""Deterministic RF & analog electronics seed generator (closed-form + SPICE netlists).

Zero LLM/API calls. Targets HamLLM's weakest electronics areas identified in
Round 2 (oscillators & SI unit conversions) plus RF transmission lines,
Smith-chart/SWR math, superhet receivers, Friis noise figure, antenna
engineering (dipole/EFHW/magnetic loop high-voltage), and BJT bias/fault
diagnosis. Optionally cross-checks SPICE netlists when ngspice is installed.

Outputs:
- data/seeds/rf_electronics_v1.jsonl (500 bilingual zh/en verifiable seeds by default)
- data/seeds/rf_electronics_v1_manifest.json
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import random
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT, si_farad, si_freq, si_henry, write_jsonl  # noqa: E402

PI = math.pi
C_MPS = 299_792_458.0
SEED_DEFAULT = 20261120

SEEDS_OUT = DATA / "seeds" / "rf_electronics_v1.jsonl"
MANIFEST_OUT = DATA / "seeds" / "rf_electronics_v1_manifest.json"
SOURCE_LABEL = "HamLLM deterministic RF & electronics physics engine v1 (Python closed-form + SPICE)"
LICENSE_LABEL = "Original programmatic RF/circuit synthesis (CC0 / project-owned)"


# ---------------------------------------------------------------------------
# Exact RF & circuit physics kernels (reusable by verifiers / GRPO)
# ---------------------------------------------------------------------------

def lc_resonance_hz(L_h: float, C_f: float) -> float:
    return 1.0 / (2.0 * PI * math.sqrt(L_h * C_f))


def colpitts_freq_hz(L_h: float, C1_f: float, C2_f: float) -> tuple[float, float]:
    ceq = (C1_f * C2_f) / (C1_f + C2_f)
    return ceq, lc_resonance_hz(L_h, ceq)


def hartley_freq_hz(L1_h: float, L2_h: float, C_f: float, k: float = 0.0) -> tuple[float, float, float]:
    m_h = k * math.sqrt(L1_h * L2_h)
    leq = L1_h + L2_h + 2.0 * m_h
    return m_h, leq, lc_resonance_hz(leq, C_f)


def clapp_freq_hz(L_h: float, C1_f: float, C2_f: float, C3_f: float) -> tuple[float, float]:
    ceq = 1.0 / (1.0 / C1_f + 1.0 / C2_f + 1.0 / C3_f)
    return ceq, lc_resonance_hz(L_h, ceq)


def reflection_metrics(z_load: complex, z0: float = 50.0) -> dict[str, float]:
    gamma = (z_load - z0) / (z_load + z0)
    mag = abs(gamma)
    swr = (1.0 + mag) / max(1e-9, 1.0 - mag)
    rl_db = -20.0 * math.log10(max(1e-12, mag))
    ml_db = -10.0 * math.log10(max(1e-12, 1.0 - mag * mag))
    return {
        "gamma_mag": mag,
        "gamma_deg": math.degrees(cmath.phase(gamma)),
        "swr": swr,
        "return_loss_db": rl_db,
        "mismatch_loss_db": ml_db,
    }


def coax_mismatch_loss_db(matched_loss_db: float, swr: float) -> tuple[float, float]:
    """Exact transmission-line total loss and additional SWR loss in dB."""
    gamma = (swr - 1.0) / (swr + 1.0)
    alpha = 10.0 ** (matched_loss_db / 10.0)
    total_db = 10.0 * math.log10((alpha * alpha - gamma * gamma) / (alpha * (1.0 - gamma * gamma)))
    return total_db, total_db - matched_loss_db


def l_match_lowpass(rs: float, rl: float, f_hz: float) -> dict[str, float]:
    """Low-pass L-section matching network (series L, shunt C on higher-Z side) with exact complex Zin check."""
    w = 2.0 * PI * f_hz
    r_hi, r_lo = max(rs, rl), min(rs, rl)
    q = math.sqrt(r_hi / r_lo - 1.0)
    xs = q * r_lo
    xp = r_hi / q
    L = xs / w
    C = 1.0 / (w * xp)
    if rl > rs:
        z_par = 1.0 / (1.0 / rl + 1j * w * C)
        z_in = 1j * w * L + z_par
    else:
        z_ser = rl + 1j * w * L
        z_in = 1.0 / (1.0 / z_ser + 1j * w * C)
    return {"Q": q, "L_h": L, "C_f": C, "Zin_ohm": abs(z_in), "Zin_re": z_in.real, "Zin_im": z_in.imag}


def friis_noise_figure_db(stages: list[tuple[float, float]]) -> float:
    """stages: list of (gain_db, nf_db). Returns total cascaded NF in dB."""
    f_tot = 0.0
    g_cum = 1.0
    for idx, (g_db, nf_db) in enumerate(stages):
        f_lin = 10.0 ** (nf_db / 10.0)
        g_lin = 10.0 ** (g_db / 10.0)
        if idx == 0:
            f_tot = f_lin
        else:
            f_tot += (f_lin - 1.0) / g_cum
        g_cum *= g_lin
    return 10.0 * math.log10(f_tot)


def bjt_divider_bias(vcc: float, rb1: float, rb2: float, rc: float, re_ohm: float,
                     beta: float, vbe: float = 0.7) -> dict[str, float]:
    rth = (rb1 * rb2) / (rb1 + rb2)
    vth = vcc * rb2 / (rb1 + rb2)
    ie = (vth - vbe) / (re_ohm + rth / (beta + 1.0))
    ib = ie / (beta + 1.0)
    ic = beta * ib
    ve = ie * re_ohm
    vb = ve + vbe
    vc = vcc - ic * rc
    return {"Vth_v": vth, "Rth_ohm": rth, "Vb_v": vb, "Ve_v": ve, "Vc_v": vc, "Vce_v": vc - ve, "Ic_a": ic, "Ie_a": ie}


# ---------------------------------------------------------------------------
# Seed builders (5 families × 100 = 500 seeds; 50% zh, 50% en)
# ---------------------------------------------------------------------------

def _make_seed(
    seed_id: str,
    lang: str,
    circuit_kind: str,
    typ: str,
    source_text: str,
    gold_answer: str,
    gold_values: dict,
    reference_explanation: str,
    netlist: str | None,
    notes: str,
) -> dict:
    return {
        "id": seed_id,
        "source": SOURCE_LABEL,
        "license": LICENSE_LABEL,
        "lang": lang,
        "type": typ,
        "category": "circuit",
        "pool": f"rf-{circuit_kind}",
        "circuit_kind": circuit_kind,
        "source_id": seed_id,
        "source_text": source_text,
        "gold_answer": gold_answer,
        "gold_values": gold_values,
        "reference_explanation": reference_explanation,
        "netlist": netlist,
        "notes": notes,
    }


def build_oscillator_seeds(rng: random.Random, n: int = 100) -> list[dict]:
    out: list[dict] = []
    l_pool = [0.47e-6, 1.0e-6, 2.2e-6, 3.3e-6, 4.7e-6, 6.8e-6, 10e-6, 15e-6, 22e-6]
    c_pool = [22e-12, 33e-12, 47e-12, 68e-12, 100e-12, 150e-12, 220e-12, 330e-12, 470e-12]

    n_colpitts = int(round(n * 0.40))
    n_hartley = int(round(n * 0.30))
    n_clapp = n - n_colpitts - n_hartley

    # 1. Colpitts
    combos_c = [(L, C1, C2) for L in l_pool for C1 in c_pool for C2 in c_pool]
    rng.shuffle(combos_c)
    idx = 0
    for L, C1, C2 in combos_c:
        if idx >= n_colpitts:
            break
        ceq, f0 = colpitts_freq_hz(L, C1, C2)
        if not (1.5e6 <= f0 <= 60e6):
            continue
        idx += 1
        lang = "zh" if idx % 2 == 1 else "en"
        sid = f"rf-osc-colpitts-{idx:03d}"
        net = f"* Colpitts tank\nI1 0 1 AC 1\nL1 1 0 {L}\nC1 1 2 {C1}\nC2 2 0 {C2}\nR1 1 0 100k\n"
        if lang == "zh":
            src = (
                f"考毕兹（Colpitts）振荡器谐振槽路：电感 L = {si_henry(L)}，电容分压器 C1 = {si_farad(C1)}、"
                f"C2 = {si_farad(C2)}（串联接入槽路）。请先换算为标准 SI 单位（H 与 F），"
                f"计算串联等效电容 Ceq = C1·C2/(C1+C2) 与振荡频率 f0 = 1/(2π√(L·Ceq))。"
            )
            gold = f"Ceq = {si_farad(ceq)}，振荡频率 f0 ≈ {si_freq(f0)}。"
            expl = (
                f"1. 串联等效电容：Ceq = ({C1*1e12:g} × {C2*1e12:g}) / ({C1*1e12:g} + {C2*1e12:g}) = {ceq*1e12:.3f} pF = {ceq:.4e} F。\n"
                f"2. SI 单位乘积：L = {L:.3e} H，L·Ceq = {L*ceq:.4e} s²，√(L·Ceq) = {math.sqrt(L*ceq):.4e} s。\n"
                f"3. 振荡频率：f0 = 1 / (2π × {math.sqrt(L*ceq):.4e}) = {f0:.1f} Hz = {si_freq(f0)}。"
            )
        else:
            src = (
                f"Colpitts oscillator tank: L = {si_henry(L)}, capacitive divider C1 = {si_farad(C1)} and C2 = {si_farad(C2)} "
                f"in series across the inductor. Convert to SI units (H, F), compute Ceq = C1*C2/(C1+C2), and compute f0 = 1/(2*pi*sqrt(L*Ceq))."
            )
            gold = f"Ceq = {si_farad(ceq)}; f0 ≈ {si_freq(f0)}."
            expl = (
                f"1. Series capacitance: Ceq = ({C1*1e12:g} * {C2*1e12:g}) / ({C1*1e12:g} + {C2*1e12:g}) = {ceq*1e12:.3f} pF = {ceq:.4e} F.\n"
                f"2. Product: L = {L:.3e} H, L*Ceq = {L*ceq:.4e} s^2, sqrt(L*Ceq) = {math.sqrt(L*ceq):.4e} s.\n"
                f"3. Frequency: f0 = 1 / (2*pi * {math.sqrt(L*ceq):.4e}) = {f0:.1f} Hz = {si_freq(f0)}."
            )
        out.append(_make_seed(
            sid, lang, "oscillator", "circuit", src, gold,
            {"f0_hz": round(f0, 1), "input_L_h": L, "input_C1_f": C1, "input_C2_f": C2, "Ceq_f": ceq},
            expl, net, "topology=Colpitts",
        ))

    # 2. Hartley (with mutual coupling k in {0, 0.1, 0.2})
    combos_h = [(L1, L2, C, k) for L1 in l_pool[:7] for L2 in l_pool[:7] for C in c_pool[1:7] for k in (0.0, 0.1, 0.2)]
    rng.shuffle(combos_h)
    idx_h = 0
    for L1, L2, C, k in combos_h:
        if idx_h >= n_hartley:
            break
        M, leq, f0 = hartley_freq_hz(L1, L2, C, k)
        if not (1.5e6 <= f0 <= 50e6):
            continue
        idx_h += 1
        lang = "zh" if idx_h % 2 == 1 else "en"
        sid = f"rf-osc-hartley-{idx_h:03d}"
        net = f"* Hartley tank\nI1 0 1 AC 1\nL1 1 2 {L1}\nL2 2 0 {L2}\n" + (f"K1 L1 L2 {k}\n" if k > 0 else "") + f"C1 1 0 {C}\nR1 1 0 100k\n"
        if lang == "zh":
            src = (
                f"哈特莱（Hartley）振荡器槽路：抽头电感 L1 = {si_henry(L1)}、L2 = {si_henry(L2)}，"
                f"同向耦合系数 k = {k:g}（互感 M = k√(L1·L2)），并联调谐电容 C = {si_farad(C)}。"
                f"计算总等效电感 Leq = L1 + L2 + 2M 与振荡频率 f0。"
            )
            gold = f"M = {si_henry(M)}，Leq = {si_henry(leq)}，f0 ≈ {si_freq(f0)}。"
            expl = (
                f"1. 互感与等效电感：M = {k:g} × √({L1:.3e} × {L2:.3e}) = {si_henry(M)}；"
                f"Leq = {si_henry(L1)} + {si_henry(L2)} + 2×{si_henry(M)} = {si_henry(leq)} = {leq:.4e} H。\n"
                f"2. √(Leq·C) = √({leq:.4e} × {C:.3e}) = {math.sqrt(leq*C):.4e} s。\n"
                f"3. 振荡频率：f0 = 1 / (2π × {math.sqrt(leq*C):.4e}) = {si_freq(f0)}。"
            )
        else:
            src = (
                f"Hartley oscillator tank: tapped inductors L1 = {si_henry(L1)}, L2 = {si_henry(L2)}, "
                f"aiding coupling coefficient k = {k:g} (M = k*sqrt(L1*L2)), tank capacitor C = {si_farad(C)}. "
                f"Compute M, Leq = L1 + L2 + 2M, and oscillation frequency f0."
            )
            gold = f"M = {si_henry(M)}, Leq = {si_henry(leq)}, f0 ≈ {si_freq(f0)}."
            expl = (
                f"1. Mutual and total inductance: M = {k:g} * sqrt({L1:.3e} * {L2:.3e}) = {si_henry(M)}; "
                f"Leq = {si_henry(L1)} + {si_henry(L2)} + 2*{si_henry(M)} = {si_henry(leq)}.\n"
                f"2. sqrt(Leq*C) = {math.sqrt(leq*C):.4e} s.\n"
                f"3. f0 = 1 / (2*pi * {math.sqrt(leq*C):.4e}) = {si_freq(f0)}."
            )
        out.append(_make_seed(
            sid, lang, "oscillator", "circuit", src, gold,
            {"f0_hz": round(f0, 1), "Leq_h": leq, "input_C_f": C, "M_h": M, "k": k},
            expl, net, f"topology=Hartley; k={k}",
        ))

    # 3. Clapp (C3 << C1, C2 for stability)
    c3_pool = [15e-12, 22e-12, 33e-12, 47e-12]
    c12_pool = [220e-12, 330e-12, 470e-12, 680e-12]
    combos_cl = [(L, C1, C2, C3) for L in l_pool[1:7] for C1 in c12_pool for C2 in c12_pool for C3 in c3_pool]
    rng.shuffle(combos_cl)
    idx_cl = 0
    for L, C1, C2, C3 in combos_cl:
        if idx_cl >= n_clapp:
            break
        ceq, f0 = clapp_freq_hz(L, C1, C2, C3)
        if not (2.0e6 <= f0 <= 50e6):
            continue
        idx_cl += 1
        lang = "zh" if idx_cl % 2 == 1 else "en"
        sid = f"rf-osc-clapp-{idx_cl:03d}"
        net = f"* Clapp tank\nI1 0 1 AC 1\nL1 1 3 {L}\nC3 3 0 {C3}\nC1 1 2 {C1}\nC2 2 0 {C2}\nR1 1 0 100k\n"
        if lang == "zh":
            src = (
                f"克拉泼（Clapp）振荡器槽路：电感 L = {si_henry(L)} 与小电容 C3 = {si_farad(C3)} 串联，"
                f"分压电容 C1 = {si_farad(C1)}、C2 = {si_farad(C2)}（满足 C3 ≪ C1, C2）。"
                f"计算串联总等效电容 Ceq = (1/C1 + 1/C2 + 1/C3)^-1 与振荡频率 f0，并简述克拉泼相比考毕兹频率更稳定的原因。"
            )
            gold = f"Ceq = {si_farad(ceq)}，f0 ≈ {si_freq(f0)}；因 C3 远小于 C1/C2，频率主要由小电容 C3 主导，晶体管结电容漂移对总电容影响显著减弱。"
            expl = (
                f"1. 串联总电容：1/Ceq = 1/{C1*1e12:g} + 1/{C2*1e12:g} + 1/{C3*1e12:g} pF^-1 → Ceq = {ceq*1e12:.3f} pF = {ceq:.4e} F。\n"
                f"2. 振荡频率：f0 = 1 / (2π√({L:.3e} × {ceq:.4e})) = {si_freq(f0)}。\n"
                f"3. 稳定性机理：较大的 C1、C2 并联在晶体管极间电容上起到旁路稀释作用，而串联最小电容 C3 主导谐振频率，降低温漂。"
            )
        else:
            src = (
                f"Clapp oscillator tank: L = {si_henry(L)} in series with tuning cap C3 = {si_farad(C3)}, "
                f"feedback divider C1 = {si_farad(C1)}, C2 = {si_farad(C2)} (C3 << C1, C2). "
                f"Compute Ceq = (1/C1 + 1/C2 + 1/C3)^-1, f0, and explain why Clapp improves frequency stability over Colpitts."
            )
            gold = f"Ceq = {si_farad(ceq)}, f0 ≈ {si_freq(f0)}; C3 dominates series Ceq while larger C1/C2 swamp transistor junction capacitance drift."
            expl = (
                f"1. Total series Ceq = 1 / (1/{C1*1e12:g} + 1/{C2*1e12:g} + 1/{C3*1e12:g}) = {ceq*1e12:.3f} pF = {ceq:.4e} F.\n"
                f"2. f0 = 1 / (2*pi*sqrt({L:.3e} * {ceq:.4e})) = {si_freq(f0)}.\n"
                f"3. Stability: large C1 and C2 swamp transistor inter-electrode capacitances, leaving the small high-stability C3 to govern f0."
            )
        out.append(_make_seed(
            sid, lang, "oscillator", "circuit", src, gold,
            {"f0_hz": round(f0, 1), "input_L_h": L, "input_C3_f": C3, "Ceq_f": ceq},
            expl, net, "topology=Clapp",
        ))
    return out


def build_impedance_match_seeds(rng: random.Random, n: int = 100) -> list[dict]:
    out: list[dict] = []
    n_swr = int(round(n * 0.40))
    n_line = int(round(n * 0.30))
    n_lmatch = n - n_swr - n_line

    # 1. Complex impedance -> Gamma, SWR, Return Loss, Mismatch Loss
    r_pool = [12.5, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0]
    x_pool = [-100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0, 100.0]
    combos = [(r, x) for r in r_pool for x in x_pool if not (r == 50.0 and x == 0.0)]
    rng.shuffle(combos)
    for idx, (r, x) in enumerate(combos[:n_swr], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        m = reflection_metrics(complex(r, x), 50.0)
        z_str = f"{r:g}{x:+g}j Ω" if x != 0 else f"{r:g} Ω"
        sid = f"rf-smith-swr-{idx:03d}"
        if lang == "zh":
            src = (
                f"50 Ω 传输线端接复数天线负载 ZL = {z_str}。"
                f"计算电压反射系数模值 |Γ|、驻波比 SWR、回波损耗 RL（dB）以及失配损耗 ML（dB）。"
            )
            gold = (
                f"|Γ| ≈ {m['gamma_mag']:.4f}，SWR ≈ {m['swr']:.2f}:1，"
                f"回波损耗 RL ≈ {m['return_loss_db']:.2f} dB，失配损耗 ML ≈ {m['mismatch_loss_db']:.2f} dB。"
            )
            expl = (
                f"1. 复反射系数：Γ = (ZL - 50) / (ZL + 50) = ({r-50:g}{x:+g}j) / ({r+50:g}{x:+g}j)，"
                f"模值 |Γ| = √(({r-50:g})²+({x:g})²) / √(({r+50:g})²+({x:g})²) = {m['gamma_mag']:.4f}。\n"
                f"2. 驻波比：SWR = (1 + |Γ|) / (1 - |Γ|) = {m['swr']:.2f}:1。\n"
                f"3. 回波损耗：RL = -20·log10(|Γ|) = {m['return_loss_db']:.2f} dB。\n"
                f"4. 失配损耗：ML = -10·log10(1 - |Γ|²) = {m['mismatch_loss_db']:.2f} dB。"
            )
        else:
            src = (
                f"A 50-ohm transmission line terminates in complex antenna load ZL = {z_str}. "
                f"Calculate reflection coefficient magnitude |Γ|, SWR, return loss RL (dB), and mismatch loss ML (dB)."
            )
            gold = (
                f"|Γ| ≈ {m['gamma_mag']:.4f}, SWR ≈ {m['swr']:.2f}:1, "
                f"RL ≈ {m['return_loss_db']:.2f} dB, mismatch loss ML ≈ {m['mismatch_loss_db']:.2f} dB."
            )
            expl = (
                f"1. Γ = (ZL - 50) / (ZL + 50) -> |Γ| = sqrt(({r-50:g})^2 + ({x:g})^2) / sqrt(({r+50:g})^2 + ({x:g})^2) = {m['gamma_mag']:.4f}.\n"
                f"2. SWR = (1 + |Γ|) / (1 - |Γ|) = {m['swr']:.2f}:1.\n"
                f"3. Return loss RL = -20*log10(|Γ|) = {m['return_loss_db']:.2f} dB.\n"
                f"4. Mismatch loss ML = -10*log10(1 - |Γ|^2) = {m['mismatch_loss_db']:.2f} dB."
            )
        out.append(_make_seed(
            sid, lang, "matching", "circuit", src, gold,
            {"input_zload_mag_ohm": abs(complex(r, x)), "gamma_mag": round(m["gamma_mag"], 5),
             "swr": round(m["swr"], 3), "return_loss_db": round(m["return_loss_db"], 3),
             "mismatch_loss_db": round(m["mismatch_loss_db"], 3)},
            expl, None, f"ZL={z_str}",
        ))

    # 2. Coax SWR additional loss & quarter-wave transformer
    for idx in range(1, n_line + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        sid = f"rf-txline-{idx:03d}"
        if idx <= n_line // 2:
            matched_db = rng.choice([0.8, 1.5, 2.5, 4.0, 6.0])
            swr = rng.choice([2.0, 3.0, 4.0, 5.0, 8.0])
            tot_db, add_db = coax_mismatch_loss_db(matched_db, swr)
            if lang == "zh":
                src = (
                    f"某段同轴馈线在匹配负载下的固有衰减为 {matched_db:g} dB，现接上天线后测得负载端驻波比 SWR = {swr:g}:1。"
                    f"按传输线精确损耗公式计算该段馈线的总损耗（dB）以及因高驻波比产生的附加损耗（dB）。"
                )
                gold = f"馈线总损耗 ≈ {tot_db:.2f} dB，其中驻波附加损耗 ≈ {add_db:.2f} dB。"
                expl = (
                    f"1. 负载反射系数 |Γ| = (SWR - 1)/(SWR + 1) = {(swr-1)/(swr+1):.4f}；"
                    f"匹配功率衰减比 α = 10^({matched_db:g}/10) = {10**(matched_db/10):.4f}。\n"
                    f"2. 总损耗 L_tot = 10·log10[(α² - |Γ|²) / (α(1 - |Γ|²))] = {tot_db:.2f} dB。\n"
                    f"3. 附加损耗 ΔL = L_tot - L_matched = {tot_db:.2f} - {matched_db:g} = {add_db:.2f} dB。"
                )
            else:
                src = (
                    f"A coaxial feedline has matched loss {matched_db:g} dB and feeds an antenna with load SWR = {swr:g}:1. "
                    f"Compute the exact total feedline loss (dB) and the additional loss caused by SWR (dB)."
                )
                gold = f"Total feedline loss ≈ {tot_db:.2f} dB; additional SWR loss ≈ {add_db:.2f} dB."
                expl = (
                    f"1. |Γ| = ({swr:g}-1)/({swr:g}+1) = {(swr-1)/(swr+1):.4f}; α = 10^({matched_db:g}/10) = {10**(matched_db/10):.4f}.\n"
                    f"2. L_tot = 10*log10((α^2 - |Γ|^2) / (α*(1 - |Γ|^2))) = {tot_db:.2f} dB.\n"
                    f"3. Additional SWR loss = {tot_db:.2f} - {matched_db:g} = {add_db:.2f} dB."
                )
            out.append(_make_seed(
                sid, lang, "matching", "circuit", src, gold,
                {"input_matched_loss_db": matched_db, "input_swr": swr, "total_loss_db": round(tot_db, 3), "add_loss_db": round(add_db, 3)},
                expl, None, "coax_swr_loss",
            ))
        else:
            f_mhz = rng.choice([7.1, 14.2, 21.2, 28.5, 50.1, 144.2, 432.1])
            z0 = 50.0
            rl = rng.choice([25.0, 75.0, 100.0, 112.5, 200.0])
            vf = rng.choice([0.66, 0.78, 0.82, 0.85])
            zq = math.sqrt(z0 * rl)
            len_m = (C_MPS / (f_mhz * 1e6)) * 0.25 * vf
            if lang == "zh":
                src = (
                    f"设计一段工作于 f = {f_mhz} MHz 的四分之一波长（λ/4）阻抗变换同轴线段，将纯阻负载 RL = {rl:g} Ω 匹配至 Z0 = 50 Ω，"
                    f"所用同轴电缆的速度因子 VF = {vf}。求所需变换线特性阻抗 Zq（Ω）及物理长度（m）。"
                )
                gold = f"特性阻抗 Zq = {zq:.2f} Ω，物理长度 L ≈ {len_m:.3f} m。"
                expl = (
                    f"1. 四分之一波长变换器特性阻抗：Zq = √(Z0 × RL) = √(50 × {rl:g}) = {zq:.2f} Ω。\n"
                    f"2. 自由空间波长 λ0 = c / f = {C_MPS/(f_mhz*1e6):.3f} m；"
                    f"物理 λ/4 长度 L = (λ0 / 4) × VF = {C_MPS/(f_mhz*1e6)/4:.3f} × {vf} = {len_m:.3f} m。"
                )
            else:
                src = (
                    f"Design a quarter-wave (λ/4) coaxial impedance transformer at f = {f_mhz} MHz to match RL = {rl:g} ohm "
                    f"to Z0 = 50 ohm using coax with velocity factor VF = {vf}. Find characteristic impedance Zq (ohm) and physical length (m)."
                )
                gold = f"Zq = {zq:.2f} ohm; physical length ≈ {len_m:.3f} m."
                expl = (
                    f"1. Zq = sqrt(Z0 * RL) = sqrt(50 * {rl:g}) = {zq:.2f} ohm.\n"
                    f"2. Free-space λ0 = c/f = {C_MPS/(f_mhz*1e6):.3f} m; L = (λ0/4)*VF = {len_m:.3f} m."
                )
            out.append(_make_seed(
                sid, lang, "matching", "circuit", src, gold,
                {"input_f_hz": round(f_mhz * 1e6, 1), "Zin_ohm": round(zq, 3), "length_m": round(len_m, 4)},
                expl, None, "quarter_wave_xfmr",
            ))

    # 3. Low-pass L-section matching networks with SPICE netlists
    f_list = [3.55e6, 7.1e6, 14.2e6, 21.2e6, 28.5e6, 50.1e6]
    rl_list = [12.5, 20.0, 25.0, 100.0, 150.0, 200.0, 300.0, 450.0]
    m_combos = [(f, rl) for f in f_list for rl in rl_list]
    rng.shuffle(m_combos)
    for idx, (f, rl) in enumerate(m_combos[:n_lmatch], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        rs = 50.0
        d = l_match_lowpass(rs, rl, f)
        sid = f"rf-lmatch-{idx:03d}"
        if rl > rs:
            net = f"* L-match lowpass\nIin 0 in AC 1\nL1 in load {d['L_h']}\nC1 load 0 {d['C_f']}\nRL load 0 {rl}\n"
            topo_zh, topo_en = "串联电感 L 接 50 Ω 侧、并联电容 C 接高阻负载侧", "series L on 50-ohm side, shunt C across high-Z load"
        else:
            net = f"* L-match lowpass\nIin 0 in AC 1\nC1 in 0 {d['C_f']}\nL1 in load {d['L_h']}\nRL load 0 {rl}\n"
            topo_zh, topo_en = "并联电容 C 接高阻 50 Ω 侧、串联电感 L 接低阻负载侧", "shunt C on 50-ohm side, series L to low-Z load"
        if lang == "zh":
            src = (
                f"设计低通 L 型阻抗匹配网络，在 f = {si_freq(f)} 处将源阻抗 Rs = 50 Ω 匹配至负载 RL = {rl:g} Ω"
                f"（{topo_zh}）。求网络品质因数 Q、串联电感 L、并联电容 C 及复阻抗验算后的输入阻抗模值 |Zin|。"
            )
            gold = f"Q = {d['Q']:.3f}，L = {si_henry(d['L_h'])}，C = {si_farad(d['C_f'])}，|Zin| ≈ {d['Zin_ohm']:.2f} Ω。"
            expl = (
                f"1. Q = √(R_high/R_low - 1) = √({max(rs,rl):g}/{min(rs,rl):g} - 1) = {d['Q']:.4f}。\n"
                f"2. Xs = Q·R_low = {d['Q']*min(rs,rl):.3f} Ω → L = Xs/(2πf) = {si_henry(d['L_h'])}。\n"
                f"3. Xp = R_high/Q = {max(rs,rl)/d['Q']:.3f} Ω → C = 1/(2πf·Xp) = {si_farad(d['C_f'])}。\n"
                f"4. 复阻抗校验：Zin = {d['Zin_re']:.2f}{d['Zin_im']:+.2f}j Ω，|Zin| = {d['Zin_ohm']:.2f} Ω ≈ 50 Ω。"
            )
        else:
            src = (
                f"Design a low-pass L-section matching network at f = {si_freq(f)} from Rs = 50 ohm to RL = {rl:g} ohm "
                f"({topo_en}). Compute Q, L, C, and verify |Zin|."
            )
            gold = f"Q = {d['Q']:.3f}, L = {si_henry(d['L_h'])}, C = {si_farad(d['C_f'])}, |Zin| ≈ {d['Zin_ohm']:.2f} ohm."
            expl = (
                f"1. Q = sqrt({max(rs,rl):g}/{min(rs,rl):g} - 1) = {d['Q']:.4f}.\n"
                f"2. Xs = Q*R_low = {d['Q']*min(rs,rl):.3f} ohm -> L = {si_henry(d['L_h'])}.\n"
                f"3. Xp = R_high/Q = {max(rs,rl)/d['Q']:.3f} ohm -> C = {si_farad(d['C_f'])}.\n"
                f"4. Complex check: Zin = {d['Zin_re']:.2f}{d['Zin_im']:+.2f}j ohm, |Zin| = {d['Zin_ohm']:.2f} ohm."
            )
        out.append(_make_seed(
            sid, lang, "matching", "circuit", src, gold,
            {"input_f_hz": f, "L_h": d["L_h"], "C_f": d["C_f"], "Zin_ohm": round(d["Zin_ohm"], 3), "Rs_ohm": rs, "RL_ohm": rl, "Q": round(d["Q"], 4)},
            expl, net, "L-section lowpass",
        ))
    return out


def build_receiver_cascade_seeds(rng: random.Random, n: int = 100) -> list[dict]:
    out: list[dict] = []
    n_img = int(round(n * 0.40))
    n_friis = int(round(n * 0.30))
    n_pwr = n - n_img - n_friis

    # 1. Superhet image frequency
    rf_pool = [3.6, 7.05, 14.2, 21.25, 28.4, 50.15, 144.2, 145.5, 432.1]
    if_pool = [0.455, 4.915, 9.0, 10.7, 21.4, 45.0]
    combos = [(rf, iff, side) for rf in rf_pool for iff in if_pool for side in ("high", "low") if side == "high" or rf > iff]
    rng.shuffle(combos)
    for idx, (rf, iff, side) in enumerate(combos[:n_img], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        flo = rf + iff if side == "high" else rf - iff
        fimg = rf + 2.0 * iff if side == "high" else abs(rf - 2.0 * iff)
        sid = f"rf-superhet-{idx:03d}"
        if lang == "zh":
            side_zh = "高本振（f_LO = f_RF + f_IF）" if side == "high" else "低本振（f_LO = f_RF - f_IF）"
            src = f"某超外差接收机接收频率 f_RF = {rf:g} MHz，第一中频 f_IF = {iff:g} MHz，采用{side_zh}。求本振频率 f_LO 与镜像干扰频率 f_img。"
            gold = f"本振频率 f_LO = {flo:.3f} MHz，镜像频率 f_img = {fimg:.3f} MHz。"
            expl = (
                f"1. 本振频率：f_LO = {rf:g} {'+' if side == 'high' else '-'} {iff:g} = {flo:.3f} MHz。\n"
                f"2. 镜像频率位于本振另一侧相距 f_IF 处：f_img = |f_RF {'+' if side == 'high' else '-'} 2·f_IF| = {fimg:.3f} MHz。"
            )
        else:
            side_en = "high-side LO (f_LO = f_RF + f_IF)" if side == "high" else "low-side LO (f_LO = f_RF - f_IF)"
            src = f"A superheterodyne receiver tunes f_RF = {rf:g} MHz with first IF = {iff:g} MHz using a {side_en}. Find f_LO and the image frequency f_img."
            gold = f"f_LO = {flo:.3f} MHz; image frequency f_img = {fimg:.3f} MHz."
            expl = (
                f"1. LO frequency: f_LO = {rf:g} {'+' if side == 'high' else '-'} {iff:g} = {flo:.3f} MHz.\n"
                f"2. Image frequency: f_img = |f_RF {'+' if side == 'high' else '-'} 2*f_IF| = {fimg:.3f} MHz."
            )
        out.append(_make_seed(
            sid, lang, "receiver", "circuit", src, gold,
            {"f0_hz": round(fimg * 1e6, 1), "flo_hz": round(flo * 1e6, 1), "rf_hz": round(rf * 1e6, 1)},
            expl, None, f"superhet_{side}",
        ))

    # 2. Friis cascaded noise figure (3-stage: LNA -> coax -> receiver vs coax -> receiver)
    for idx in range(1, n_friis + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        g_lna = rng.choice([12.0, 15.0, 18.0, 20.0])
        nf_lna = rng.choice([0.5, 0.8, 1.2, 1.5])
        coax_loss = rng.choice([2.0, 3.0, 4.0, 6.0])
        nf_rx = rng.choice([6.0, 8.0, 10.0, 12.0])
        # Tower-mounted LNA before coax vs Shack-mounted (coax first, then rx)
        nf_tower = friis_noise_figure_db([(g_lna, nf_lna), (-coax_loss, coax_loss), (0.0, nf_rx)])
        nf_shack = friis_noise_figure_db([(-coax_loss, coax_loss), (g_lna, nf_lna), (0.0, nf_rx)])
        sid = f"rf-friis-{idx:03d}"
        if lang == "zh":
            src = (
                f"弱信号接收链路含：前置低噪放 LNA（增益 {g_lna:g} dB，噪声系数 {nf_lna:g} dB）、"
                f"同轴馈线（损耗 {coax_loss:g} dB，无源器件 NF = 损耗）、接收机（噪声系数 {nf_rx:g} dB）。"
                f"用 Friis 级联噪声公式分别计算「塔顶安装 LNA（LNA→馈线→接收机）」与「室内安装 LNA（馈线→LNA→接收机）」的总系统噪声系数（dB）。"
            )
            gold = f"塔顶安装总 NF ≈ {nf_tower:.2f} dB；室内安装总 NF ≈ {nf_shack:.2f} dB（塔顶优于室内 {nf_shack - nf_tower:.2f} dB）。"
            expl = (
                f"1. 换算线性值：F_LNA = {10**(nf_lna/10):.4f}，G_LNA = {10**(g_lna/10):.2f}；"
                f"F_coax = {10**(coax_loss/10):.4f}，G_coax = {10**(-coax_loss/10):.4f}；F_rx = {10**(nf_rx/10):.4f}。\n"
                f"2. 塔顶方案：F_tot = F_LNA + (F_coax-1)/G_LNA + (F_rx-1)/(G_LNA·G_coax) → NF = {nf_tower:.2f} dB。\n"
                f"3. 室内方案：馈线损耗位于最前端直接叠加在系统噪声系数上 → NF = {nf_shack:.2f} dB。"
            )
        else:
            src = (
                f"A weak-signal receive chain has an LNA (gain {g_lna:g} dB, NF {nf_lna:g} dB), "
                f"coax feedline (loss {coax_loss:g} dB, passive NF = loss), and receiver (NF {nf_rx:g} dB). "
                f"Using Friis's formula, compute cascaded system NF (dB) with the LNA tower-mounted (LNA->coax->RX) vs shack-mounted (coax->LNA->RX)."
            )
            gold = f"Tower-mounted LNA NF ≈ {nf_tower:.2f} dB; shack-mounted LNA NF ≈ {nf_shack:.2f} dB (improvement {nf_shack - nf_tower:.2f} dB)."
            expl = (
                f"1. Linear values: F_LNA={10**(nf_lna/10):.4f}, G_LNA={10**(g_lna/10):.2f}; "
                f"F_coax={10**(coax_loss/10):.4f}, G_coax={10**(-coax_loss/10):.4f}; F_rx={10**(nf_rx/10):.4f}.\n"
                f"2. Tower-mounted: F_tot = F_LNA + (F_coax-1)/G_LNA + (F_rx-1)/(G_LNA*G_coax) -> NF = {nf_tower:.2f} dB.\n"
                f"3. Shack-mounted: coax loss at front end adds directly -> NF = {nf_shack:.2f} dB."
            )
        out.append(_make_seed(
            sid, lang, "receiver", "circuit", src, gold,
            {"nf_tower_db": round(nf_tower, 3), "nf_shack_db": round(nf_shack, 3)},
            expl, None, "friis_nf",
        ))

    # 3. dBm <-> Watts <-> Vrms / Vpp on 50 ohm & IMD3 products
    for idx in range(1, n_pwr + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        sid = f"rf-power-imd-{idx:03d}"
        if idx <= n_pwr // 2:
            p_w = rng.choice([0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 1000.0])
            p_dbm = 10.0 * math.log10(p_w * 1000.0)
            v_rms = math.sqrt(p_w * 50.0)
            v_pp = 2.0 * math.sqrt(2.0) * v_rms
            if lang == "zh":
                src = f"在 50 Ω 纯阻假负载上测得连续波发射功率 P = {p_w:g} W。换算为 dBm，并求负载两端的有效值电压 Vrms 与峰峰值电压 Vpp。"
                gold = f"P = {p_dbm:.2f} dBm，Vrms ≈ {v_rms:.2f} V，Vpp ≈ {v_pp:.2f} V。"
                expl = (
                    f"1. dBm 换算：P_dBm = 10·log10({p_w*1000:g} mW) = {p_dbm:.2f} dBm。\n"
                    f"2. 有效值电压：Vrms = √(P·R) = √({p_w:g} × 50) = {v_rms:.2f} V。\n"
                    f"3. 峰峰值电压：Vpp = 2√2 × Vrms = {v_pp:.2f} V。"
                )
            else:
                src = f"A CW transmitter delivers P = {p_w:g} W into a 50-ohm resistive dummy load. Convert to dBm and find Vrms and Vpp across the load."
                gold = f"P = {p_dbm:.2f} dBm, Vrms ≈ {v_rms:.2f} V, Vpp ≈ {v_pp:.2f} V."
                expl = (
                    f"1. dBm = 10*log10({p_w*1000:g} mW) = {p_dbm:.2f} dBm.\n"
                    f"2. Vrms = sqrt({p_w:g} * 50) = {v_rms:.2f} V.\n"
                    f"3. Vpp = 2*sqrt(2)*Vrms = {v_pp:.2f} V."
                )
            out.append(_make_seed(
                sid, lang, "receiver", "circuit", src, gold,
                {"P_w": p_w, "P_dbm": round(p_dbm, 3), "Vrms_v": round(v_rms, 3), "Vpp_v": round(v_pp, 3)},
                expl, None, "dbm_vrms_vpp",
            ))
        else:
            f1 = rng.choice([14.200, 7.050, 144.200, 432.100])
            df = rng.choice([0.002, 0.005, 0.010, 0.020])
            f2 = round(f1 + df, 4)
            imd_lo = round(2.0 * f1 - f2, 4)
            imd_hi = round(2.0 * f2 - f1, 4)
            iip3 = rng.choice([10.0, 15.0, 20.0, 25.0])
            pin = rng.choice([-30.0, -25.0, -20.0])
            imd3_dbc = 2.0 * (iip3 - pin)
            if lang == "zh":
                src = (
                    f"双音信号 f1 = {f1:.3f} MHz、f2 = {f2:.3f} MHz（每音输入功率 Pin = {pin:g} dBm）"
                    f"同时进入输入三阶截点 IIP3 = {iip3:g} dBm 的接收机前端。"
                    f"求两个最靠近通带的三阶互调（IMD3）产物频率，以及 IMD3 相对单音信号的抑制比（dBc）。"
                )
                gold = f"三阶互调产物位于 {imd_lo:.3f} MHz 与 {imd_hi:.3f} MHz，相对单音抑制比 ≈ {imd3_dbc:.1f} dBc。"
                expl = (
                    f"1. 频率位置：2f1 - f2 = {imd_lo:.3f} MHz，2f2 - f1 = {imd_hi:.3f} MHz。\n"
                    f"2. 互调抑制：IMD3 相对载波抑制 = 2 × (IIP3 - Pin) = 2 × ({iip3:g} - ({pin:g})) = {imd3_dbc:.1f} dBc。"
                )
            else:
                src = (
                    f"Two equal tones f1 = {f1:.3f} MHz and f2 = {f2:.3f} MHz at Pin = {pin:g} dBm each enter a receiver front end "
                    f"with IIP3 = {iip3:g} dBm. Find the two closest third-order intermodulation (IMD3) frequencies and IMD3 suppression (dBc)."
                )
                gold = f"IMD3 products at {imd_lo:.3f} MHz and {imd_hi:.3f} MHz; suppression = {imd3_dbc:.1f} dBc."
                expl = (
                    f"1. Frequencies: 2*f1 - f2 = {imd_lo:.3f} MHz and 2*f2 - f1 = {imd_hi:.3f} MHz.\n"
                    f"2. Suppression = 2 * (IIP3 - Pin) = 2 * ({iip3:g} - ({pin:g})) = {imd3_dbc:.1f} dBc."
                )
            out.append(_make_seed(
                sid, lang, "receiver", "circuit", src, gold,
                {"imd_lo_hz": round(imd_lo * 1e6, 1), "imd_hi_hz": round(imd_hi * 1e6, 1), "imd3_dbc": imd3_dbc},
                expl, None, "imd3_iip3",
            ))
    return out


def build_antenna_seeds(rng: random.Random, n: int = 100) -> list[dict]:
    out: list[dict] = []
    n_wire = int(round(n * 0.40))
    n_loop = int(round(n * 0.30))
    n_erp = n - n_wire - n_loop

    # 1. Dipole / GP / EFHW wire antennas
    hf_freqs = [3.55, 3.85, 7.05, 7.15, 10.12, 14.15, 14.25, 18.12, 21.2, 24.95, 28.4, 50.15, 145.0]
    for idx in range(1, n_wire + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        f_mhz = hf_freqs[(idx - 1) % len(hf_freqs)]
        sid = f"rf-ant-wire-{idx:03d}"
        if idx % 3 == 0:
            # EFHW 49:1 unun
            len_m = 142.5 / f_mhz
            z_ant = rng.choice([2200.0, 2450.0, 2700.0])
            turns_ratio = 7.0
            z_in = z_ant / (turns_ratio ** 2)
            if lang == "zh":
                src = (
                    f"端馈半波天线（EFHW）基频谐振于 f = {f_mhz:g} MHz（缩短系数 0.95，总长 L ≈ 142.5/f），"
                    f"端部馈电阻抗约 {z_ant:g} Ω，通过匝数比 1:7（阻抗比 1:49）的宽带变压器馈入 50 Ω 馈线。"
                    f"计算天线总长度（m）以及经 49:1 变换后的输入阻抗（Ω）。"
                )
                gold = f"EFHW 总长约 {len_m:.2f} m，经 49:1 变换后输入阻抗约 {z_in:.1f} Ω。"
                expl = (
                    f"1. 半波振子物理长度：L = 142.5 / {f_mhz:g} = {len_m:.2f} m。\n"
                    f"2. 阻抗变换：Zin = Z_ant / N² = {z_ant:g} / 7² = {z_ant:g} / 49 = {z_in:.1f} Ω（接近 50 Ω）。"
                )
            else:
                src = (
                    f"An end-fed half-wave (EFHW) antenna resonates at f = {f_mhz:g} MHz (L ≈ 142.5/f m) with end impedance "
                    f"{z_ant:g} ohm transformed by a 1:7 turns-ratio (1:49 impedance) unun. Find length (m) and transformed Zin (ohm)."
                )
                gold = f"Length ≈ {len_m:.2f} m; transformed Zin ≈ {z_in:.1f} ohm."
                expl = (
                    f"1. Half-wave length L = 142.5 / {f_mhz:g} = {len_m:.2f} m.\n"
                    f"2. Zin = {z_ant:g} / 7^2 = {z_ant:g} / 49 = {z_in:.1f} ohm."
                )
            out.append(_make_seed(
                sid, lang, "antenna", "circuit", src, gold,
                {"input_f_hz": round(f_mhz * 1e6, 1), "length_m": round(len_m, 3), "Zin_ohm": round(z_in, 2)},
                expl, None, "efhw_49_1",
            ))
        else:
            # Half-wave dipole & quarter-wave vertical
            len_dip = 142.5 / f_mhz
            leg = len_dip / 2.0
            if lang == "zh":
                src = f"为业余频段 f = {f_mhz:g} MHz 制作一副自由空间半波偶极子天线（含 0.95 端部缩短效应，L ≈ 142.5/f）。求总长度与单臂长度（m）。"
                gold = f"总长约 {len_dip:.2f} m，每侧振子单臂长约 {leg:.2f} m。"
                expl = f"1. 总长 L = 142.5 / {f_mhz:g} = {len_dip:.2f} m。\n2. 单臂长 L/2 = {leg:.2f} m。"
            else:
                src = f"Build a half-wave dipole resonant at f = {f_mhz:g} MHz (using 0.95 end-effect factor, L ≈ 142.5/f m). Find total length and each leg length (m)."
                gold = f"Total length ≈ {len_dip:.2f} m; each leg ≈ {leg:.2f} m."
                expl = f"1. Total length L = 142.5 / {f_mhz:g} = {len_dip:.2f} m.\n2. Each leg = L/2 = {leg:.2f} m."
            out.append(_make_seed(
                sid, lang, "antenna", "circuit", src, gold,
                {"input_f_hz": round(f_mhz * 1e6, 1), "length_m": round(len_dip, 3), "leg_m": round(leg, 3)},
                expl, None, "halfwave_dipole",
            ))

    # 2. Small transmitting magnetic loop: Q, narrow bandwidth, loop current & high capacitor voltage
    for idx in range(1, n_loop + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        f_mhz = rng.choice([7.05, 10.12, 14.1, 18.1, 21.2])
        f_hz = f_mhz * 1e6
        L_uh = rng.choice([2.2, 2.8, 3.2, 3.8])
        L_h = L_uh * 1e-6
        r_tot = rng.choice([0.15, 0.25, 0.35, 0.50])  # radiation + conductor loss resistance (ohm)
        p_w = rng.choice([10.0, 25.0, 50.0, 100.0])
        w = 2.0 * PI * f_hz
        xl = w * L_h
        c_f = 1.0 / (w * xl)
        q_val = xl / r_tot
        bw_hz = f_hz / q_val
        i_rms = math.sqrt(p_w / r_tot)
        vc_rms = i_rms * xl
        vc_peak = math.sqrt(2.0) * vc_rms
        sid = f"rf-ant-magloop-{idx:03d}"
        if lang == "zh":
            src = (
                f"小型发射磁环天线（Magnetic Loop）工作于 f = {f_mhz:g} MHz，环体电感 L = {L_uh:g} µH，"
                f"总等效串联电阻（辐射电阻 + 导体损耗电阻）R_tot = {r_tot:g} Ω，输入射频功率 P = {p_w:g} W。"
                f"计算谐振所需调谐电容 C、有载 Q 值、-3 dB 带宽 Δf、环内射频电流 I_rms 以及调谐电容两端射频峰值电压 Vc_peak。"
            )
            gold = (
                f"C ≈ {si_farad(c_f)}，Q ≈ {q_val:.0f}，带宽 Δf ≈ {bw_hz/1e3:.2f} kHz，"
                f"环电流 I_rms ≈ {i_rms:.1f} A，电容峰值耐压需求 Vc_peak ≈ {vc_peak/1e3:.2f} kV。"
            )
            expl = (
                f"1. 感抗 XL = 2πfL = 2π×{f_hz:.0f}×{L_h:.2e} = {xl:.1f} Ω；谐振电容 C = 1/(2πf·XL) = {si_farad(c_f)}。\n"
                f"2. Q = XL / R_tot = {xl:.1f} / {r_tot:g} = {q_val:.1f}；窄带宽 Δf = f / Q = {bw_hz/1e3:.2f} kHz。\n"
                f"3. 环电流 I_rms = √(P / R_tot) = √({p_w:g} / {r_tot:g}) = {i_rms:.2f} A。\n"
                f"4. 电容有效值电压 Vc_rms = I_rms × XL = {vc_rms:.0f} V，峰值电压 Vc_peak = √2 × Vc_rms = {vc_peak:.0f} V（{vc_peak/1e3:.2f} kV，必须使用高压真空/空气可变电容并注意防电击）。"
            )
        else:
            src = (
                f"A small transmitting magnetic loop operates at f = {f_mhz:g} MHz with loop inductance L = {L_uh:g} uH, "
                f"total series resistance (radiation + loss) R_tot = {r_tot:g} ohm, and TX power P = {p_w:g} W. "
                f"Compute tuning capacitance C, Q, 3-dB bandwidth Δf, loop current I_rms, and peak capacitor voltage Vc_peak."
            )
            gold = (
                f"C ≈ {si_farad(c_f)}, Q ≈ {q_val:.0f}, Δf ≈ {bw_hz/1e3:.2f} kHz, "
                f"I_rms ≈ {i_rms:.1f} A, Vc_peak ≈ {vc_peak/1e3:.2f} kV."
            )
            expl = (
                f"1. XL = 2*pi*f*L = {xl:.1f} ohm -> C = 1/(2*pi*f*XL) = {si_farad(c_f)}.\n"
                f"2. Q = XL/R_tot = {q_val:.1f}; bandwidth Δf = f/Q = {bw_hz/1e3:.2f} kHz.\n"
                f"3. I_rms = sqrt(P/R_tot) = {i_rms:.2f} A.\n"
                f"4. Vc_rms = I_rms*XL = {vc_rms:.0f} V; Vc_peak = sqrt(2)*Vc_rms = {vc_peak/1e3:.2f} kV (requires high-voltage vacuum/air variable capacitor)."
            )
        out.append(_make_seed(
            sid, lang, "antenna", "circuit", src, gold,
            {"input_f_hz": f_hz, "input_L_h": L_h, "C_f": c_f, "Q": round(q_val, 2), "bw_hz": round(bw_hz, 1),
             "I_rms_a": round(i_rms, 3), "Vc_peak_v": round(vc_peak, 1)},
            expl, None, "magnetic_loop",
        ))

    # 3. Yagi Gain / ERP / EIRP
    for idx in range(1, n_erp + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        p_tx = rng.choice([5.0, 10.0, 25.0, 50.0, 100.0])
        loss_db = rng.choice([1.0, 1.5, 2.0, 3.0])
        g_dbd = rng.choice([3.0, 6.0, 9.0, 11.0, 13.0])
        g_dbi = g_dbd + 2.15
        erp_w = p_tx * (10.0 ** ((g_dbd - loss_db) / 10.0))
        eirp_w = p_tx * (10.0 ** ((g_dbi - loss_db) / 10.0))
        sid = f"rf-ant-erp-{idx:03d}"
        if lang == "zh":
            src = (
                f"电台发射机输出功率 P = {p_tx:g} W，经损耗 {loss_db:g} dB 的同轴馈线馈入增益为 {g_dbd:g} dBd 的八木天线。"
                f"计算该天线的 dBi 增益（0 dBd = 2.15 dBi）、有效辐射功率 ERP（W）以及等效全向辐射功率 EIRP（W）。"
            )
            gold = f"天线增益 = {g_dbi:.2f} dBi，ERP ≈ {erp_w:.1f} W，EIRP ≈ {eirp_w:.1f} W。"
            expl = (
                f"1. 增益换算：G_dBi = {g_dbd:g} + 2.15 = {g_dbi:.2f} dBi。\n"
                f"2. 净增益（相对偶极子）= {g_dbd:g} - {loss_db:g} = {g_dbd - loss_db:g} dB → ERP = {p_tx:g} × 10^({g_dbd - loss_db:g}/10) = {erp_w:.1f} W。\n"
                f"3. 净增益（相对全向）= {g_dbi:.2f} - {loss_db:g} = {g_dbi - loss_db:.2f} dB → EIRP = {p_tx:g} × 10^({g_dbi - loss_db:.2f}/10) = {eirp_w:.1f} W。"
            )
        else:
            src = (
                f"A {p_tx:g} W transmitter drives a Yagi antenna with {g_dbd:g} dBd gain through {loss_db:g} dB of feedline loss. "
                f"Compute antenna gain in dBi (0 dBd = 2.15 dBi), ERP (W), and EIRP (W)."
            )
            gold = f"Gain = {g_dbi:.2f} dBi; ERP ≈ {erp_w:.1f} W; EIRP ≈ {eirp_w:.1f} W."
            expl = (
                f"1. G_dBi = {g_dbd:g} + 2.15 = {g_dbi:.2f} dBi.\n"
                f"2. Net dBd = {g_dbd - loss_db:g} dB -> ERP = {p_tx:g} * 10^({g_dbd - loss_db:g}/10) = {erp_w:.1f} W.\n"
                f"3. Net dBi = {g_dbi - loss_db:.2f} dB -> EIRP = {p_tx:g} * 10^({g_dbi - loss_db:.2f}/10) = {eirp_w:.1f} W."
            )
        out.append(_make_seed(
            sid, lang, "antenna", "circuit", src, gold,
            {"g_dbi": round(g_dbi, 2), "erp_w": round(erp_w, 2), "eirp_w": round(eirp_w, 2)},
            expl, None, "yagi_erp_eirp",
        ))
    return out


def build_bias_and_fault_seeds(rng: random.Random, n: int = 100) -> list[dict]:
    out: list[dict] = []
    n_bias = n // 2
    n_fault = n - n_bias

    candidates = []
    for vcc in (9.0, 12.0, 13.8, 15.0, 18.0):
        for rb1, rb2 in ((33e3, 8.2e3), (47e3, 10e3), (56e3, 12e3), (68e3, 15e3), (27e3, 6.8e3), (39e3, 10e3)):
            for rc, re_ohm in ((1.5e3, 330.0), (2.2e3, 470.0), (3.3e3, 680.0), (1.8e3, 390.0), (2.7e3, 560.0)):
                for beta in (80, 100, 120, 150):
                    op = bjt_divider_bias(vcc, rb1, rb2, rc, re_ohm, beta)
                    if op["Ic_a"] > 0.3e-3 and op["Vce_v"] >= 1.5 and op["Ve_v"] >= 0.4:
                        candidates.append((vcc, rb1, rb2, rc, re_ohm, beta, op))
    rng.shuffle(candidates)

    # 1. Normal DC bias operating point (50 seeds)
    for idx, (vcc, rb1, rb2, rc, re_ohm, beta, op) in enumerate(candidates[:n_bias], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        sid = f"rf-bias-{idx:03d}"
        net = (
            f"* NPN divider bias\nVcc vcc 0 {vcc}\nRb1 vcc b {rb1}\nRb2 b 0 {rb2}\n"
            f"Rc vcc c {rc}\nRe e 0 {re_ohm}\nQ1 c b e QNPN\n.model QNPN NPN(BF={beta})\n"
        )
        if lang == "zh":
            src = (
                f"NPN 分压式偏置放大电路：Vcc = {vcc:g} V，Rb1 = {rb1/1e3:g} kΩ，Rb2 = {rb2/1e3:g} kΩ，"
                f"Rc = {rc/1e3:g} kΩ，Re = {re_ohm:g} Ω，β = {beta}，取 VBE = 0.7 V。"
                f"用戴维南等效法计算静态工作点 Vb、Ve、Vc、Vce 与集电极电流 Ic。"
            )
            gold = (
                f"Vb ≈ {op['Vb_v']:.2f} V，Ve ≈ {op['Ve_v']:.2f} V，Vc ≈ {op['Vc_v']:.2f} V，"
                f"Vce ≈ {op['Vce_v']:.2f} V，Ic ≈ {op['Ic_a']*1e3:.2f} mA。"
            )
            expl = (
                f"1. 戴维南等效：Vth = Vcc·Rb2/(Rb1+Rb2) = {op['Vth_v']:.3f} V，Rth = Rb1∥Rb2 = {op['Rth_ohm']/1e3:.3f} kΩ。\n"
                f"2. 发射极电流：Ie = (Vth - 0.7) / (Re + Rth/(β+1)) = {op['Ie_a']*1e3:.3f} mA，Ic = β/(β+1)·Ie = {op['Ic_a']*1e3:.3f} mA。\n"
                f"3. 节点电压：Ve = Ie·Re = {op['Ve_v']:.3f} V，Vb = Ve + 0.7 = {op['Vb_v']:.3f} V，Vc = Vcc - Ic·Rc = {op['Vc_v']:.3f} V，Vce = {op['Vce_v']:.3f} V。"
            )
        else:
            src = (
                f"NPN voltage-divider bias amplifier: Vcc = {vcc:g} V, Rb1 = {rb1/1e3:g} kohm, Rb2 = {rb2/1e3:g} kohm, "
                f"Rc = {rc/1e3:g} kohm, Re = {re_ohm:g} ohm, beta = {beta}, VBE = 0.7 V. "
                f"Use Thevenin equivalent to compute Vb, Ve, Vc, Vce, and Ic."
            )
            gold = (
                f"Vb ≈ {op['Vb_v']:.2f} V, Ve ≈ {op['Ve_v']:.2f} V, Vc ≈ {op['Vc_v']:.2f} V, "
                f"Vce ≈ {op['Vce_v']:.2f} V, Ic ≈ {op['Ic_a']*1e3:.2f} mA."
            )
            expl = (
                f"1. Thevenin: Vth = {op['Vth_v']:.3f} V, Rth = {op['Rth_ohm']/1e3:.3f} kohm.\n"
                f"2. Ie = (Vth - 0.7) / (Re + Rth/(beta+1)) = {op['Ie_a']*1e3:.3f} mA; Ic = {op['Ic_a']*1e3:.3f} mA.\n"
                f"3. Ve = {op['Ve_v']:.3f} V, Vb = {op['Vb_v']:.3f} V, Vc = {op['Vc_v']:.3f} V, Vce = {op['Vce_v']:.3f} V."
            )
        out.append(_make_seed(
            sid, lang, "bias", "circuit", src, gold,
            {"Vb_v": round(op["Vb_v"], 3), "Ve_v": round(op["Ve_v"], 3), "Vc_v": round(op["Vc_v"], 3), "Ic_a": round(op["Ic_a"], 6)},
            expl, net, "NPN divider bias",
        ))

    # 2. Fault-injection multimeter diagnosis (50 seeds)
    fault_kinds = ("Rb1_open", "Rb2_open", "Re_open", "Rc_open", "Ce_short")
    for idx, (vcc, rb1, rb2, rc, re_ohm, beta, op) in enumerate(candidates[n_bias : n_bias + n_fault], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        fk = fault_kinds[(idx - 1) % len(fault_kinds)]
        sid = f"rf-fault-{idx:03d}"
        if fk == "Rb1_open":
            f_vb, f_ve, f_vc = 0.0, 0.0, vcc
            diag_zh = "上偏置电阻 Rb1 开路（基极失去直流偏置电压，晶体管完全截止，Vc 上升至接近 Vcc）"
            diag_en = "Upper bias resistor Rb1 is open (base pulled to 0 V through Rb2, transistor in cutoff, Vc rises to Vcc)"
        elif fk == "Rb2_open":
            # Base fed only through Rb1 -> high Ib -> heavy saturation (Ve ≈ Vcc*Re/(Rc+Re) approx, Vce_sat ≈ 0.2V)
            ic_sat = (vcc - 0.2) / (rc + re_ohm)
            f_ve = ic_sat * re_ohm
            f_vb = f_ve + 0.75
            f_vc = f_ve + 0.2
            diag_zh = "下偏置电阻 Rb2 开路（基极分压抬升导致基极电流过大，晶体管进入深度饱和，Vce 骤降至约 0.2 V）"
            diag_en = "Lower bias resistor Rb2 is open (excess base drive drives BJT into deep saturation, Vce collapses to ~0.2 V)"
        elif fk == "Re_open":
            f_vb = op["Vth_v"]
            f_ve = max(0.0, op["Vth_v"] - 0.65)
            f_vc = vcc
            diag_zh = "发射极电阻 Re 开路（发射极无直流对地通路，Ic ≈ 0，Vc 升至 Vcc 且 Vb ≈ 戴维南空载分压 Vth）"
            diag_en = "Emitter resistor Re is open (no DC emitter current path to ground, Ic ≈ 0, Vc ≈ Vcc and Vb ≈ unloaded Vth)"
        elif fk == "Rc_open":
            # Collector disconnected from Vcc; base-emitter diode still conducts through Rth and Re
            ib_only = max(0.0, (op["Vth_v"] - 0.7) / (op["Rth_ohm"] + re_ohm))
            f_ve = ib_only * re_ohm
            f_vb = f_ve + 0.7
            f_vc = f_ve + 0.1
            diag_zh = "集电极负载电阻 Rc 开路（集电极失去供电电压，Vc 跌落至接近 Ve 甚至低于 Vb，集电结正偏）"
            diag_en = "Collector resistor Rc is open (collector loses Vcc supply, Vc drops near Ve / below Vb)"
        else:  # Ce_short (emitter bypass capacitor shorted to ground -> Re shorted!)
            ib_s = (op["Vth_v"] - 0.7) / op["Rth_ohm"]
            ic_s = min(beta * ib_s, (vcc - 0.2) / rc)
            f_ve = 0.0
            f_vb = 0.72
            f_vc = max(0.2, vcc - ic_s * rc)
            diag_zh = "发射极旁路电容 Ce 击穿短路（将 Re 直接对地短接，Ve = 0 V，Vb 被钳位在约 0.7 V，集电极电流剧增致 Vc 骤降或饱和）"
            diag_en = "Emitter bypass capacitor Ce is shorted (shorts Re to ground: Ve = 0 V, Vb clamped ~0.7 V, heavy Ic pulls Vc down near saturation)"

        if lang == "zh":
            src = (
                f"故障排查（NPN 共射放大器，带发射极旁路电容 Ce）：标称参数 Vcc = {vcc:g} V，Rb1 = {rb1/1e3:g} kΩ，"
                f"Rb2 = {rb2/1e3:g} kΩ，Rc = {rc/1e3:g} kΩ，Re = {re_ohm:g} Ω，β = {beta}"
                f"（正常静态工作点 Vb ≈ {op['Vb_v']:.2f} V，Ve ≈ {op['Ve_v']:.2f} V，Vc ≈ {op['Vc_v']:.2f} V）。\n"
                f"现用万用表实测异常直流电压：Vb = {f_vb:.2f} V，Ve = {f_ve:.2f} V，Vc = {f_vc:.2f} V。"
                f"请判断最可能的单一器件故障及物理原因。"
            )
            gold = f"故障诊断：{diag_zh}。"
            expl = (
                f"1. 对比正常值（Vb={op['Vb_v']:.2f}V, Ve={op['Ve_v']:.2f}V, Vc={op['Vc_v']:.2f}V）与实测值（Vb={f_vb:.2f}V, Ve={f_ve:.2f}V, Vc={f_vc:.2f}V）。\n"
                f"2. 结论：{diag_zh}。"
            )
        else:
            src = (
                f"Fault diagnosis (NPN common-emitter amplifier with emitter bypass cap Ce): Vcc = {vcc:g} V, "
                f"Rb1 = {rb1/1e3:g} kohm, Rb2 = {rb2/1e3:g} kohm, Rc = {rc/1e3:g} kohm, Re = {re_ohm:g} ohm, beta = {beta} "
                f"(normal DC voltages: Vb ≈ {op['Vb_v']:.2f} V, Ve ≈ {op['Ve_v']:.2f} V, Vc ≈ {op['Vc_v']:.2f} V).\n"
                f"Measured faulty DC voltages: Vb = {f_vb:.2f} V, Ve = {f_ve:.2f} V, Vc = {f_vc:.2f} V. "
                f"Identify the most likely single component fault and explain why."
            )
            gold = f"Fault diagnosis: {diag_en}."
            expl = (
                f"1. Compare normal (Vb={op['Vb_v']:.2f}V, Ve={op['Ve_v']:.2f}V, Vc={op['Vc_v']:.2f}V) vs measured (Vb={f_vb:.2f}V, Ve={f_ve:.2f}V, Vc={f_vc:.2f}V).\n"
                f"2. Diagnosis: {diag_en}."
            )
        out.append(_make_seed(
            sid, lang, "fault", "fault", src, gold,
            {"fault_kind": fk, "measured_Vb_v": round(f_vb, 2), "measured_Ve_v": round(f_ve, 2), "measured_Vc_v": round(f_vc, 2)},
            expl, None, f"fault={fk}",
        ))
    return out


def build_all(per_family: int = 100, seed: int = SEED_DEFAULT,
              out_path: Path = SEEDS_OUT, manifest_path: Path = MANIFEST_OUT) -> dict:
    rng = random.Random(seed)
    seeds = (
        build_oscillator_seeds(rng, per_family)
        + build_impedance_match_seeds(rng, per_family)
        + build_receiver_cascade_seeds(rng, per_family)
        + build_antenna_seeds(rng, per_family)
        + build_bias_and_fault_seeds(rng, per_family)
    )
    ids = [s["id"] for s in seeds]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate RF electronics seed IDs")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, seeds)

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "random_seed": seed,
        "ngspice_available": shutil.which("ngspice") is not None,
        "seed_path": str(out_path.relative_to(ROOT)).replace("\\", "/") if out_path.is_relative_to(ROOT) else str(out_path),
        "license": LICENSE_LABEL,
        "counts": {
            "total": len(seeds),
            "by_lang": dict(Counter(s["lang"] for s in seeds)),
            "by_kind": dict(Counter(s["circuit_kind"] for s in seeds)),
            "with_netlist": sum(1 for s in seeds if s.get("netlist")),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build deterministic RF & analog electronics seeds")
    p.add_argument("--per-family", type=int, default=100)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--out", default=str(SEEDS_OUT))
    p.add_argument("--manifest", default=str(MANIFEST_OUT))
    args = p.parse_args(argv)
    m = build_all(args.per_family, args.seed, Path(args.out), Path(args.manifest))
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
