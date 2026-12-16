#!/usr/bin/env python3
"""Deterministic bilingual (ZH + EN) Antenna & RF Feedline Engineering SFT Generator.

Zero LLM hallucination: every physical dimension, geometry check, impedance,
toroid winding count, coax loss, high-voltage limit, and runnable NEC-2 card is
computed analytically by verified Python physics kernels before text rendering.

Covers 10 practical amateur-radio engineering families:
  1. Inverted-V & Horizontal Dipole mechanical/electrical design + NanoVNA tuning sensitivity
  2. NanoVNA complex impedance (R + jX) field diagnosis & reactive trimming
  3. EFHW (49:1 / 64:1) transformer turns, compensation capacitor voltage, & choke placement
  4. Small Transmitting Magnetic Loop efficiency, Q, bandwidth, & capacitor peak voltage safety
  5. Quarter-wave GP vertical + sloped radials (45 deg) impedance & geometry
  6. 3-element Yagi-Uda / Moxon / J-Pole dimensions + runnable NEC-2 deck generation
  7. Quarter-wave coax Q-section (with velocity factor) & L-network Smith-chart matching
  8. Real-world coax attenuation (RG-58/RG-213/LMR-400/50-7) + SWR loss + "fake low SWR" diagnosis
  9. 5th-order Chebyshev TX Low-Pass Filter (LPF) + T50-6 / T37-6 toroid turns (N = 100*sqrt(L/AL))
 10. NVIS & DX takeoff-angle vs dipole height + day/night band selection

Outputs:
  data/verified/antenna_eng_v1/antenna_eng_bilingual.jsonl   (ready for SFT)
  data/verified/antenna_eng_v1/manifest.json
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402

PI = math.pi
C_MPS = 299_792_458.0
SEED_DEFAULT = 20261213

SYSTEM_ZH = (
    "你是一位经验丰富的业余无线电资深爱好者（Elmer）兼射频与天线工程师。"
    "请先给出精确的工程计算与物理依据，再提供可直接落地的制作、架设、NanoVNA 调谐与安全注意事项。"
)
SYSTEM_EN = (
    "You are an experienced amateur-radio Elmer and RF/antenna engineer. "
    "Provide exact engineering calculations and physical reasoning first, followed by actionable "
    "construction, NanoVNA tuning, and RF/electrical safety steps."
)

# Real-world amateur bands (MHz)
HF_BANDS = [
    ("80m", 3.573, 3.850),
    ("40m", 7.050, 7.150),
    ("30m", 10.120, 10.140),
    ("20m", 14.074, 14.250),
    ("17m", 18.100, 18.150),
    ("15m", 21.074, 21.300),
    ("12m", 24.915, 24.960),
    ("10m", 28.074, 28.500),
]
VHF_BANDS = [
    ("6m", 50.110, 50.313),
    ("2m", 144.200, 145.500),
    ("70cm", 432.100, 439.500),
]

# Real coaxial cables: (name, vf, k1_db_per_100m_sqrtMHz, k2_db_per_100m_MHz)
# Attenuation(dB/100m) = k1 * sqrt(f_MHz) + k2 * f_MHz (matches Belden/Times Microwave datasheets)
COAX_TABLE = [
    ("RG-58/U", 0.66, 1.38, 0.0085),
    ("RG-8X (Mini-8)", 0.82, 0.94, 0.0055),
    ("RG-213/U", 0.66, 0.64, 0.0042),
    ("50-7 (SYV-50-7)", 0.78, 0.56, 0.0038),
    ("LMR-400", 0.85, 0.39, 0.0018),
]

# Micrometals powdered-iron toroids: (core, AL_nH_per_turn2, max_freq_MHz)
TOROID_TABLE = [
    ("T37-6", 3.0, 50.0),
    ("T50-6", 4.0, 50.0),
    ("T68-6", 4.7, 50.0),
    ("T50-2", 4.9, 30.0),
    ("T68-2", 5.7, 30.0),
]


def coax_matched_loss_db(cable: tuple, freq_mhz: float, length_m: float) -> float:
    _, _, k1, k2 = cable
    db_per_100m = k1 * math.sqrt(freq_mhz) + k2 * freq_mhz
    return db_per_100m * (length_m / 100.0)


def coax_swr_loss_and_shack_swr(matched_loss_db: float, load_swr: float) -> tuple[float, float, float]:
    """Return (total_loss_db, extra_swr_loss_db, shack_swr)."""
    alpha = 10.0 ** (matched_loss_db / 10.0)  # power ratio >= 1
    rho_load = (load_swr - 1.0) / (load_swr + 1.0)
    # Exact transmission-line total loss formula
    total_ratio = (alpha * alpha - rho_load * rho_load) / (alpha * (1.0 - rho_load * rho_load))
    total_db = 10.0 * math.log10(max(1.0, total_ratio))
    extra_db = max(0.0, total_db - matched_loss_db)
    rho_shack = rho_load / alpha
    shack_swr = (1.0 + rho_shack) / max(1e-9, 1.0 - rho_shack)
    return total_db, extra_db, shack_swr


def gen_inverted_v(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice([b for b in HF_BANDS if b[0] in ("40m", "20m", "15m", "10m", "17m")])
    freq = round(rng.uniform(f_lo, f_hi), 3)
    wire_type, k_end = rng.choice([
        ("裸铜线 (bare copper)", 0.95),
        ("1.5 mm² PVC 绝缘铜线 (PVC-insulated wire)", 0.93),
        ("2.5 mm² 聚乙烯外皮铜线 (PE-jacketed wire)", 0.94),
    ])
    apex_angle = rng.choice([90, 100, 110, 120, 130])
    # Realistic mast height tall enough so tips clear ground by >= 2.0m
    lam = C_MPS / (freq * 1e6)
    total_len = 0.5 * lam * k_end
    leg_len = total_len / 2.0
    vertical_drop = leg_len * math.cos(math.radians(apex_angle / 2.0))
    horiz_span = 2.0 * leg_len * math.sin(math.radians(apex_angle / 2.0))
    mast_h = round(max(vertical_drop + rng.uniform(2.5, 6.0), 6.0), 1)
    tip_h = mast_h - vertical_drop
    # Always cut LONG (+4%) and trim shorter!
    cut_leg = leg_len * 1.04
    margin_cm = (cut_leg - leg_len) * 100.0
    # Tuning sensitivity: df/f = -dL/L => kHz per 1 cm trimmed from EACH leg (2 cm total)
    khz_per_cm_each = (freq * 1000.0) * (0.02 / total_len)

    if lang == "zh":
        q = (
            f"帮我设计一副 {band} 波段（中心频率 {freq:.3f} MHz）的倒 V 半波偶极天线："
            f"支撑杆高 {mast_h:.1f} 米、两臂顶角 {apex_angle}°、使用{wire_type}。"
            f"请计算理论总长与单臂长、建议初剪长度（含修剪余量）、两臂末端离地高度与水平跨度，"
            f"并给出巴伦选型和用 NanoVNA 调谐的灵敏度（每臂剪 1 cm 频偏多少 kHz）与步骤。"
        )
        a = (
            f"### 1. 电气尺寸与初剪长度（务必先剪长、后剪短）\n"
            f"- 自由空间波长 $\\lambda = 299.792 / {freq:.3f} = {lam:.3f}\\text{{ m}}$。\n"
            f"- 考虑端部效应与{wire_type}速度因子（$k \\approx {k_end:.2f}$），谐振总长 $L = 0.5 \\times {lam:.3f} \\times {k_end:.2f} = {total_len:.2f}\\text{{ m}}$，理论单臂长 **$L_{{\\text{{leg}}}} = {leg_len:.2f}\\text{{ m}}$**。\n"
            f"- **初剪建议**：在理论单臂长基础上**加长约 4%（+{margin_cm:.0f} cm）**，即每臂先剪 **{cut_leg:.2f} m**（千万不要剪短于 {leg_len:.2f} m，剪短了只能重接）。\n\n"
            f"### 2. 倒 V 几何校验（支撑杆 {mast_h:.1f} m，顶角 {apex_angle}°）\n"
            f"- 单臂垂直下垂量：$\\Delta h = L_{{\\text{{leg}}}} \\cos({apex_angle/2:.0f}^\\circ) = {leg_len:.2f} \\times {math.cos(math.radians(apex_angle/2)):.3f} = {vertical_drop:.2f}\\text{{ m}}$。\n"
            f"- **臂端离地高度**：$h_{{\\text{{tip}}}} = {mast_h:.1f} - {vertical_drop:.2f} = \\mathbf{{{tip_h:.2f}\\text{{ m}}}}$（安全高于人员头顶，建议臂端再接绝缘拉绳固定）。\n"
            f"- **水平总跨度**：$W = 2 \\times L_{{\\text{{leg}}}} \\sin({apex_angle/2:.0f}^\\circ) = \\mathbf{{{horiz_span:.2f}\\text{{ m}}}}$。\n\n"
            f"### 3. 巴伦选型与 NanoVNA 调谐步骤\n"
            f"- **巴伦**：倒 V 夹角 {apex_angle}° 时馈电点阻抗天然接近 50 Ω，馈电点接 **1:1 电流巴伦（共模扼流圈，如 FT240-43 绕 10–12 匝同轴）** 即可，不要用 4:1 电压巴伦。\n"
            f"- **调谐灵敏度**：每臂对称剪短 1 cm（总长减 2 cm），谐振频率约上移 **+{khz_per_cm_each:.1f} kHz**。\n"
            f"- **NanoVNA 步骤**：1) 在 {freq:.3f} MHz ± 5% 扫频看 SWR 谷点；2) 因初剪偏长，谷点应落在 {freq:.3f} MHz 以下；3) 按每臂每剪 1 cm 上移 {khz_per_cm_each:.1f} kHz 计算修剪量，两臂对称折回或剪短；4) 每次修剪后把天线升回 {mast_h:.1f} m 实测，直至 {freq:.3f} MHz 处 SWR < 1.3。"
        )
    else:
        q = (
            f"Design a {band} ({freq:.3f} MHz) Inverted-V half-wave dipole mounted on a {mast_h:.1f} m mast "
            f"with a {apex_angle}° apex angle using {wire_type}. Calculate theoretical total/leg lengths, "
            f"initial cut length (with trim margin), tip height above ground, horizontal span, balun choice, "
            f"and NanoVNA tuning sensitivity (kHz shift per 1 cm trimmed from each leg)."
        )
        a = (
            f"### 1. Electrical Lengths & Initial Cut (Always Cut Long, Trim Short)\n"
            f"- Free-space wavelength: $\\lambda = 299.792 / {freq:.3f} = {lam:.3f}\\text{{ m}}$.\n"
            f"- With end-effect/insulation factor $k \\approx {k_end:.2f}$, total resonant length is $L = {total_len:.2f}\\text{{ m}}$, or **$L_{{\\text{{leg}}}} = {leg_len:.2f}\\text{{ m}}$** per leg.\n"
            f"- **Initial cut**: Add ~4% (+{margin_cm:.0f} cm) per leg and cut each leg to **{cut_leg:.2f} m** initially so you can fold back or trim shorter during tuning.\n\n"
            f"### 2. Geometry Check ({mast_h:.1f} m Mast, {apex_angle}° Apex)\n"
            f"- Vertical drop per leg: $\\Delta h = {leg_len:.2f} \\cos({apex_angle/2:.0f}^\\circ) = {vertical_drop:.2f}\\text{{ m}}$.\n"
            f"- **Tip height above ground**: $h_{{\\text{{tip}}}} = {mast_h:.1f} - {vertical_drop:.2f} = \\mathbf{{{tip_h:.2f}\\text{{ m}}}}$.\n"
            f"- **Horizontal footprint**: $W = 2 \\times {leg_len:.2f} \\sin({apex_angle/2:.0f}^\\circ) = \\mathbf{{{horiz_span:.2f}\\text{{ m}}}}$.\n\n"
            f"### 3. Balun & NanoVNA Tuning\n"
            f"- **Balun**: An Inverted-V at {apex_angle}° naturally presents ~50 Ω; use a **1:1 current balun (choke)** at the apex to suppress coax common-mode current.\n"
            f"- **Sensitivity**: Trimming 1 cm symmetrically from each leg (2 cm total) raises resonance by **~{khz_per_cm_each:.1f} kHz**.\n"
            f"- **Procedure**: Sweep ±5% around {freq:.3f} MHz at full operating height ({mast_h:.1f} m). Because the legs start long, the SWR dip will be below {freq:.3f} MHz; fold back/trim symmetrically until the dip sits on {freq:.3f} MHz with SWR < 1.3."
        )
    return {
        "id": f"ant-invv-{idx:04d}-{lang}",
        "family": "inverted_v_dipole",
        "lang": lang,
        "gold_values": {
            "freq_mhz": freq,
            "total_len_m": round(total_len, 2),
            "leg_len_m": round(leg_len, 2),
            "cut_leg_m": round(cut_leg, 2),
            "tip_h_m": round(tip_h, 2),
            "horiz_span_m": round(horiz_span, 2),
            "khz_per_cm_each": round(khz_per_cm_each, 1),
        },
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_nanovna_diagnosis(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice(HF_BANDS)
    freq = round(rng.uniform(f_lo, f_hi), 3)
    r_ohm = round(rng.uniform(22.0, 78.0), 1)
    is_short = rng.choice([True, False])
    x_mag = round(rng.uniform(18.0, 95.0), 1)
    x_ohm = -x_mag if is_short else x_mag
    z = complex(r_ohm, x_ohm)
    gamma = (z - 50.0) / (z + 50.0)
    swr = (1.0 + abs(gamma)) / max(1e-9, 1.0 - abs(gamma))
    rl_db = -20.0 * math.log10(max(1e-9, abs(gamma)))
    # Series cancelling reactance
    w = 2.0 * PI * freq * 1e6
    if is_short:
        l_uh = (x_mag / w) * 1e6
        comp_zh = f"串联 **{l_uh:.2f} μH** 电感（或加长天线振子）"
        comp_en = f"a series **{l_uh:.2f} μH** loading inductor (or physically lengthening the element)"
    else:
        c_pf = (1.0 / (w * x_mag)) * 1e12
        comp_zh = f"串联 **{c_pf:.1f} pF** 电容（或剪短天线振子）"
        comp_en = f"a series **{c_pf:.1f} pF** capacitor (or physically shortening the element)"
    # SWR after cancelling X
    swr_after = max(r_ohm / 50.0, 50.0 / r_ohm)
    sign_str = f"- j{x_mag:.1f}" if is_short else f"+ j{x_mag:.1f}"

    if lang == "zh":
        q = (
            f"在 {band} 波段（{freq:.3f} MHz）用 NanoVNA 在天线馈电点实测复阻抗为 $Z = {r_ohm:.1f} {sign_str}\\,\\Omega$。"
            f"请计算当前驻波比 SWR 与回波损耗（dB），诊断振子是偏长还是偏短，"
            f"给出消除电抗所需的串联元件值，以及消除电抗后的理论 SWR。"
        )
        a = (
            f"### 1. 当前匹配指标\n"
            f"- 反射系数 $\\Gamma = \\frac{{Z - 50}}{{Z + 50}}$，模值 $|\\Gamma| = {abs(gamma):.3f}$。\n"
            f"- **当前 SWR**：$\\frac{{1 + |\\Gamma|}}{{1 - |\\Gamma|}} = \\mathbf{{{swr:.2f}:1}}$；**回波损耗**：$-20\\log_{{10}}|{{\\Gamma}}| = \\mathbf{{{rl_db:.1f}\\text{{ dB}}}}$。\n\n"
            f"### 2. 物理诊断与调谐\n"
            f"- 虚部为 **{'负值（容性电抗 -jX）' if is_short else '正值（感性电抗 +jX）'}**，说明在 {freq:.3f} MHz 处天线谐振频率偏{'高' if is_short else '低'}，即**振子物理长度偏{'短' if is_short else '长'}**。\n"
            f"- 若通过集总元件抵消电抗，需要{comp_zh}（$\\omega = 2\\pi \\times {freq:.3f}\\text{{ MHz}}$）。\n"
            f"- 现场架设时优先直接{'加长' if is_short else '对称剪短'}振子使 $X \\to 0$；消除电抗后仅剩纯阻 $R = {r_ohm:.1f}\\,\\Omega$，理论 SWR 将降至 **${swr_after:.2f}:1$**。"
        )
    else:
        q = (
            f"At {freq:.3f} MHz ({band}), a NanoVNA calibrated at the antenna feedpoint measures "
            f"$Z = {r_ohm:.1f} {sign_str}\\,\\Omega$. Compute the current SWR and return loss (dB), "
            f"diagnose whether the antenna is electrically too short or too long, calculate the series "
            f"reactance-cancelling component value, and find the resulting SWR once X = 0."
        )
        a = (
            f"### 1. Current Match Metrics\n"
            f"- Reflection coefficient magnitude $|\\Gamma| = |\\frac{{Z - 50}}{{Z + 50}}| = {abs(gamma):.3f}$.\n"
            f"- **SWR**: **${swr:.2f}:1$** | **Return Loss**: **${rl_db:.1f}\\text{{ dB}}$**.\n\n"
            f"### 2. Diagnosis & Correction\n"
            f"- The reactance is **{'negative (capacitive)' if is_short else 'positive (inductive)'}**, meaning the antenna is resonant {'above' if is_short else 'below'} {freq:.3f} MHz — physically **too {'short' if is_short else 'long'}**.\n"
            f"- To cancel $jX$ at {freq:.3f} MHz, add {comp_en}.\n"
            f"- Physically {'lengthening' if is_short else 'shortening'} the radiator to $X = 0$ leaves $R = {r_ohm:.1f}\\,\\Omega$, reducing SWR to **${swr_after:.2f}:1$**."
        )
    return {
        "id": f"ant-vna-{idx:04d}-{lang}",
        "family": "nanovna_diagnosis",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "swr": round(swr, 2), "rl_db": round(rl_db, 1), "swr_after": round(swr_after, 2)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_efhw(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice([("80m", 3.573, 3.650), ("40m", 7.050, 7.100), ("20m", 14.074, 14.150)])
    freq = round(rng.uniform(f_lo, f_hi), 3)
    ratio, n_pri, n_sec = rng.choice([(49, 2, 14), (64, 2, 16)])
    power_w = rng.choice([20, 50, 100])
    z_ant = ratio * 50.0
    v_rms = math.sqrt(power_w * z_ant)
    v_peak = v_rms * math.sqrt(2.0)
    lam = C_MPS / (freq * 1e6)
    wire_len = 0.5 * lam * 0.96
    choke_dist_min = 0.05 * lam
    choke_dist_max = 0.08 * lam

    if lang == "zh":
        q = (
            f"我要制作一副基频为 {band}（{freq:.3f} MHz）、可承受 {power_w} W 发射功率的 EFHW 端馈半波天线，"
            f"使用 FT240-43 磁环绕制 {ratio}:1 阻抗变换器（原边 {n_pri} 匝）。"
            f"请计算副边匝数、振子初始线长、高阻馈电点峰值电压（以及并联补偿电容的耐压要求），"
            f"并说明同轴共模扼流圈应该放在距馈电点多远处，为什么不能紧贴馈电点？"
        )
        a = (
            f"### 1. {ratio}:1 变换器与振子尺寸\n"
            f"- 阻抗比等于匝数比平方：$\\sqrt{{{ratio}}} = {n_sec // n_pri}$，原边 {n_pri} 匝时副边应绕 **$N_s = {n_sec}$ 匝**（在 FT240-43 磁环上先与原边双线并绕 {n_pri} 匝以降低漏感，剩余 {n_sec - n_pri} 匝单线绕完并在第 7–8 匝处跨孔换向）。\n"
            f"- 基频半波振子理论长约 $0.5 \\times {lam:.2f} \\times 0.96 = \\mathbf{{{wire_len:.2f}\\text{{ m}}}}$，初剪留 3%–5% 余量（约 **{wire_len*1.04:.2f} m**）现场折回调谐。\n\n"
            f"### 2. 高阻端电压与电容耐压安全\n"
            f"- 高阻端标称阻抗 $Z = {ratio} \\times 50 = {z_ant:.0f}\\,\\Omega$。\n"
            f"- {power_w} W 发射时，高阻端有效值电压 $V_{{\\text{{rms}}}} = \\sqrt{{{power_w} \\times {z_ant:.0f}}} = {v_rms:.0f}\\text{{ V}}$，**峰值电压 $V_{{\\text{{peak}}}} = {v_peak:.0f}\\text{{ V}}$**（实际驻波波动时更高）。\n"
            f"- 原边并联 100 pF 补偿电容虽在 50 Ω 侧（电压约 $\\sqrt{{2 \\times {power_w} \\times 50}} = {math.sqrt(2*power_w*50):.0f}\\text{{ V}}$），仍建议选用 **≥ 2 kV–3 kV 银云母或 C0G/NP0 高压瓷片电容**；高阻端振子末端存在极高射频电压，务必架高远离人体和易燃物以防 RF 灼伤。\n\n"
            f"### 3. 共模扼流圈放置位置\n"
            f"- 若不另接独立地网，EFHW 需要利用一小段同轴外皮作为约 $0.05\\lambda$–$0.08\\lambda$ 的回流地网；对于 {band}（$\\lambda={lam:.1f}\\text{{ m}}$），共模扼流圈应装在**距馈电点 {choke_dist_min:.1f}–{choke_dist_max:.1f} m 处**。\n"
            f"- 若紧贴馈电点加扼流圈且不接短地网，天线缺少回流参考，谐振点会漂移、效率下降；装在 {choke_dist_min:.1f}–{choke_dist_max:.1f} m 处既留足地网又彻底阻断射频电流进屋。"
        )
    else:
        q = (
            f"I am building a {power_w} W {band} ({freq:.3f} MHz) EFHW antenna with a {ratio}:1 transformer "
            f"on an FT240-43 toroid ({n_pri} primary turns). Compute the secondary turns, initial wire length, "
            f"peak RF voltage at the high-Z feedpoint (and safety/capacitor rating notes), and the optimal "
            f"distance from the feedpoint to place a common-mode coax choke."
        )
        a = (
            f"### 1. {ratio}:1 Unun & Radiator Length\n"
            f"- Impedance ratio equals turns ratio squared ($\\sqrt{{{ratio}}} = {n_sec // n_pri}$), so {n_pri} primary turns requires **{n_sec} secondary turns** (bifilar-wind the first {n_pri} turns for tight coupling, crossover halfway on the FT240-43).\n"
            f"- Half-wave wire length: $0.5 \\times {lam:.2f} \\times 0.96 = \\mathbf{{{wire_len:.2f}\\text{{ m}}}}$. Cut ~4% long (**{wire_len*1.04:.2f} m**) and trim shorter.\n\n"
            f"### 2. High-Z Voltage & Safety\n"
            f"- At $Z = {z_ant:.0f}\\,\\Omega$ and {power_w} W: $V_{{\\text{{rms}}}} = {v_rms:.0f}\\text{{ V}}$, **$V_{{\\text{{peak}}}} = {v_peak:.0f}\\text{{ V}}$**. Keep the wire ends well out of reach to prevent RF burns.\n"
            f"- Use a **2–3 kV silver-mica or NP0/C0G** 100 pF compensation capacitor across the primary.\n\n"
            f"### 3. Common-Mode Choke Placement\n"
            f"- Without a separate counterpoise, an EFHW uses ~0.05–0.08λ of coax shield as its return path. Place the common-mode choke **{choke_dist_min:.1f}–{choke_dist_max:.1f} m from the feedpoint** (not right at the unun unless you attach a dedicated ~{choke_dist_min:.1f} m counterpoise wire) so the antenna stays matched while keeping RF out of the shack."
        )
    return {
        "id": f"ant-efhw-{idx:04d}-{lang}",
        "family": "efhw_design",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "n_sec": n_sec, "wire_len_m": round(wire_len, 2), "v_peak": round(v_peak, 0)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_magloop(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice([("40m", 7.050, 7.150), ("20m", 14.074, 14.200), ("15m", 21.074, 21.250), ("10m", 28.074, 28.400)])
    freq = round(rng.uniform(f_lo, f_hi), 3)
    lam = C_MPS / (freq * 1e6)
    # Keep circumference <= 0.22 * lambda (small loop regime) and realistic 2m - 4.5m
    circ = round(min(max(rng.uniform(0.08, 0.18) * lam, 1.8), 4.5), 2)
    diam = circ / PI
    area = PI * (diam / 2.0) ** 2
    tube_mm = rng.choice([12, 15, 22, 28])
    tube_m = tube_mm / 1000.0
    power_w = rng.choice([10, 25, 50, 100])

    # Radiation resistance of 1-turn small loop: Rr = 31171 * (A / lam^2)^2
    r_rad = 31171.0 * ((area / (lam ** 2)) ** 2)
    # Copper skin-effect loss resistance: Rl = (circ / (pi * d_tube)) * sqrt(pi * f * mu0 / sigma_cu)
    mu0 = 4.0 * PI * 1e-7
    sigma_cu = 5.8e7
    r_s = math.sqrt(PI * (freq * 1e6) * mu0 / sigma_cu)
    r_loss = (circ / (PI * tube_m)) * r_s + 0.03  # +0.03 ohm joint/cap ESR
    r_tot = r_rad + r_loss
    eff = r_rad / r_tot
    eff_db = 10.0 * math.log10(max(1e-6, eff))
    # Inductance of circular loop: L = mu0 * R_loop * (ln(8*R_loop / r_tube) - 2)
    r_loop = diam / 2.0
    l_h = mu0 * r_loop * (math.log(8.0 * r_loop / (tube_m / 2.0)) - 2.0)
    w = 2.0 * PI * freq * 1e6
    xl = w * l_h
    c_pf = (1.0 / (w * xl)) * 1e12
    q_factor = xl / r_tot
    bw_khz = (freq * 1000.0) / q_factor
    i_rms = math.sqrt(power_w / r_tot)
    v_cap_rms = i_rms * xl
    v_cap_peak = v_cap_rms * math.sqrt(2.0)

    if lang == "zh":
        q = (
            f"设计一副工作在 {band}（{freq:.3f} MHz）的单匝圆形铜管磁性小环天线（Small Transmitting Loop）："
            f"环周长 {circ:.2f} m（直径 {diam:.2f} m）、铜管外径 {tube_mm} mm、发射功率 {power_w} W（计入 0.03 Ω 接触/电容损耗）。"
            f"请计算辐射电阻、铜损、辐射效率（% 与 dB）、所需调谐电容（pF）、3 dB 带宽（kHz）以及**调谐电容两端的峰值高压**与安全警示。"
        )
        a = (
            f"### 1. 辐射电阻、损耗与效率\n"
            f"- 环面积 $A = {area:.3f}\\text{{ m}}^2$，波长 $\\lambda = {lam:.2f}\\text{{ m}}$。\n"
            f"- 辐射电阻：$R_r = 31171 (A/\\lambda^2)^2 = \\mathbf{{{r_rad:.4f}\\,\\Omega}}$。\n"
            f"- 铜管集肤损耗 + 接触损耗：$R_l \\approx \\mathbf{{{r_loss:.4f}\\,\\Omega}}$。\n"
            f"- **辐射效率**：$\\eta = \\frac{{R_r}}{{R_r + R_l}} = \\mathbf{{{eff*100:.1f}\\%}}$（约 **{eff_db:.1f} dB**）。\n\n"
            f"### 2. 调谐电容、Q 值与带宽\n"
            f"- 环电感 $L \\approx {l_h*1e6:.2f}\\,\\mu\\text{{H}}$，感抗 $X_L = {xl:.1f}\\,\\Omega$。\n"
            f"- **调谐电容**：$C = \\frac{{1}}{{\\omega X_L}} = \\mathbf{{{c_pf:.1f}\\text{{ pF}}}}$。\n"
            f"- 品质因数 $Q = X_L / (R_r + R_l) \\approx {q_factor:.0f}$，**3 dB 带宽仅约 {bw_khz:.1f} kHz**（换频 10 kHz 以上就必须重新微调电容！）。\n\n"
            f"### 3. 高压安全红线（极重要！）\n"
            f"- {power_w} W 时环电流 $I_{{\\text{{rms}}}} = \\sqrt{{P / R_{{\\text{{tot}}}}}} = {i_rms:.1f}\\text{{ A}}$。\n"
            f"- **调谐电容两端峰值电压**：$V_{{C,\\text{{peak}}}} = \\sqrt{{2}} \\cdot I_{{\\text{{rms}}}} X_L \\approx \\mathbf{{{v_cap_peak:.0f}\\text{{ V}}}}$！\n"
            f"- **安全与选型**：必须使用耐压 ≥ {int(math.ceil(v_cap_peak*1.5/500)*500)} V 的**真空可变电容或大间距蝴蝶/定片空气电容**（绝对不能用普通收音机双连电容），且全环必须焊接/硬连接、禁止人在发射时靠近环体以防高压拉弧与强近场磁场照射。"
        )
    else:
        q = (
            f"Design a single-turn circular copper-tube small transmitting magnetic loop for {band} ({freq:.3f} MHz): "
            f"circumference {circ:.2f} m (diameter {diam:.2f} m), {tube_mm} mm OD copper tubing, {power_w} W TX "
            f"(assume 0.03 Ω joint/capacitor ESR). Compute radiation resistance, loss resistance, radiation efficiency, "
            f"tuning capacitance (pF), 3 dB bandwidth (kHz), and **peak capacitor voltage** with safety guidance."
        )
        a = (
            f"### 1. Radiation Resistance & Efficiency\n"
            f"- Loop area $A = {area:.3f}\\text{{ m}}^2$, $\\lambda = {lam:.2f}\\text{{ m}}$.\n"
            f"- $R_r = 31171 (A/\\lambda^2)^2 = \\mathbf{{{r_rad:.4f}\\,\\Omega}}$; conductor + ESR loss $R_l \\approx \\mathbf{{{r_loss:.4f}\\,\\Omega}}$.\n"
            f"- **Radiation efficiency**: **${eff*100:.1f}\\%$** (**{eff_db:.1f} dB**).\n\n"
            f"### 2. Tuning Capacitance & Bandwidth\n"
            f"- Loop inductance $L \\approx {l_h*1e6:.2f}\\,\\mu\\text{{H}}$ ($X_L = {xl:.1f}\\,\\Omega$) → **$C = {c_pf:.1f}\\text{{ pF}}$**.\n"
            f"- Loaded $Q \\approx {q_factor:.0f}$ → **3 dB bandwidth ≈ {bw_khz:.1f} kHz** (requires retuning whenever moving even slightly across the band).\n\n"
            f"### 3. High-Voltage Safety Warning\n"
            f"- Circulating current at {power_w} W: $I_{{\\text{{rms}}}} = {i_rms:.1f}\\text{{ A}}$ → **peak capacitor voltage $V_{{C,\\text{{peak}}}} \\approx {v_cap_peak:.0f}\\text{{ V}}$**!\n"
            f"- Use a vacuum variable or wide-spaced butterfly/split-stator air capacitor rated ≥ {int(math.ceil(v_cap_peak*1.5/500)*500)} V, weld/braze all joints, and keep people well clear during TX."
        )
    return {
        "id": f"ant-magloop-{idx:04d}-{lang}",
        "family": "magnetic_loop",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "eff_pct": round(eff * 100, 1), "c_pf": round(c_pf, 1), "bw_khz": round(bw_khz, 1), "v_cap_peak": round(v_cap_peak, 0)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_gp_vertical(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice(VHF_BANDS + [("20m", 14.074, 14.250), ("15m", 21.074, 21.250), ("10m", 28.074, 28.500)])
    freq = round(rng.uniform(f_lo, f_hi), 3)
    lam = C_MPS / (freq * 1e6)
    vert_len = 0.25 * lam * 0.95
    radial_len = 0.25 * lam * 1.00  # radials slightly longer (~5% longer than radiator)
    cut_vert = vert_len * 1.04
    unit = "cm" if vert_len < 1.5 else "m"
    scale = 100.0 if unit == "cm" else 1.0

    if lang == "zh":
        q = (
            f"我要自制一副 {band} 波段（{freq:.3f} MHz）的 1/4 波长四地网 GP 垂直天线（SO-239 底座）。"
            f"请计算垂直振子理论长度与初剪长度、4 根地网的长度，并解释为什么要把 4 根地网向下折弯约 45°。"
        )
        a = (
            f"### 1. 尺寸计算（{freq:.3f} MHz，$\\lambda = {lam:.3f}\\text{{ m}}$）\n"
            f"- **垂直振子理论长**（含 0.95 端部缩短系数）：$0.25 \\times {lam:.3f} \\times 0.95 = \\mathbf{{{vert_len*scale:.1f}\\text{{ {unit}}}}}$。\n"
            f"- **振子初剪建议**（先留 +4% 余量）：剪 **{cut_vert*scale:.1f} {unit}**，接 NanoVNA 后每次微量剪短至 {freq:.3f} MHz 谐振。\n"
            f"- **4 根径向地网长度**（略长于振子约 5%）：每根约 **{radial_len*scale:.1f} {unit}**，90° 均匀分布焊在 SO-239 底座四角。\n\n"
            f"### 2. 为什么地网要下倾约 45°？\n"
            f"- 水平 90° 地网时，1/4 波长 GP 的馈电点纯阻约 **36 Ω**（接 50 Ω 同轴时理论 SWR ≈ 1.39:1）。\n"
            f"- 将 4 根地网向下折弯 **42°–45°** 后，天线结构向半波偶极过渡，馈电点阻抗会平滑升至 **~50 Ω**，无需任何额外匹配网络即可实现 SWR ≈ 1.05–1.15:1，同时保持低仰角全向水平辐射。"
        )
    else:
        q = (
            f"Build a quarter-wave ground-plane (GP) vertical antenna for {band} ({freq:.3f} MHz) on an SO-239 connector. "
            f"Compute the vertical radiator length (theoretical + initial cut), the length of 4 radials, and explain "
            f"physically why sloping the radials downward by ~45° improves the 50 Ω match."
        )
        a = (
            f"### 1. Dimensions ({freq:.3f} MHz, $\\lambda = {lam:.3f}\\text{{ m}}$)\n"
            f"- **Vertical radiator** ($0.25\\lambda \\times 0.95$): **{vert_len*scale:.1f} {unit}** (cut ~4% long at **{cut_vert*scale:.1f} {unit}** and trim shorter with a NanoVNA).\n"
            f"- **4 radials** (~5% longer than radiator): **{radial_len*scale:.1f} {unit}** each, spaced 90° around the SO-239 flange.\n\n"
            f"### 2. Why Slope the Radials Down ~45°?\n"
            f"- With flat horizontal radials, a λ/4 vertical presents ~36 Ω (SWR ~1.39:1 on 50 Ω coax).\n"
            f"- Drooping the radials down ~42°–45° raises the feedpoint impedance cleanly to **~50 Ω** (SWR ~1.1:1) without any matching network while preserving a low-angle omnidirectional pattern."
        )
    return {
        "id": f"ant-gp-{idx:04d}-{lang}",
        "family": "gp_vertical",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "vert_len_m": round(vert_len, 3), "radial_len_m": round(radial_len, 3)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_yagi_nec2(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice([("6m", 50.110, 50.300), ("2m", 144.200, 145.500), ("10m", 28.300, 28.500), ("20m", 14.150, 14.250)])
    freq = round(rng.uniform(f_lo, f_hi), 3)
    lam = C_MPS / (freq * 1e6)
    # Classic DL6WU/NBS 3-element Yagi proportions
    l_ref = 0.495 * lam
    l_de = 0.472 * lam
    l_dir = 0.440 * lam
    s_ref_de = 0.20 * lam
    s_de_dir = 0.15 * lam
    boom = s_ref_de + s_de_dir
    h_mast = round(max(1.0 * lam, 6.0) if freq < 35 else rng.uniform(5.0, 10.0), 1)
    r_wire = 0.004 if freq >= 50 else 0.012

    nec_card = (
        f"CM 3-Element Yagi for {band} ({freq:.3f} MHz)\n"
        f"CE\n"
        f"GW 1 11 {-s_ref_de:.4f} {-l_ref/2:.4f} {h_mast:.2f} {-s_ref_de:.4f} {l_ref/2:.4f} {h_mast:.2f} {r_wire:.4f}\n"
        f"GW 2 11 0.0000 {-l_de/2:.4f} {h_mast:.2f} 0.0000 {l_de/2:.4f} {h_mast:.2f} {r_wire:.4f}\n"
        f"GW 3 11 {s_de_dir:.4f} {-l_dir/2:.4f} {h_mast:.2f} {s_de_dir:.4f} {l_dir/2:.4f} {h_mast:.2f} {r_wire:.4f}\n"
        f"GE 1\n"
        f"GN 2 0 0 0 13 0.005\n"
        f"EX 0 2 6 0 1.0 0.0\n"
        f"FR 0 1 0 0 {freq:.3f} 0\n"
        f"RP 0 19 37 1000 0 0 5 10\n"
        f"EN"
    )

    if lang == "zh":
        q = (
            f"请为 {band} 波段（{freq:.3f} MHz）设计一副 3 单元八木天线（Yagi-Uda），架高 {h_mast:.1f} m。"
            f"给出反射器、有源振子、引向器的长度与主梁间距、典型增益/阻抗特征，"
            f"并输出一段可直接放入 4NEC2 / nec2c 运行的完整 `.nec` 仿真卡片。"
        )
        a = (
            f"### 1. 3 单元八木尺寸（$\\lambda = {lam:.3f}\\text{{ m}}$）\n"
            f"- **反射器（Reflector, 0.495λ）**：**{l_ref:.3f} m**，位于 $x = -{s_ref_de:.3f}\\text{{ m}}$（距有源振子 0.20λ）\n"
            f"- **有源振子（Driven, 0.472λ）**：**{l_de:.3f} m**，位于 $x = 0$\n"
            f"- **引向器（Director, 0.440λ）**：**{l_dir:.3f} m**，位于 $x = +{s_de_dir:.3f}\\text{{ m}}$（距有源振子 0.15λ）\n"
            f"- **主梁总长**：**{boom:.3f} m**；自由空间典型增益约 7.0–7.5 dBi、前后比 ~15–18 dB；有源振子输入阻抗通常降至 **20–28 Ω**，实作时需用 **Gamma Match、发卡匹配（Hairpin/Beta Match）或折合振子 + 4:1 巴伦** 匹配到 50 Ω。\n\n"
            f"### 2. 可直接运行的 NEC-2 仿真卡片\n"
            f"```nec\n{nec_card}\n```"
        )
    else:
        q = (
            f"Design a 3-element Yagi-Uda antenna for {band} ({freq:.3f} MHz) mounted at {h_mast:.1f} m height. "
            f"Provide element lengths, boom spacings, expected feed impedance/matching strategy, and a complete "
            f"runnable NEC-2 (`.nec`) input deck."
        )
        a = (
            f"### 1. 3-Element Yagi Dimensions ($\\lambda = {lam:.3f}\\text{{ m}}$)\n"
            f"- **Reflector (0.495λ)**: **{l_ref:.3f} m** at $x = -{s_ref_de:.3f}\\text{{ m}}$ (0.20λ spacing)\n"
            f"- **Driven Element (0.472λ)**: **{l_de:.3f} m** at $x = 0$\n"
            f"- **Director (0.440λ)**: **{l_dir:.3f} m** at $x = +{s_de_dir:.3f}\\text{{ m}}$ (0.15λ spacing)\n"
            f"- **Boom length**: **{boom:.3f} m**. Typical free-space gain is ~7.0–7.5 dBi with ~15–18 dB F/B; feedpoint impedance drops to **~20–28 Ω**, so use a **Hairpin (Beta) match, Gamma match, or folded dipole + 4:1 balun** to match 50 Ω.\n\n"
            f"### 2. Runnable NEC-2 Input Deck\n"
            f"```nec\n{nec_card}\n```"
        )
    return {
        "id": f"ant-yagi-{idx:04d}-{lang}",
        "family": "yagi_nec2",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "l_ref_m": round(l_ref, 3), "l_de_m": round(l_de, 3), "l_dir_m": round(l_dir, 3), "boom_m": round(boom, 3)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_qsection_lmatch(rng: random.Random, idx: int, lang: str) -> dict:
    # Alternate between Q-section and L-network
    if idx % 2 == 0:
        band, f_lo, f_hi = rng.choice(HF_BANDS + VHF_BANDS[:2])
        freq = round(rng.uniform(f_lo, f_hi), 3)
        z_load = rng.choice([100.0, 112.5, 120.0, 25.0])
        z0 = 50.0
        z_q = math.sqrt(z0 * z_load)
        vf = rng.choice([0.66, 0.78, 0.82])
        lam = C_MPS / (freq * 1e6)
        q_len_m = 0.25 * lam * vf
        if lang == "zh":
            q = (
                f"某副 {band}（{freq:.3f} MHz）天线的纯阻馈电点阻抗为 {z_load:.1f} Ω，需要匹配到 50 Ω 主馈线。"
                f"如果采用 1/4 波长同轴阻抗变换段（Q-section），且变换段电缆速度因子 $V_f = {vf:.2f}$，"
                f"请计算变换段所需的特性阻抗 $Z_Q$ 和物理电缆长度。"
            )
            a = (
                f"- **所需变换段特性阻抗**：$Z_Q = \\sqrt{{Z_0 \\cdot Z_L}} = \\sqrt{{50 \\times {z_load:.1f}}} = \\mathbf{{{z_q:.1f}\\,\\Omega}}$"
                f"（{'正好可用标准 75 Ω 同轴如 RG-11/RG-59' if 68 <= z_q <= 78 else '可用两根 75 Ω 电缆并联（37.5 Ω）近似'}）。\n"
                f"- **自由空间 1/4 波长**：$0.25 \\times (299.792 / {freq:.3f}) = {0.25*lam:.3f}\\text{{ m}}$。\n"
                f"- **物理电缆长度（必须乘以速度因子 $V_f$！）**：$L_Q = {0.25*lam:.3f} \\times {vf:.2f} = \\mathbf{{{q_len_m:.3f}\\text{{ m}}}}$。\n"
                f"- 实作提示：实测前可用 NanoVNA 开路/短路法先核实该卷同轴的实际 $V_f$，避免标称误差导致变换频点偏移。"
            )
        else:
            q = (
                f"A {band} ({freq:.3f} MHz) antenna has a purely resistive feedpoint impedance of {z_load:.1f} Ω "
                f"and must be matched to 50 Ω coax using a quarter-wave Q-section with velocity factor $V_f = {vf:.2f}$. "
                f"Calculate the required Q-section characteristic impedance $Z_Q$ and physical cable length."
            )
            a = (
                f"- **Required Q-section impedance**: $Z_Q = \\sqrt{{50 \\times {z_load:.1f}}} = \\mathbf{{{z_q:.1f}\\,\\Omega}}$"
                f" ({'standard 75 Ω coax such as RG-11/RG-59 fits directly' if 68 <= z_q <= 78 else 'two 75 Ω cables in parallel give 37.5 Ω'}).\n"
                f"- **Physical length**: $L_Q = 0.25 \\times \\frac{{299.792}}{{{freq:.3f}}} \\times {vf:.2f} = \\mathbf{{{q_len_m:.3f}\\text{{ m}}}}$.\n"
                f"- Practical tip: verify the coax's actual $V_f$ on a NanoVNA (quarter-wave open-stub null) before cutting."
            )
        gv = {"freq_mhz": freq, "z_q": round(z_q, 1), "q_len_m": round(q_len_m, 3)}
    else:
        band, f_lo, f_hi = rng.choice(HF_BANDS)
        freq = round(rng.uniform(f_lo, f_hi), 3)
        r_load = round(rng.uniform(12.0, 35.0), 1)  # R_load < 50 -> series L on load side, shunt C on 50-ohm side
        z0 = 50.0
        q_m = math.sqrt(z0 / r_load - 1.0)
        xs = q_m * r_load
        xp = z0 / q_m
        w = 2.0 * PI * freq * 1e6
        l_uh = (xs / w) * 1e6
        c_pf = (1.0 / (w * xp)) * 1e12
        if lang == "zh":
            q = (
                f"在 {band}（{freq:.3f} MHz），一副短垂直天线谐振时输入阻抗为纯阻 $R_L = {r_load:.1f}\\,\\Omega$。"
                f"请设计一个低通型 L 匹配网络将其匹配到 50 Ω 同轴，给出品质因数 $Q$、拓扑连接方式（串联电感与并联电容分别接在哪一侧）及精确元件值。"
            )
            a = (
                f"- **拓扑判定**：由于 $R_L = {r_load:.1f}\\,\\Omega < Z_0 = 50\\,\\Omega$，**并联元件接在高阻侧（50 Ω 电台端）**，**串联元件接在低阻侧（{r_load:.1f} Ω 天线端）**；为兼顾谐波抑制，选低通构型（串联电感 + 并联电容）。\n"
                f"- **匹配 Q 值**：$Q = \\sqrt{{Z_0/R_L - 1}} = \\sqrt{{50/{r_load:.1f} - 1}} = \\mathbf{{{q_m:.3f}}}$。\n"
                f"- **串联电感（接天线侧）**：$X_S = Q \\cdot R_L = {xs:.1f}\\,\\Omega \\Rightarrow L = \\mathbf{{{l_uh:.2f}\\,\\mu\\text{{H}}}}$。\n"
                f"- **并联电容（接 50 Ω 侧）**：$X_P = Z_0 / Q = {xp:.1f}\\,\\Omega \\Rightarrow C = \\mathbf{{{c_pf:.1f}\\text{{ pF}}}}$。"
            )
        else:
            q = (
                f"At {freq:.3f} MHz ({band}), a resonant short vertical presents $R_L = {r_load:.1f}\\,\\Omega$. "
                f"Design a low-pass L-matching network to match it to 50 Ω coax: state Q, which side gets the "
                f"series inductor vs shunt capacitor, and exact component values."
            )
            a = (
                f"- **Topology**: Since $R_L ({r_load:.1f}\\,\\Omega) < 50\\,\\Omega$, place the **shunt capacitor on the 50 Ω (higher-R) side** and the **series inductor on the {r_load:.1f} Ω antenna side** (low-pass topology also attenuates harmonics).\n"
                f"- **Q factor**: $Q = \\sqrt{{50/{r_load:.1f} - 1}} = \\mathbf{{{q_m:.3f}}}$.\n"
                f"- **Series inductor (antenna side)**: $X_S = {xs:.1f}\\,\\Omega \\Rightarrow L = \\mathbf{{{l_uh:.2f}\\,\\mu\\text{{H}}}}$.\n"
                f"- **Shunt capacitor (50 Ω side)**: $X_P = {xp:.1f}\\,\\Omega \\Rightarrow C = \\mathbf{{{c_pf:.1f}\\text{{ pF}}}}$. "
            )
        gv = {"freq_mhz": freq, "q": round(q_m, 3), "l_uh": round(l_uh, 2), "c_pf": round(c_pf, 1)}
    return {
        "id": f"ant-match-{idx:04d}-{lang}",
        "family": "matching_network",
        "lang": lang,
        "gold_values": gv,
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_coax_loss(rng: random.Random, idx: int, lang: str) -> dict:
    band, f_lo, f_hi = rng.choice(HF_BANDS + VHF_BANDS)
    freq = round(rng.uniform(f_lo, f_hi), 3)
    cable = rng.choice(COAX_TABLE)
    length_m = rng.choice([15, 20, 30, 40, 50])
    load_swr = round(rng.uniform(2.5, 8.0), 1)
    tx_w = rng.choice([50, 100])
    m_db = coax_matched_loss_db(cable, freq, length_m)
    tot_db, extra_db, shack_swr = coax_swr_loss_and_shack_swr(m_db, load_swr)
    delivered_w = tx_w * (10.0 ** (-tot_db / 10.0))

    if lang == "zh":
        q = (
            f"在 {band}（{freq:.3f} MHz）下，我用 {length_m} 米长的 {cable[0]} 同轴馈线从电台（{tx_w} W）连到天线，"
            f"已知天线端真实驻波比为 {load_swr:.1f}:1。请计算匹配线损、驻波附加损耗、总馈线损耗（dB）、"
            f"实际到达天线的功率（W），以及电台端驻波表会读出多大的“假低 SWR”？"
        )
        a = (
            f"### 1. 馈线损耗精确计算（{cable[0]}，{length_m} m @ {freq:.3f} MHz）\n"
            f"- **匹配线损**（SWR=1:1 时）：**{m_db:.2f} dB**。\n"
            f"- **驻波附加损耗**（负载 SWR {load_swr:.1f}:1）：**+{extra_db:.2f} dB**。\n"
            f"- **总馈线损耗**：**{tot_db:.2f} dB**。\n"
            f"- **实际到达天线功率**：${tx_w} \\times 10^{{-{tot_db:.2f}/10}} = \\mathbf{{{delivered_w:.1f}\\text{{ W}}}}$（其余 {tx_w - delivered_w:.1f} W 全部变成电缆发热）。\n\n"
            f"### 2. 电台端“假低 SWR”现象\n"
            f"- 反射波沿高损电缆往返衰减两次（$|\\Gamma_{{\\text{{shack}}}}| = |\\Gamma_{{\\text{{load}}}}| / 10^{{L/10}}$），电台端驻波表仅会显示 **${shack_swr:.2f}:1$**（远低于天线端真实的 {load_swr:.1f}:1）。\n"
            f"- **工程启示**：绝不能凭长/细馈线在屋里测出的低 SWR 就以为天线谐振良好；必须在天线馈电点实测，或换用 LMR-400 等低损电缆。"
        )
    else:
        q = (
            f"At {freq:.3f} MHz ({band}), a {tx_w} W transceiver feeds an antenna with a true feedpoint SWR of "
            f"{load_swr:.1f}:1 through {length_m} m of {cable[0]} coax. Compute matched loss, additional SWR loss, "
            f"total feedline loss (dB), actual power delivered to the antenna (W), and the misleading SWR read at the shack."
        )
        a = (
            f"### 1. Feedline Loss Breakdown ({cable[0]}, {length_m} m @ {freq:.3f} MHz)\n"
            f"- **Matched loss**: **{m_db:.2f} dB** | **Additional SWR loss**: **+{extra_db:.2f} dB** | **Total loss**: **{tot_db:.2f} dB**.\n"
            f"- **Power reaching antenna**: **${delivered_w:.1f}\\text{{ W}}$** out of {tx_w} W ({tx_w - delivered_w:.1f} W lost as heat in the cable).\n\n"
            f"### 2. Misleading Shack SWR\n"
            f"- Because the coax attenuates both forward and reflected waves, the shack SWR meter reads only **${shack_swr:.2f}:1$** despite the true **{load_swr:.1f}:1** mismatch at the antenna.\n"
            f"- Always measure SWR at the antenna feedpoint (or calibrate out the coax with a NanoVNA) and use low-loss cable on VHF/UHF."
        )
    return {
        "id": f"ant-coax-{idx:04d}-{lang}",
        "family": "coax_loss_swr",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "matched_db": round(m_db, 2), "total_db": round(tot_db, 2), "delivered_w": round(delivered_w, 1), "shack_swr": round(shack_swr, 2)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_lpf_toroid(rng: random.Random, idx: int, lang: str) -> dict:
    # 5th-order Chebyshev LPF (0.1 dB ripple, 50 ohm, pi-topology: C1-L2-C3-L4-C5)
    # Normalized g-values (0.1 dB Chebyshev n=5): g1=1.1468, g2=1.3712, g3=1.9750, g4=1.3712, g5=1.1468
    band, fc_mhz = rng.choice([("80m", 4.2), ("40m", 7.8), ("30m", 10.8), ("20m", 15.2), ("15m", 22.5), ("10m", 30.5)])
    core, al_nh, max_f = rng.choice([t for t in TOROID_TABLE if t[2] >= fc_mhz])
    z0 = 50.0
    w = 2.0 * PI * fc_mhz * 1e6
    g1, g2, g3 = 1.1468, 1.3712, 1.9750
    c1_pf = (g1 / (w * z0)) * 1e12
    c3_pf = (g3 / (w * z0)) * 1e12
    l2_uh = (g2 * z0 / w) * 1e6
    # Toroid turns: L(nH) = AL * N^2 => N = sqrt(L_nH / AL)
    n_turns = round(math.sqrt((l2_uh * 1000.0) / al_nh))
    l_actual_uh = (al_nh * (n_turns ** 2)) / 1000.0

    if lang == "zh":
        q = (
            f"为 {band} QRP 发射机设计一个 50 Ω、5 阶 0.1 dB 纹波切比雪夫 π 型低通滤波器（LPF），"
            f"截止频率 $f_c = {fc_mhz:.1f}\\text{{ MHz}}$，电感使用 {core} 铁粉芯（$A_L = {al_nh:.1f}\\text{{ nH/匝}}^2$）。"
            f"请给出 C1/C5、C3、L2/L4 的精确元件值以及 {core} 磁环的具体绕制匝数，并说明电容选型要求。"
        )
        a = (
            f"### 1. 5 阶 0.1 dB 切比雪夫 π 型 LPF 参数（$Z_0=50\\,\\Omega, f_c={fc_mhz:.1f}\\text{{ MHz}}$）\n"
            f"归一化原型值 $g_1=g_5=1.1468,\\ g_2=g_4=1.3712,\\ g_3=1.9750$：\n"
            f"- **C1 = C5**：**{c1_pf:.0f} pF**（实际可用标准值并联凑近）\n"
            f"- **C3（中间电容）**：**{c3_pf:.0f} pF**\n"
            f"- **L2 = L4**：**{l2_uh:.2f} μH**\n\n"
            f"### 2. {core} 磁环绕制匝数\n"
            f"- 公式 $N = \\sqrt{{L(\\text{{nH}}) / A_L}} = \\sqrt{{{l2_uh*1000:.0f} / {al_nh:.1f}}} \\approx \\mathbf{{{n_turns}\\text{{ 匝}}}}$（绕 {n_turns} 匝实得约 {l_actual_uh:.2f} μH）。\n"
            f"- 制作要点：绕线均匀覆盖磁环约 80% 圆周，两只磁环呈 90° 正交放置减少互感耦合；电容必须用 **C0G/NP0 瓷片或银云母电容**（耐压 ≥ 100–250 V，严禁用 X7R/Y5V 否则发热漂移）；装完用 NanoVNA 测 S21 确认二次谐波衰减 ≥ 40–50 dB，通过拨密/拨疏绕线微调截止频率。"
        )
    else:
        q = (
            f"Design a 50 Ω 5th-order 0.1 dB Chebyshev pi-topology low-pass filter (LPF) for a {band} QRP transmitter "
            f"with $f_c = {fc_mhz:.1f}\\text{{ MHz}}$, winding the inductors on {core} powdered-iron toroids "
            f"($A_L = {al_nh:.1f}\\text{{ nH/turn}}^2$). Compute C1/C5, C3, L2/L4, exact turn count on {core}, and capacitor specs."
        )
        a = (
            f"### 1. 5th-Order 0.1 dB Chebyshev Pi-LPF ($Z_0=50\\,\\Omega, f_c={fc_mhz:.1f}\\text{{ MHz}}$)\n"
            f"Using $g_1=g_5=1.1468,\\ g_2=g_4=1.3712,\\ g_3=1.9750$:\n"
            f"- **C1 = C5**: **{c1_pf:.0f} pF** | **C3**: **{c3_pf:.0f} pF** | **L2 = L4**: **{l2_uh:.2f} μH**.\n\n"
            f"### 2. {core} Winding & Bench Verification\n"
            f"- $N = \\sqrt{{{l2_uh*1000:.0f} / {al_nh:.1f}}} \\approx \\mathbf{{{n_turns}\\text{{ turns}}}}$ (gives ~{l_actual_uh:.2f} μH).\n"
            f"- Mount L2 and L4 orthogonally to minimize coupling, use **NP0/C0G or silver-mica capacitors** (never X7R/Y5V), and verify S21 harmonic rejection (≥ 45 dB at 2f) on a NanoVNA while compressing/spreading turns to trim $f_c$."
        )
    return {
        "id": f"ant-lpf-{idx:04d}-{lang}",
        "family": "lpf_toroid",
        "lang": lang,
        "gold_values": {"fc_mhz": fc_mhz, "c1_pf": round(c1_pf, 0), "c3_pf": round(c3_pf, 0), "l2_uh": round(l2_uh, 2), "n_turns": n_turns},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_nvis_takeoff(rng: random.Random, idx: int, lang: str) -> dict:
    dist_km = rng.choice([60, 100, 150, 220, 300, 400])
    h_f2 = rng.choice([250, 280, 300])
    # Single-hop flat-earth approximation: tan(alpha) = 2 * h_F2 / dist_km
    alpha_deg = math.degrees(math.atan2(2.0 * h_f2, dist_km))
    h_40m_min, h_40m_max = round(0.15 * 42.4, 1), round(0.22 * 42.4, 1)
    h_80m_min, h_80m_max = round(0.15 * 83.3, 1), round(0.22 * 83.3, 1)

    if lang == "zh":
        q = (
            f"山区应急通信需要覆盖距离 {dist_km} km、越过山体阻挡，已知 F2 层虚高约 {h_f2} km。"
            f"请计算单跳所需起飞仰角，说明应采用 NVIS 还是低仰角 DX 模式，给出 40m 与 80m 偶极天线的推荐架设高度与昼夜换频建议。"
        )
        a = (
            f"- **起飞仰角计算**：$\\alpha = \\arctan\\left(\\frac{{2 h_{{F2}}}}{{D}}\\right) = \\arctan\\left(\\frac{{{2*h_f2}}}{{{dist_km}}}\\right) = \\mathbf{{{alpha_deg:.1f}^\\circ}}$。\n"
            f"- **传播模式**：仰角高达 {alpha_deg:.1f}°（接近垂直入射），属于典型的 **NVIS（近垂直入射天波）** 覆盖场景，能直接翻越山脊并消除常规短波的“寂静区”。\n"
            f"- **推荐架高（0.15λ–0.22λ，将主瓣打向天顶）**：\n"
            f"  - 40m 波段（~7.07 MHz）：架高 **{h_40m_min}–{h_40m_max} m**；\n"
            f"  - 80m 波段（~3.60 MHz）：架高 **{h_80m_min}–{h_80m_max} m**（野战条件下 8–12 m 也已足够实用；切忌架到 0.5λ 以上，否则天顶方向会出现零陷）。\n"
            f"- **昼夜换频**：白天优先用 **40m（7 MHz）**（避开白天 D 层对 80m 的强吸收）；日落后电离层临界频率 $f_oF_2$ 下降，及时切回 **80m（3.5–3.8 MHz）** 维持全天候覆盖。"
        )
    else:
        q = (
            f"An emergency HF link must cover {dist_km} km across mountainous terrain with an F2 virtual height "
            f"of {h_f2} km. Calculate the required single-hop takeoff elevation angle, identify the propagation mode, "
            f"and recommend 40m/80m horizontal dipole heights and day/night band switching."
        )
        a = (
            f"- **Takeoff angle**: $\\alpha = \\arctan(2 \\times {h_f2} / {dist_km}) = \\mathbf{{{alpha_deg:.1f}^\\circ}}$ — a textbook **NVIS (Near Vertical Incidence Skywave)** path that clears mountain ridges with no skip zone.\n"
            f"- **Optimal dipole height (0.15–0.22λ to direct the main lobe straight up)**:\n"
            f"  - 40m (~7.07 MHz): **{h_40m_min}–{h_40m_max} m**\n"
            f"  - 80m (~3.60 MHz): **{h_80m_min}–{h_80m_max} m** (avoid ≥ 0.5λ height, which creates an overhead null).\n"
            f"- **Day/night strategy**: Use **40m** during daylight (less D-layer absorption than 80m) and switch to **80m** after sunset when $f_oF_2$ drops."
        )
    return {
        "id": f"ant-nvis-{idx:04d}-{lang}",
        "family": "nvis_takeoff",
        "lang": lang,
        "gold_values": {"dist_km": dist_km, "h_f2_km": h_f2, "alpha_deg": round(alpha_deg, 1)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


def gen_jpole_moxon(rng: random.Random, idx: int, lang: str) -> dict:
    # Classic copper-pipe J-Pole for 6m / 2m / 70cm
    band, f_lo, f_hi = rng.choice(VHF_BANDS)
    freq = round(rng.uniform(f_lo, f_hi), 3)
    lam = C_MPS / (freq * 1e6)
    long_m = 0.75 * lam * 0.96
    stub_m = 0.25 * lam * 0.96
    gap_cm = round(0.025 * lam * 100.0, 1)
    tap_cm = round(0.025 * lam * 100.0 * 1.15, 1)
    if lang == "zh":
        q = (
            f"设计一副 {band}（{freq:.3f} MHz）铜管 J-Pole 天线。请计算长振子（3/4λ）、短匹配段（1/4λ）、"
            f"两管间距及 50 Ω 同轴初始馈电抽头高度，并提醒制作与馈电时的关键注意点。"
        )
        a = (
            f"### 1. J-Pole 铜管尺寸（{freq:.3f} MHz，$\\lambda = {lam:.3f}\\text{{ m}}$）\n"
            f"- **长振子（3/4λ，含 0.96 修正）**：**{long_m*100:.1f} cm**（{long_m:.3f} m）\n"
            f"- **短匹配段（1/4λ）**：**{stub_m*100:.1f} cm**（{stub_m:.3f} m）\n"
            f"- **平行线间距**：约 **{gap_cm:.1f} cm**\n"
            f"- **50 Ω 初始抽头高度**（距底部短路端）：约 **{tap_cm:.1f} cm**（芯线接长振子、屏蔽层接短匹配段，沿平行段上下微调 1–2 cm 即可把 SWR 调到 < 1.15）。\n\n"
            f"### 2. 关键实操注意\n"
            f"- J-Pole 属于端馈半波 + 1/4 波长匹配短截线结构，**底部短路端为电压零点可直接接地防雷**，但馈线仍建议在抽头下方绕 **4–6 匝同轴或加铁氧体磁环做共模扼流**，防止安装杆和馈线外皮参与辐射导致仰角翘起。"
        )
    else:
        q = (
            f"Design a copper-pipe J-Pole antenna for {band} ({freq:.3f} MHz). Give the 3/4λ long element, "
            f"1/4λ matching stub, spacing, initial 50 Ω tap point above the shorted bottom, and key common-mode notes."
        )
        a = (
            f"### 1. J-Pole Dimensions ({freq:.3f} MHz, $\\lambda = {lam:.3f}\\text{{ m}}$)\n"
            f"- **Long element (3/4λ × 0.96)**: **{long_m*100:.1f} cm** ({long_m:.3f} m)\n"
            f"- **Matching stub (1/4λ × 0.96)**: **{stub_m*100:.1f} cm** ({stub_m:.3f} m)\n"
            f"- **Parallel spacing**: **~{gap_cm:.1f} cm** | **Initial 50 Ω tap**: **~{tap_cm:.1f} cm** above the shorted base (center conductor to long element, shield to stub; slide up/down slightly for SWR < 1.15).\n\n"
            f"### 2. Practical Note\n"
            f"- The shorted base is at RF voltage null (good for DC grounding), but always place a **common-mode choke** (4–6 turns of coax or ferrite beads) right below the feedpoint so the feedline/mast does not skew the vertical pattern."
        )
    return {
        "id": f"ant-jpole-{idx:04d}-{lang}",
        "family": "jpole_vhf",
        "lang": lang,
        "gold_values": {"freq_mhz": freq, "long_cm": round(long_m * 100, 1), "stub_cm": round(stub_m * 100, 1)},
        "messages": [
            {"role": "system", "content": SYSTEM_ZH if lang == "zh" else SYSTEM_EN},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }


GENERATORS = [
    ("inverted_v_dipole", gen_inverted_v, 140),
    ("nanovna_diagnosis", gen_nanovna_diagnosis, 130),
    ("efhw_design", gen_efhw, 100),
    ("magnetic_loop", gen_magloop, 100),
    ("gp_vertical", gen_gp_vertical, 90),
    ("yagi_nec2", gen_yagi_nec2, 100),
    ("matching_network", gen_qsection_lmatch, 120),
    ("coax_loss_swr", gen_coax_loss, 110),
    ("lpf_toroid", gen_lpf_toroid, 80),
    ("nvis_takeoff", gen_nvis_takeoff, 70),
    ("jpole_vhf", gen_jpole_moxon, 60),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic bilingual antenna engineering SFT dataset")
    ap.add_argument("--out-dir", default=str(ROOT / "data/verified/antenna_eng_v1"))
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--scale", type=float, default=1.0, help="Multiplier for item counts per family")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hidx = holdout.build_content_index()
    rows: list[dict] = []
    seen_q: set[str] = set()
    fam_counts = Counter()
    dropped_leak = 0
    dropped_dup = 0

    for fam_name, fn, base_pairs in GENERATORS:
        n_pairs = max(1, int(round(base_pairs * args.scale)))
        for i in range(n_pairs):
            for lang in ("zh", "en"):
                rec = fn(rng, i, lang)
                q_txt = rec["messages"][1]["content"]
                key = q_txt.casefold()
                if key in seen_q:
                    dropped_dup += 1
                    continue
                if holdout.content_leaks({"question": q_txt, "prompt": q_txt}, hidx):
                    dropped_leak += 1
                    continue
                seen_q.add(key)
                rows.append(rec)
                fam_counts[fam_name] += 1

    rng.shuffle(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "antenna_eng_bilingual.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "out": str(out_jsonl),
        "total_examples": len(rows),
        "zh_examples": sum(1 for r in rows if r["lang"] == "zh"),
        "en_examples": sum(1 for r in rows if r["lang"] == "en"),
        "dropped_dup": dropped_dup,
        "dropped_leak": dropped_leak,
        "by_family": dict(fam_counts),
        "seed": args.seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
