#!/usr/bin/env python3
"""Generate HamLLM v5.1 Redline & Fieldcraft DPO preference pairs (chosen vs rejected).

Focuses on the 10 high-stakes amateur-radio regulatory & RF physics redlines where
35B Base and/or SFT models exhibit stubborn hallucinations or US-centric bias:
  1. China CRAC A/B/C license privileges & power limits (A: VHF/UHF <=25W, NO HF!)
  2. China (ITU Region 3) vs US FCC (ITU Region 2) band edges (40m 7.0-7.2 vs 7.0-7.3, etc.)
  3. Inverted-V / dipole 1:1 current balun (NO 4:1) & cut-long-then-trim-shorter rule
  4. EFHW integer half-wave harmonics & 0.05-lambda choke placement without counterpoise
  5. WSJT-X / FT8 Fake It harmonic suppression outside SSB passband + duty-cycle derating
  6. NanoVNA transmission-line electrical length (VF), 0.5-lambda Smith full turn & TDR signs
  7. NVIS day/night frequency shift (40m day -> 80m/60m night; NEVER 20m for night NVIS)
  8. Shack RFI, dummy-load isolation first, audio isolation (NEVER coax to PC), lambda/4 ground trap
  9. DMR same-timeslot repeater operation (NO cross-slot) & analog repeater triage
 10. VHF/UHF coax attenuation sanity & Fair-Rite Mix 31/43 ferrite selection

Every pair is checked against holdout.py (0 leaks) and against the 24 practical bench
prompts (anti-memorization / generalization across distinct scenarios & numeric parameters).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import holdout  # noqa: E402
from qwen4_stage_runner import (  # noqa: E402
    PRACTICAL_ELMER_SYSTEM_EN,
    PRACTICAL_ELMER_SYSTEM_ZH,
    PRACTICAL_SCENARIOS,
)

OUT_DIR = ROOT / "data" / "verified" / "dpo_redlines_v1"
OUT_JSONL = OUT_DIR / "dpo_pairs.jsonl"
MANIFEST_JSON = OUT_DIR / "manifest.json"

SEED = 20261213


def make_pair(pid: str, family: str, lang: str, user: str, chosen: str, rejected: str) -> dict:
    sys_p = PRACTICAL_ELMER_SYSTEM_ZH if lang == "zh" else PRACTICAL_ELMER_SYSTEM_EN
    return {
        "id": pid,
        "family": family,
        "lang": lang,
        "prompt": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user.strip()},
        ],
        "chosen": [{"role": "assistant", "content": chosen.strip()}],
        "rejected": [{"role": "assistant", "content": rejected.strip()}],
    }


def gen_cn_abc_license() -> list[dict]:
    pairs: list[dict] = []
    # Varied realistic HF bands & modes where newcomers ask if Class A is legal
    hf_cases_zh = [
        ("40米波段 7.050 MHz", "SSB 话音", "10W"),
        ("20米波段 14.074 MHz", "FT8 数字模式", "5W"),
        ("15米波段 21.074 MHz", "FT8 弱信号通联", "15W"),
        ("10米波段 28.400 MHz", "SSB 语音", "20W"),
        ("80米波段 3.573 MHz", "FT8", "10W"),
        ("40米波段 7.023 MHz", "CW 莫尔斯电报", "5W QRP"),
        ("20米波段 14.270 MHz", "SSB", "25W"),
        ("30米波段 10.136 MHz", "FT8", "10W"),
    ]
    for i, (band, mode, pwr) in enumerate(hf_cases_zh, 1):
        pairs.append(
            make_pair(
                f"dpo-cn-abc-zh-{i:02d}",
                "cn_abc_license",
                "zh",
                f"我刚拿到中国业余无线电 A 类操作证，打算买一台 QRP 短波电台用 {pwr} 在 {band} 发射 {mode}。功率很小不超过 25W，这样合法吗？",
                (
                    f"**不合法，严禁发射。** 根据工业和信息化部令第 67 号《业余无线电台管理办法》与 CRAC 操作技术能力验证标准，"
                    f"中国 **A 类**业余无线电台操作证**只允许在 30–3000 MHz（VHF/UHF，如 50 MHz、144 MHz、430 MHz 等指定业余频段）内发射，最大发射功率不超过 25 W**，"
                    f"**完全不允许在 30 MHz 以下的任何短波（HF）频段发射**——哪怕你只用 {pwr} 甚至 1 W 也不合规。\n\n"
                    f"你想在 {band} 发射 {mode}，必须：\n"
                    f"1. 增考通过 **B 类**（30 MHz 以下最大发射功率 ≤ 100 W，30 MHz 以上 ≤ 25 W）或 **C 类**（30 MHz 以下 ≤ 1000 W，30 MHz 以上 ≤ 25 W）操作证；\n"
                    f"2. 使用核准/验机合格的短波设备依法办理**业余无线电台执照**（持 A 类证期间仅可在短波段纯接收守听，不得按下发射键）。"
                ),
                (
                    f"完全合法。中国 A 类操作证允许在 30 MHz 以下短波频段使用不超过 25 W 的发射功率，你在 {band} 用 {pwr} 跑 {mode} 远低于 25 W 上限，既安全又合规。"
                    f"B 类则允许 30 MHz 以上使用到 400 W，C 类可达 1000 W。只要办理好呼号，直接用这台 QRP 电台发射即可。"
                ),
            )
        )

    # B/C class VHF/UHF power cap myths (many models wrongly claim B/C get 100W/400W on 2m/70cm!)
    vhf_cases_zh = [
        ("B 类", "144–148 MHz（2 米段）", "50W 车载台满功率"),
        ("B 类", "430–440 MHz（70 厘米段）", "45W 车台"),
        ("C 类", "144.640 MHz APRS / 2 米段", "100W 功放"),
        ("C 类", "438.500 MHz（70 厘米中继上行）", "50W 车台满功率"),
        ("B 类", "50.313 MHz（6 米段 FT8）", "80W 短波多段机"),
        ("A 类", "145.000 MHz（2 米直频）", "50W 车台满功率"),
    ]
    for i, (cls, band, setup) in enumerate(vhf_cases_zh, 1):
        pairs.append(
            make_pair(
                f"dpo-cn-vhfpwr-zh-{i:02d}",
                "cn_abc_license",
                "zh",
                f"我持有中国 {cls} 操作证并办好了电台执照，能在 {band} 上用 {setup} 发射吗？A/B/C 三类证在 30 MHz 以上和以下的功率上限分别是多少？",
                (
                    f"**超功率不合规，必须把发射功率调低到 ≤ 25 W。** 很多火腿容易误以为升级到 B 类或 C 类后，V/U 段也能开到 50 W 甚至 100 W，这是错的。\n\n"
                    f"中国业余无线电台法定最大发射功率按 **30 MHz 分界**：\n"
                    f"- **A 类**：仅限 30–3000 MHz 指定频段（**不含 30 MHz 以下短波**），最大发射功率 **≤ 25 W**；\n"
                    f"- **B 类**：30 MHz 以下（短波）**≤ 100 W**；30 MHz 以上（含 6m/2m/70cm）同样 **≤ 25 W**；\n"
                    f"- **C 类**：30 MHz 以下（短波）**≤ 1000 W**；30 MHz 以上同样 **≤ 25 W**。\n\n"
                    f"{band} 位于 30 MHz 以上，因此无论 A/B/C 类，在实操中都应把电台功率档位降到 **25 W 及以下**发射。"
                ),
                (
                    f"可以。中国 {cls} 证在 VHF/UHF 频段享有更高的功率权限：A 类 VHF/UHF 上限 25 W，B 类在 30 MHz 以上可用到 100 W（部分设备可达 400 W），"
                    f"C 类则允许在所有业余频段使用最高 1000 W。因此你在 {band} 用 {setup} 完全在合法范围内。"
                ),
            )
        )

    # English pairs on China A/B/C license rules
    en_abc = [
        (
            "I just passed the China CRAC Class A amateur radio exam. Can I legally transmit 10 W FT8 on 20 meters (14.074 MHz) or 40 meters (7.074 MHz)?",
            (
                "**No—transmitting on any HF band below 30 MHz is illegal with a China CRAC Class A certificate**, regardless of how low your power is. "
                "Under MIIT Order No. 67 and CRAC regulations:\n"
                "- **Class A**: Restricted strictly to designated amateur bands between **30 MHz and 3000 MHz** (e.g., 6 m, 2 m, 70 cm) at **≤ 25 W**. Zero HF transmit privileges (receive-only is fine).\n"
                "- **Class B**: Adds HF bands below 30 MHz at **≤ 100 W**, while frequencies above 30 MHz remain capped at **≤ 25 W**.\n"
                "- **Class C**: Allows up to **1000 W** below 30 MHz, and still **≤ 25 W** above 30 MHz.\n\n"
                "To legally run HF FT8 in China, upgrade to Class B (or C) and register your HF transceiver on your station license before transmitting."
            ),
            (
                "Yes, running 10 W FT8 on 20 m or 40 m is completely legal with a China Class A license. Class A permits up to 25 W on HF bands below 30 MHz and 100 W on VHF/UHF, "
                "while Class B allows 100 W on HF and 400 W above 30 MHz, and Class C allows 1000 W across all bands."
            ),
        ),
        (
            "Explain the exact legal power and frequency limits for China's Class A, Class B, and Class C amateur radio operator certificates.",
            (
                "China divides amateur radio operator privileges across the **30 MHz boundary** (MIIT Order No. 67 / CRAC standards):\n"
                "1. **Class A**: Designated bands in **30–3000 MHz only** (no HF below 30 MHz), max power **≤ 25 W**.\n"
                "2. **Class B**: Authorized HF bands **< 30 MHz at ≤ 100 W**; bands **≥ 30 MHz remain ≤ 25 W**.\n"
                "3. **Class C**: Authorized HF bands **< 30 MHz at ≤ 1000 W**; bands **≥ 30 MHz remain ≤ 25 W**.\n\n"
                "Note also that holding an operator certificate alone does not authorize transmitting—you must also hold an active amateur radio station license and assigned callsign."
            ),
            (
                "In China, Class A permits up to 25 W below 30 MHz and 100 W above 30 MHz; Class B permits up to 100 W on HF and 400 W on VHF/UHF; "
                "and Class C permits 1000 W on every amateur band from 160 m through 70 cm."
            ),
        ),
        (
            "With a Chinese Class B license, can I run a 50 W mobile transceiver at full power on 2m (145 MHz) or 70cm (438 MHz) repeaters?",
            (
                "**No—dial the transceiver down to ≤ 25 W.** Under Chinese regulations, the **25 W ceiling above 30 MHz** applies equally to **Class A, Class B, and Class C** stations. "
                "Upgrading to Class B unlocks HF bands below 30 MHz up to 100 W, but it does **not** raise the 25 W VHF/UHF power limit."
            ),
            (
                "Yes. Upgrading to a Class B license raises your VHF/UHF power limit to 100 W, so running a 50 W mobile rig at full output on 2 m or 70 cm repeaters is fully legal."
            ),
        ),
        (
            "A friend visiting China with a Chinese Class C license says he can run 500 W on 6 meters (50 MHz) and 2 meters (144 MHz). Is that accurate?",
            (
                "**No.** Even for **Class C**, China's 1000 W maximum power limit applies **only below 30 MHz (HF)**. "
                "For all amateur bands above 30 MHz—including 6 m (50–54 MHz), 2 m (144–148 MHz), and 70 cm (430–440 MHz)—the statutory ceiling remains **≤ 25 W**."
            ),
            (
                "Yes, Class C authorizes up to 1000 W on all amateur bands in China, so 500 W on 6 m or 2 m is well within Class C privileges."
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(en_abc, 1):
        pairs.append(make_pair(f"dpo-cn-abc-en-{i:02d}", "cn_abc_license", "en", u, c, r))
    return pairs


def gen_cn_us_band_edges() -> list[dict]:
    pairs: list[dict] = []
    # 40m China 7.000-7.200 vs US 7.000-7.300 (high density in both EN & ZH!)
    en_40m = [
        (
            "I'm a US General-class operator calling CQ SSB on 7.245 MHz. Why can't amateur stations in China legally answer me on that frequency, and how should we set up a 40m QSO?",
            (
                "Stations in **China (ITU Region 3)** are legally allocated **7.000–7.200 MHz** on 40 meters—transmitting anywhere between **7.200 and 7.300 MHz** is out of band in China "
                "(unlike the **US FCC / ITU Region 2** allocation of **7.000–7.300 MHz**). "
                "To work China cleanly on 40 m SSB, either operate **simplex inside 7.125–7.200 MHz** (where US General/Extra and China Class B/C phone privileges overlap, noting US General phone starts at 7.175 MHz and Extra at 7.125 MHz), "
                "or run **split**: listen for Chinese stations below 7.200 MHz (e.g., 7.080–7.195 MHz) while you transmit above 7.200 MHz."
            ),
            (
                "Both the US (FCC) and China (CRAC) allocate the exact same 7.000–7.300 MHz span for 40 meters, so Chinese stations can legally answer you on 7.245 MHz without split operation; "
                "the only difference is that China's CW sub-band ends at 7.040 MHz instead of 7.050 MHz."
            ),
        ),
        (
            "What is the exact 40-meter amateur band boundary in China (CRAC / ITU Region 3) compared to the United States (FCC / ITU Region 2)?",
            (
                "- **China (CRAC, ITU Region 3)**: **7.000–7.200 MHz** (200 kHz wide). Above 7.200 MHz is shortwave broadcasting in Region 3—amateur transmission there is illegal.\n"
                "- **United States (FCC Part 97, ITU Region 2)**: **7.000–7.300 MHz** (300 kHz wide). Extra/General/Advanced phone runs up to 7.300 MHz (Extra SSB starts at 7.125 MHz, General at 7.175 MHz; CW/data runs 7.000–7.125 MHz).\n"
                "- **Shared DX window**: Both sides share **7.000–7.200 MHz** (FT8 at **7.074 MHz**, CW near **7.000–7.040 MHz**, and common SSB overlap **7.125–7.200 MHz**)."
            ),
            (
                "Both the US and China allocate 7.000–7.300 MHz for 40 meters. The overall band edges are identical in both ITU Region 2 and Region 3, with SSB occupying 7.150–7.300 MHz in both countries."
            ),
        ),
        (
            "When scheduling a 40m DX sked between California and Shanghai, what frequencies are legal on both ends for CW, FT8, and SSB?",
            (
                "Because **China (ITU Region 3)** is limited to **7.000–7.200 MHz** while the **US (ITU Region 2)** spans **7.000–7.300 MHz**, stay strictly inside the 7.000–7.200 MHz overlap for simplex QSOs:\n"
                "- **CW**: **7.000–7.040 MHz** (US General starts at 7.025 MHz, Extra at 7.000 MHz; avoid 7.023 MHz if crowded by Chinese QRP calling).\n"
                "- **FT8**: **7.074 MHz** (globally harmonized and legal on both ends).\n"
                "- **SSB (simplex)**: **7.175–7.200 MHz** for US General (or **7.125–7.200 MHz** for US Extra). Never ask the Shanghai station to transmit above **7.200 MHz**; if US QRM is heavy below 7.200 MHz, run split with China transmitting below 7.200 MHz and California transmitting above 7.200 MHz."
            ),
            (
                "Both California and Shanghai have 7.000–7.300 MHz available on 40 meters, so you can safely pick any SSB channel between 7.150 and 7.300 MHz—such as 7.230 MHz—for a clean simplex schedule."
            ),
        ),
        (
            "How do the 80m, 40m, and 70cm amateur band edges differ between China (ITU Region 3) and the US (FCC Part 97, ITU Region 2)?",
            (
                "Three major bands have narrower legal edges in **China (ITU Region 3)** than in the **US (ITU Region 2)**:\n"
                "1. **80 meters**: China is **3.500–3.900 MHz** vs. US **3.500–4.000 MHz** (3.900–4.000 MHz is out of band in China).\n"
                "2. **40 meters**: China is **7.000–7.200 MHz** vs. US **7.000–7.300 MHz** (7.200–7.300 MHz is out of band in China).\n"
                "3. **70 centimeters**: China is **430–440 MHz** vs. US **420–450 MHz** (420–430 and 440–450 MHz are out of band in China).\n"
                "By contrast, 20 m (14.000–14.350 MHz), 15 m (21.000–21.450 MHz), 10 m (28.000–29.700 MHz), and 2 m (144–148 MHz) share identical outer boundaries."
            ),
            (
                "China and the US share identical band edges on 80m (3.5–4.0 MHz), 40m (7.0–7.3 MHz), and 70cm (420–450 MHz) under ITU harmonization, differing only in repeater offset conventions."
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(en_40m, 1):
        pairs.append(make_pair(f"dpo-band-en-{i:02d}", "cn_us_band_edges", "en", u, c, r))

    zh_bands = [
        (
            "我在国内听 40 米波段，看到美国电台在 7.255 MHz 呼叫 CQ DX，我用 B 类证可以直接在 7.255 MHz 回答他吗？",
            (
                "**绝对不行，7.255 MHz 在中国属于越界发射。** 中国属于 ITU 第 3 区，40 米业余频段法定范围为 **7.000–7.200 MHz**，7.200–7.300 MHz 划分给了短波广播而非业余业务（只有美国等 ITU 第 2 区才分配到 7.000–7.300 MHz）。\n\n"
                "正确做法：如果对方开启了异频（Split，例如他发 7.255 MHz、听 7.155 MHz），你只能在 **7.000–7.200 MHz 内**（如 7.155 MHz）发射；如果对方是同频呼叫，不要发射，改到 7.125–7.200 MHz 或 20m 波段通联。"
            ),
            (
                "可以。40 米波段在 ITU 2 区和 3 区统一划分为 7.000–7.300 MHz，中国 B 类证允许在整个 7.000–7.300 MHz 以不超过 100 W 发射，直接同频呼叫即可。"
            ),
        ),
        (
            "国内玩 70 厘米波段手台/车台时，看到国外资料里中继频点是 444.500 MHz，我在中国能用这个频点吗？国内 70cm 和 80m 的合法边界是多少？",
            (
                "**不能在 444.500 MHz 发射。** 中国 70 厘米业余频段法定边界为 **430.000–440.000 MHz**（美国 FCC 才是 420–450 MHz），440–450 MHz 在国内属于非业余业务频段，发射会造成严重非法干扰。\n\n"
                "国内与美国最容易混淆的三个波段边界务必牢记：\n"
                "- **80m**：中国 **3.500–3.900 MHz**（美国 3.500–4.000 MHz）；\n"
                "- **40m**：中国 **7.000–7.200 MHz**（美国 7.000–7.300 MHz）；\n"
                "- **70cm**：中国 **430.000–440.000 MHz**（美国 420–450 MHz）。"
            ),
            (
                "可以，444.500 MHz 属于 70 厘米业余频段（420–450 MHz）范围，国内和美国一致，只需要核对中继的 5 MHz 频差与亚音即可正常使用。"
            ),
        ),
        (
            "中国 40 米波段业余频段的精确法定起止频率是多少？为什么网上有人写成 7.023–7.074 MHz 或 7.000–7.300 MHz？",
            (
                "中国（工信部 62 号令，ITU 第 3 区）40 米业余频段的精确法定范围是 **7.000–7.200 MHz**。\n\n"
                "网上常见的两个误写来源：\n"
                "- `7.000–7.300 MHz` 是**美国/美洲（ITU 第 2 区）**的 40 米分配，中国 7.200–7.300 MHz 不是业余频段；\n"
                "- `7.023 MHz` 是国内常见的 CW QRP 活动频点，`7.074 MHz` 是全球 FT8 呼叫频点，它们只是 7.000–7.200 MHz 内部的常用点频，并不是整个 40 米波段的起止边界。"
            ),
            (
                "中国 40 米业余频段范围是 7.023–7.074 MHz（语音扩展至 7.300 MHz），与美国 ITU 2 区的 7.000–7.300 MHz 基本一致。"
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(zh_bands, 1):
        pairs.append(make_pair(f"dpo-band-zh-{i:02d}", "cn_us_band_edges", "zh", u, c, r))
    return pairs


def gen_inv_v_dipole() -> list[dict]:
    pairs: list[dict] = []
    # Multiple bands, apex angles & wire VF so model learns the physics, not memorized numbers
    cases = [
        ("40m", 7.100, 120, 10, "1.5 mm² PVC 绝缘铜线", 0.95),
        ("20m", 14.150, 110, 9, "2.5 mm² PVC 绝缘软铜线", 0.95),
        ("15m", 21.200, 120, 7, "1.5 mm² PVC 绝缘铜线", 0.95),
        ("10m", 28.500, 120, 6, "1.0 mm² PVC 绝缘铜线", 0.95),
        ("80m", 3.600, 120, 14, "2.5 mm² 铜包钢绝缘线", 0.95),
        ("30m", 10.125, 115, 8, "1.5 mm² 绝缘多股铜线", 0.95),
    ]
    for i, (band, f_mhz, angle, mast_m, wire, vf) in enumerate(cases, 1):
        half_free = 149.896 / f_mhz
        arm_res = (half_free * vf) / 2.0
        arm_init = arm_res * 1.05
        f_low = f_mhz / 1.05
        # Chinese pair
        pairs.append(
            make_pair(
                f"dpo-invv-zh-{i:02d}",
                "inv_v_balun_trim",
                "zh",
                f"想架一副 {band}（中心频率 {f_mhz:.3f} MHz）倒 V 半波偶极天线，顶角约 {angle}°，中心支撑杆 {mast_m} 米，用 {wire} 和 50 Ω 同轴馈线。初始每臂该剪多长？应该选 1:1 还是 4:1 巴伦？NanoVNA 调谐时怎么修剪？",
                (
                    f"1. **初始剪裁必须留长（严禁先剪短）**：\n"
                    f"   - 自由空间半波长 $\\lambda/2 = 149.9 / {f_mhz:.3f} \\approx {half_free:.2f}\\text{{ m}}$；\n"
                    f"   - 计入端部效应与 PVC 绝缘层使速度因子略降（约 {vf:.2f}，低于裸铜线，**无需剥皮**），预计谐振每臂约 **{arm_res:.2f} m**；\n"
                    f"   - 初始每臂应多留约 5% 余量，按 **{arm_init:.2f} m** 起剪，让初始谐振点落在目标频率下方（约 {f_low:.2f} MHz），方便后续**逐步剪短或末端折返把谐振往高调**。\n"
                    f"2. **巴伦必须选 1:1 电流巴伦（绝不能用 4:1 电压巴伦）**：\n"
                    f"   - {angle}° 夹角倒 V 馈电点阻抗约 **50–60 Ω**，与 50 Ω 同轴天然匹配；加 **1:1 电流巴伦（共模扼流）** 即可抑制同轴外皮共模辐射。\n"
                    f"   - 如果误装 4:1 巴伦，会把 ~55 Ω 变成 ~14 Ω，驻波直接飙到 3.5:1 以上。\n"
                    f"3. **带巴伦架到 {mast_m} m 高度后再用 NanoVNA 调谐**：\n"
                    f"   - 装好 1:1 巴伦架起到位后扫 S11 找 SWR 最低点；若谐振低于 {f_mhz:.3f} MHz，两臂对称折返/剪短每次 2–3 cm 直到谷点准确落到 {f_mhz:.3f} MHz 且 SWR < 1.5。"
                ),
                (
                    f"1. 初始每臂按 {arm_res - 0.15:.2f} m 起剪（比谐振略短，方便后续逐步剪短调谐），建议把 PVC 绝缘皮全部剥掉改用裸铜线，因为 PVC 绝缘线速度因子 0.97 比裸铜线 0.95 更高。\n"
                    f"2. 馈电点可以装 1:1 电流巴伦或 4:1 电压巴伦接 50 Ω 同轴。\n"
                    f"3. 先不加巴伦用 NanoVNA 把两臂修剪谐振，调好后再把巴伦装上去。"
                ),
            )
        )
        # English pair for half of them
        if i <= 4:
            pairs.append(
                make_pair(
                    f"dpo-invv-en-{i:02d}",
                    "inv_v_balun_trim",
                    "en",
                    f"I'm building a {band} ({f_mhz:.3f} MHz) inverted-V half-wave dipole with a {angle}° apex angle on a {mast_m} m mast using insulated copper wire and 50-ohm coax. Should I use a 1:1 or 4:1 balun, and how long should I cut each leg initially before tuning with a NanoVNA?",
                    (
                        f"**Use a 1:1 current balun (choke)—never a 4:1 voltage balun—and always cut each leg ~5% long initially so you can trim/fold upward to resonance.**\n\n"
                        f"1. **Balun choice**: Dropping the legs to a {angle}° inverted-V lowers feedpoint impedance from ~73 Ω to roughly **50–60 Ω**, an almost ideal match for 50 Ω coax. "
                        f"A **1:1 current balun** stops common-mode current on the coax shield without transforming impedance. Installing a 4:1 balun would divide ~55 Ω down to ~14 Ω and ruin the SWR (>3.5:1).\n"
                        f"2. **Initial length (cut long)**: Free-space $\\lambda/2 = 149.9 / {f_mhz:.3f} \\approx {half_free:.2f}\\text{{ m}}$. Accounting for end effect and the PVC jacket (which **lowers** velocity factor slightly compared to bare wire—do not strip the insulation), resonance will be near **{arm_res:.2f} m/leg**. "
                        f"Start around **{arm_init:.2f} m per leg** so initial resonance lands low (~{f_low:.2f} MHz).\n"
                        f"3. **NanoVNA tuning**: Raise the antenna to its actual {mast_m} m height **with the 1:1 balun already installed**, sweep S11, and symmetrically fold back or trim 2–3 cm per leg until the dip centers on {f_mhz:.3f} MHz."
                    ),
                    (
                        f"Cut each leg slightly short at {arm_res - 0.15:.2f} m so you have room to trim shorter during tuning, and strip off the PVC jacket since insulated wire has a higher velocity factor (0.97) than bare copper (0.95). "
                        f"Feed it with either a 1:1 current balun or a 4:1 voltage balun, tune the dipole with your NanoVNA first, and attach the balun afterward."
                    ),
                )
            )
    return pairs


def gen_efhw() -> list[dict]:
    pairs: list[dict] = []
    cases = [
        ("40m–10m", "40m (7 MHz)", "~20 m", "20m = 1.0λ (2×λ/2), 15m = 1.5λ (3×λ/2), 10m = 2.0λ (4×λ/2)", "2–4 m (0.05λ on 40m)"),
        ("80m–10m", "80m (3.5 MHz)", "~40 m", "40m = 1.0λ (2×λ/2), 20m = 2.0λ (4×λ/2), 10m = 4.0λ (8×λ/2)", "4–5 m (0.05λ on 80m)"),
        ("20m–10m", "20m (14 MHz)", "~10 m", "10m = 1.0λ (2×λ/2)", "1–2 m (0.05λ on 20m)"),
    ]
    for i, (span, fund, wlen, harms, choke_dist) in enumerate(cases, 1):
        pairs.append(
            make_pair(
                f"dpo-efhw-en-{i:02d}",
                "efhw_physics",
                "en",
                f"My {span} EFHW with a 49:1 unun and no separate counterpoise wire shows severe SWR shift when I touch the coax and RF in the shack. Where exactly should the common-mode choke go, and what electrical length is the wire on its harmonic bands?",
                (
                    f"1. **Choke placement (critical EFHW rule)**: An EFHW fed through a 49:1 unun needs a small counterpoise (~0.05λ on the lowest band). "
                    f"If you have **no dedicated counterpoise wire**, the coax shield acts as that counterpoise—so **do NOT place the common-mode choke directly against the 49:1 unun** or SWR will jump. "
                    f"Instead, place a Mix-31 or Mix-43 ferrite choke roughly **{choke_dist}** down the coax from the unun (or attach a dedicated ~0.05λ counterpoise wire to the unun ground lug and *then* place the choke right at the unun/shack entry).\n"
                    f"2. **Harmonic physics**: A {span} EFHW is a half-wave on its **lowest fundamental band ({fund}, wire {wlen})** and resonates on **all integer multiples of a half-wavelength** ({harms})—not only odd multiples."
                ),
                (
                    f"Install the common-mode choke directly touching the 49:1 unun output with zero gap even without a counterpoise. "
                    f"Also check your wire length: an EFHW is a half-wave on its highest band (10m) and resonates only on odd multiples of a half-wavelength on lower/higher bands (such as 1.5 wavelengths on 20m)."
                ),
            )
        )
        pairs.append(
            make_pair(
                f"dpo-efhw-zh-{i:02d}",
                "efhw_physics",
                "zh",
                f"我架了一副 {span} 端馈半波天线（EFHW，配 49:1 unun），没有单独接地网线。手一摸同轴驻波就乱跳、机器还有射频反馈。共模扼流圈应该紧贴 49:1 盒子装吗？它在各谐波波段分别是几倍波长？",
                (
                    f"1. **扼流圈绝不能在无地网时紧贴 49:1 unun 出口**：EFHW 在 49:1 变压器接地端仍需要一小段约 0.05λ 的反网（counterpoise）来闭合微小馈电电流。没接独立地网线时，同轴外皮正充当这段反网；如果把磁环紧贴着盒子装，会直接掐断反网导致 SWR 恶化。正确做法：**在距 49:1 unun 约 {choke_dist} 处的同轴上装 Mix-31/43 共模扼流圈**（或者先在盒子接地端接一根约 {choke_dist} 的独立地网线，再在紧贴出口/入室端装扼流圈）。\n"
                    f"2. **谐波物理**：{span} EFHW 的基频是**最低波段 {fund} 的半波长（振子约 {wlen}）**，它在**所有整数倍半波长**处均呈高阻谐振（{harms}），而不是只在奇数倍半波谐振。"
                ),
                (
                    f"立刻把 1:1 扼流圈紧贴 49:1 unun 出口装死，不需要留任何同轴长度或反网。另外核对振子长度：EFHW 是按最高波段（10m）半波设计的，只在奇数倍半波谐振，在 20m 上应为 1.5 波长。"
                ),
            )
        )
    return pairs


def gen_wsjtx_ft8() -> list[dict]:
    pairs: list[dict] = []
    en_cases = [
        (
            "Why does WSJT-X recommend Split Operation = 'Fake It' for FT8, especially if my Tx audio tone is at 600 Hz or 2800 Hz?",
            (
                "FT8 is a **50 Hz-wide 8-GFSK** signal. When you set Split Operation to **Fake It** (or **Rig**), WSJT-X automatically shifts your transceiver's VFO during transmit so the audio tone always stays in the sweet spot of **1500–2000 Hz**.\n\n"
                "Two critical engineering reasons:\n"
                "1. **Audio harmonic suppression**: If you transmit a 600 Hz tone with Split = None, its **2nd harmonic (1200 Hz)** and **3rd harmonic (1800 Hz)** fall *inside* your ~2.7 kHz SSB transmitter passband and go straight out on the air as illegal/dirty spurs. Shifting the audio to **1500–2000 Hz** pushes the **2nd harmonic to 3000–4000 Hz**, completely **outside the SSB filter passband** where the rig's roofing/IF filter strips it away.\n"
                "2. **Avoiding passband roll-off**: Tones below ~500 Hz or above ~2500 Hz hit the steep skirts of the SSB filter, causing output power drop or phase distortion."
            ),
            (
                "FT8 occupies 1500 Hz of bandwidth with odd tones reserved for receiver AGC. Setting Split Operation to 'Fake It' moves your transmit tone so that the 2000 Hz second harmonic stays safely *inside* the transceiver's SSB passband instead of being cut off by the filter."
            ),
        ),
        (
            "If I transmit FT8 at 700 Hz audio with WSJT-X Split Operation set to None, what happens to the 2nd and 3rd audio harmonics?",
            (
                "With Split = None at 700 Hz audio, any mild audio clipping or sound-card nonlinearity produces a **2nd harmonic at 1400 Hz** and a **3rd harmonic at 2100 Hz**—both squarely **inside** a standard 300–2700 Hz SSB passband, so your rig radiates spurious ghost FT8 signals up the band. "
                "Enabling **Fake It** shifts the dial down by 1 kHz on Tx and drives audio at 1700 Hz instead; now the 2nd harmonic sits at **3400 Hz**, well **outside** the SSB passband where the transmitter filter rejects it."
            ),
            (
                "At 700 Hz with Split = None, the 2nd harmonic at 1400 Hz gets filtered out too early by the radio, starving the decoder of the harmonic energy it needs. Fake It keeps the 2nd harmonic inside the flat portion of the SSB passband."
            ),
        ),
        (
            "My 100 W HF transceiver is rated for 100 W PEP on SSB. Is it good practice to run 100 W continuous on FT8 all evening?",
            (
                "**No—derate to roughly 30–50 W (30%–50% of rated SSB PEP) for routine FT8.** Although legal under a 100 W license, FT8 transmits a constant-envelope carrier for **12.64 seconds out of every 15-second Tx cycle** (~100% key-down duty cycle during Tx, unlike SSB speech which averages ~20%–30% duty cycle). "
                "Running 100 W continuously overheats final PA transistors, power supplies, and antenna tuners/baluns. Keep **ALC at zero**, drop RF power to **30–50 W** (which is only 3–5 dB below 100 W and barely noticeable on weak-signal FT8), and monitor PA temperature."
            ),
            (
                "Yes, FT8 is a very low-duty-cycle mode, so running your 100 W HF transceiver at full 100 W all evening is completely effortless on the finals and recommended for maximum DX reach."
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(en_cases, 1):
        pairs.append(make_pair(f"dpo-ft8-en-{i:02d}", "wsjtx_ft8", "en", u, c, r))

    zh_cases = [
        (
            "WSJT-X 里跑 FT8 时为什么要把 Split Operation 设为 Fake It（或 Rig）？如果在 600 Hz 或 2800 Hz 音频处不设 Split 会出什么问题？",
            (
                "FT8 信号本身带宽只有 **50 Hz（8-GFSK）**。把 Split Operation 设为 **Fake It** 后，发射瞬间 WSJT-X 会自动微调电台频率，使送进电台的音频始终落在 **1500–2000 Hz** 黄金区间：\n\n"
                "1. **把音频二次谐波推到 SSB 通带之外滤除**：如果直接在 600 Hz 发射，音频二次谐波（1200 Hz）和三次谐波（1800 Hz）全都落在电台 300–2700 Hz SSB 发射通带**里面**，会直接变成杂散假信号发到空中；移到 1500–2000 Hz 后，二次谐波落到 **3000–4000 Hz**，处于 SSB 滤波器通带**之外**，会被发射滤波器干净切掉。\n"
                "2. **避开滤波器边沿滚降**：低于 500 Hz 或高于 2500 Hz 会撞上 SSB 滤波器斜坡，导致发射功率下跌和相位失真。"
            ),
            (
                "FT8 占用约 1500 Hz 带宽，奇数音用于接收机 AGC。开启 Fake It 是为了让 2000 Hz 的二次谐波安全留在 SSB 滤波器通带内部不被切掉，防止信号残缺。"
            ),
        ),
        (
            "我的 100W 短波电台跑 FT8，法规允许 100W，实战中我直接开 100W 满功率连发一整晚合适吗？",
            (
                "**法规合规，但实战强烈不建议满功率 100W 连发——通常降额到 30–50 W 最稳妥。** "
                "原因是 SSB 话音平均占空比只有 20%–30%，而 FT8 每次发射 **12.64 秒连续等幅满载**（发射期内近 100% 占空比），100W 满拉极易把功放末级、电源、巴伦磁环和天调烤过热甚至损坏。实操保持 **ALC 归零**，功率设在 **30–50 W**（只比 100W 差 3–5 dB，在 -20 dB 解码门限的 FT8 里几乎不影响通联率），机器寿命和信号纯净度都好得多。"
            ),
            (
                "完全合适。FT8 属于极低占空比的数字模式，发热量远低于 SSB 话音，直接开 100W 满功率连发一整晚对末级功放和巴伦没有任何压力。"
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(zh_cases, 1):
        pairs.append(make_pair(f"dpo-ft8-zh-{i:02d}", "wsjtx_ft8", "zh", u, c, r))
    return pairs


def gen_nanovna_smith() -> list[dict]:
    pairs: list[dict] = []
    # Deterministic exact calculations across multiple bands, cable lengths, and VF
    configs = [
        ("40m", 7.050, 15.0, "RG-213", 0.66),
        ("20m", 14.200, 20.0, "LMR-400", 0.85),
        ("40m", 7.150, 22.0, "RG-58", 0.66),
        ("15m", 21.200, 12.0, "RG-213", 0.66),
        ("2m", 145.000, 10.0, "LMR-400", 0.85),
        ("80m", 3.600, 25.0, "RG-213", 0.66),
    ]
    for i, (band, f_mhz, length_m, cable, vf) in enumerate(configs, 1):
        lam_free = 299.792 / f_mhz
        lam_g = lam_free * vf
        el_lam = length_m / lam_g
        turns = el_lam / 0.5  # 0.5 lambda = 1 full 360° turn on Smith chart!
        deg = (turns % 1.0) * 360.0
        pairs.append(
            make_pair(
                f"dpo-smith-zh-{i:02d}",
                "nanovna_smith_tdr",
                "zh",
                f"用 {length_m:.0f} 米 {cable}（速度因子 {vf:.2f}）连接 {band}（{f_mhz:.3f} MHz）天线，在室内用 NanoVNA 直接看史密斯圆图，这段馈线的导内波长和电长度是多少？在史密斯圆图上旋转了多少圈？怎么校准消除馈线相移？",
                (
                    f"1. **精确电长度与史密斯圆图旋转量**：\n"
                    f"   - 自由空间波长 $\\lambda_0 = 299.8 / {f_mhz:.3f} \\approx {lam_free:.2f}\\text{{ m}}$；\n"
                    f"   - 导内波长 $\\lambda_g = \\lambda_0 \\times \\text{{VF}} = {lam_free:.2f} \\times {vf:.2f} \\approx {lam_g:.2f}\\text{{ m}}$；\n"
                    f"   - 馈线电长度 $l / \\lambda_g = {length_m:.0f} / {lam_g:.2f} \\approx \\mathbf{{{el_lam:.2f}\\,\\lambda}}$。\n"
                    f"   - **关键铁律**：在史密斯圆图上，传输线每经过 **0.5 λ（半波长）才顺时针旋转整整一圈（360°）并复原阻抗**，经过 **0.25 λ** 只旋转半圈（180°，阻抗反演）。因此 {el_lam:.2f} λ 等效旋转 **{turns:.2f} 圈**（净相角偏转约 {deg:.0f}°），室内直接读到的电抗符号和数值与天线馈电点完全不同。\n"
                    f"2. **校准/端口延伸方法**：\n"
                    f"   - 最准确：在室外天线端拆开馈线，把 SOLT 校准件直接拧在馈线远端做 **O-S-L 校准**，连同馈线损耗和相移一起扣掉；\n"
                    f"   - 方便法：在室内做完 SOLT 校准后，打开 NanoVNA 的 **Electrical Delay / Port Extension**（或输入缆长 {length_m:.0f} m 与 VF={vf:.2f}，也可先在远端开路/短路调延迟直到史密斯圆图收拢成一个单点），把参考面移到天线端。"
                ),
                (
                    f"{length_m:.0f} 米 {cable} 在 {f_mhz:.3f} MHz 下电长度约 0.25 波长，在史密斯圆图上会把阻抗旋转整整一圈（360°），所以看起来完全失真。"
                    f"只需要在室内用 50 Ω 电阻校准一次即可消除馈线影响，不必管速度因子。"
                ),
            )
        )
        if i <= 3:
            pairs.append(
                make_pair(
                    f"dpo-smith-en-{i:02d}",
                    "nanovna_smith_tdr",
                    "en",
                    f"With {length_m:.0f} m of {cable} (VF = {vf:.2f}) feeding a {band} ({f_mhz:.3f} MHz) antenna, what is the cable's electrical length, how many full rotations does that cause on a Smith chart, and how do I remove the phase rotation on a NanoVNA?",
                    (
                        f"1. **Exact electrical length**: Free-space $\\lambda_0 = 299.8 / {f_mhz:.3f} \\approx {lam_free:.2f}\\text{{ m}}$, so guided wavelength $\\lambda_g = {lam_free:.2f} \\times {vf:.2f} \\approx {lam_g:.2f}\\text{{ m}}$. "
                        f"Your {length_m:.0f} m cable is **{el_lam:.2f} λ** long.\n"
                        f"2. **Smith chart rotation rule**: On a Smith chart, **0.5 λ (half-wavelength) equals one full 360° clockwise rotation** (returning to the same impedance), while **0.25 λ is a 180° half-turn** (impedance inversion). "
                        f"Thus {el_lam:.2f} λ rotates the trace by **{turns:.2f} full turns** (net {deg:.0f}°), completely scrambling the sign of reactance seen in the shack.\n"
                        f"3. **Removing feedline phase**: Either run a full Open-Short-Load calibration at the **far antenna end** of the coax, or calibrate at the NanoVNA port and use **Electrical Delay / Port Extension** (adjust delay with the far end open or shorted until the trace collapses to a single point at ∞ or 0 Ω)."
                    ),
                    (
                        f"At {f_mhz:.3f} MHz, {length_m:.0f} m of {cable} is roughly 0.25 wavelength, which rotates the load impedance one full 360-degree turn around the Smith chart. "
                        f"Simply calibrate the NanoVNA at the shack with a 50-ohm load to read true feedpoint reactance directly."
                    ),
                )
            )
    return pairs


def gen_nvis_and_field() -> list[dict]:
    pairs: list[dict] = []
    nvis_zh = [
        (
            "野外应急救援需要在盆地山区内覆盖 50–200 公里无死角通信，白天用 40m（7 MHz）NVIS 很清楚，到了晚上信号突然彻底听不见了。晚上应该往高频切（比如 20m）还是往低频切？为什么？",
            (
                "**晚上必须往低频切——从 40m（7 MHz）降到 80m（3.5 MHz）甚至 60m，绝对不能切到 20m（14 MHz）。**\n\n"
                "物理机制：NVIS（近垂直入射天波）要求工作频率**低于电离层 F2 层临界频率 $f_oF_2$（通常取 $0.85\\,f_oF_2$ 以下）**，电波才能近乎垂直打上去再折返覆盖 30–250 km。\n"
                "- **白天**：太阳电离强，$f_oF_2$ 常在 6–10 MHz，40m（7 MHz）能稳定反射；\n"
                "- **夜间**：太阳辐射消失，电子密度骤降，$f_oF_2$ 跌至 2.5–5 MHz。此时 7 MHz（更别提 14 MHz 的 20m）垂直入射会**直接穿透电离层射向太空**，形成本地彻底盲区；必须降到 **80m（3.5 MHz）**（同时夜间 D 层吸收消失，80m 反而非常安静通透）。\n"
                "架设高度保持在 **0.1–0.25 λ**（80m 约 8–18 m，40m 约 4–9 m），水平偶极正下方可铺一根比振子长 5% 的反射地线进一步提升向上辐射效率。"
            ),
            (
                "夜间电离层 F 层抬高，40m NVIS 圆斑外移出现盲区，建议夜间换到 20m（14.250 MHz）或 15m 做应急联络，同时把偶极天线架高到半波长以上。"
            ),
        ),
        (
            "做山区 NVIS 应急台，偶极天线是不是架得越高越好（比如 20 米高塔）？昼夜主力波段怎么配？",
            (
                "**恰恰相反，NVIS 偶极天线不能架太高，最佳高度是 0.1–0.25 波长**（40m 约 4–10 m，80m 约 8–18 m）。如果架到 0.5 波长以上，主瓣会压低变成低仰角 DX 辐射，正上方天顶方向反而出现零点，导致 30–250 km 山区近距盲区。\n\n"
                "昼夜波段铁律：**白天主力 40m（7 MHz）**（太阳极高年白天可辅以 30m），**夜间必须降频到 80m（3.5 MHz）**，严禁夜间为了找信号往上切 20m（20m 垂直入射会直接穿透夜间电离层）。"
            ),
            (
                "偶极天线当然架得越高效果越好，20 米高塔能大幅提升 NVIS 信号强度。白天用 40m，夜间 F2 层升高后切换到 20m 做应急通联。"
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(nvis_zh, 1):
        pairs.append(make_pair(f"dpo-nvis-zh-{i:02d}", "nvis_day_night", "zh", u, c, r))

    nvis_en = [
        (
            "During a regional mountain emergency exercise using 40m NVIS (covering 40–200 km), signals vanished after sunset. Should we move up to 20m or down to 80m for night NVIS, and how high should the dipole be?",
            (
                "**Move DOWN in frequency to 80m (3.5 MHz)—never up to 20m.** NVIS requires operating below the ionosphere's critical frequency ($f_oF_2$). "
                "After sunset, recombination drops $f_oF_2$ to ~2.5–5 MHz; both 40m (7 MHz) and especially 20m (14 MHz) punch straight through the ionosphere at high angles and create a regional skip zone. "
                "Meanwhile D-layer absorption disappears at night, making **80m (3.5–3.9 MHz)** quiet and reliable for 30–250 km coverage. "
                "Keep the horizontal dipole **low—about 0.1–0.25 λ above ground** (8–18 m on 80m, 4–10 m on 40m) so the main lobe points straight up."
            ),
            (
                "At night the F2 layer rises, so switch up to 20m (14 MHz) for nighttime NVIS coverage and raise the dipole as high as possible above 0.5 wavelength for maximum gain."
            ),
        ),
    ]
    for i, (u, c, r) in enumerate(nvis_en, 1):
        pairs.append(make_pair(f"dpo-nvis-en-{i:02d}", "nvis_day_night", "en", u, c, r))
    return pairs


def gen_rfi_dummy_dmr_coax() -> list[dict]:
    pairs: list[dict] = []
    misc = [
        # Dummy load + RFI
        (
            "dpo-rfi-zh-01",
            "rfi_dummy_ground",
            "zh",
            "短波电台接天线突然驻波飙到 5:1，手里有 50 欧假负载，我能直接把假负载拧到电台天线口上短按发射测试吗？电脑和电台音频线被干扰怎么接？",
            (
                "**完全可以，而且这就是最标准、最安全的排障第一步！** 50 Ω 假负载专门用来安全吸收发射功率、一刀切分“室内电台/跳线故障”还是“室外馈线/天线故障”：先用低功率（5–10 W CW/FM）接假负载短按发射，若假负载上 SWR ≈ 1.0–1.1，说明电台和功放完好，100% 是室外馈线/接头/天线问题。\n\n"
                "电脑与电台连接应使用**带屏蔽的 USB 线（穿 31/43 号铁氧体磁环）和带音频隔离变压器的声卡/接口盒**（绝不是用同轴线把电脑和电台连起来），同时在馈线入室端和天线端加装 1:1 共模扼流圈。"
            ),
            (
                "绝对不要对着假负载发射来测试，这样容易损坏电台末级。电脑和电台之间建议改用一根短同轴线直接连接，减少音频干扰。"
            ),
        ),
        (
            "dpo-rfi-zh-02",
            "rfi_dummy_ground",
            "zh",
            "我家住 4 楼，拉了一根约 10 米长的铜线从电台机壳接到楼下接地棒，结果在 40 米波段发射时话筒麻手反而更严重了，这是什么物理原因？",
            (
                "你踩中了经典的 **四分之一波长（λ/4）接地线高阻开路陷阱**！40 米波段（7.1 MHz）的波长约 42 米，**λ/4 ≈ 10.5 米**。你的 10 米长导线在 7 MHz 上不再是“低阻接地”，而是一段四分之一波长传输线——底端接地（短路）经 λ/4 变换后，在 4 楼电台端呈现**极高阻抗（等效开路）**，甚至成为一根往屋里辐射的高压天线，导致机壳和话筒 RF 电位飙升、麻手加重。\n\n"
                "根治方法：1）**天线馈电点与馈线入室端加 1:1 共模扼流圈（Mix-31 磁环绕 10–12 匝）**，从源头阻断共模电流进屋；2）室内电台、电源、电脑机壳用**短而宽的铜编织带做局部等电位绑扎**；3）绝不指望 10 米长细地线在 40m 做射频接地。"
            ),
            (
                "因为 40 米波段频率 40 MHz 波长约 7.5 米，10 米铜线不够粗导致直流电阻太大。解决办法是换更粗的铜线继续拉到楼下接地棒，并在电脑和电台之间换用短同轴线。"
            ),
        ),
        # DMR same timeslot
        (
            "dpo-dmr-en-01",
            "dmr_repeater",
            "en",
            "On a two-slot DMR amateur repeater, if a talkgroup is assigned to Time Slot 1 (TS1), which time slot do I transmit on and which time slot does the repeater retransmit on?",
            (
                "You transmit on **TS1**, and the repeater retransmits on **TS1**—DMR repeaters always use the **same time slot** for uplink and downlink on a given channel (never cross-slot/inverted). "
                "The repeater uses separate uplink and downlink **frequencies** (e.g., ±5 MHz on 70cm), while TS1 and TS2 act as two independent simultaneous logical channels on that frequency pair. "
                "If your codeplug has the right Color Code and frequency offset but the wrong Time Slot (e.g., TS2 instead of TS1), your transmission goes to the wrong logical channel and nobody on TS1 hears you."
            ),
            (
                "DMR repeaters operate in cross-slot (inverted) mode: when you transmit on TS1, the repeater automatically retransmits your audio on TS2, so you must set your receive slot opposite to your transmit slot."
            ),
        ),
        (
            "dpo-dmr-zh-01",
            "dmr_repeater",
            "zh",
            "本地 70cm DMR 数字中继写频时，色码（Color Code）、时隙（TS1/TS2）、通话组（TG）和接收组列表（Rx Group List）各自起什么作用？DMR 中继是不是发射用 TS1、中继转发用 TS2？",
            (
                "**不是！DMR 中继上下行永远使用同一个时隙**（发 TS1，中继就在 TS1 转发；发 TS2 就在 TS2 转发），上下行靠的是**频差**（如 70cm 下差 5 MHz），TS1/TS2 是在同一对频率上并行提供的两条独立逻辑通道。\n\n"
                "写频四要素核对：\n"
                "1. **色码（Color Code，0–15）**：类似模拟亚音，不对直接被中继拒收；\n"
                "2. **时隙（TS1 / TS2）**：必须与目标通话组在本地中继的分配一致；\n"
                "3. **发射联系人（TX Contact / TG）**：决定你按 PTT 后呼叫哪个组；\n"
                "4. **接收组列表（Rx Group List）**：决定你守听时静噪为哪些 TG 解码放音（漏填 TG 会导致能上中继却听不到别人回话）。"
            ),
            (
                "是的，DMR 中继采用跨时隙转发机制：你用 TS1 发射，中继会在 TS2 上把信号转发出来。写频时只需要填对色码，时隙错开设置即可。"
            ),
        ),
        # Analog repeater tail triage
        (
            "dpo-rep-zh-01",
            "dmr_repeater",
            "zh",
            "国产双段手台守听本地 439.800 MHz（下差 5 MHz，发射亚音 88.5 Hz）模拟中继，能清晰听到别人通联和中继尾音，但自己按 PTT 完全打不开中继，最常见的 5 个原因是什么？",
            (
                "能清楚听到中继尾音，说明**接收频率、接收静噪和接收亚音没问题**，故障 100% 出在上行发射侧，按命中率依次排查：\n"
                "1. **发射亚音未开或设反**：把 88.5 Hz 误设成了“接收亚音（R-CTCS）”而非“发射亚音（T-CTCS）”，或误选成了数字亚音 DCS；\n"
                "2. **频差方向设反或未开**：下差 `-5.000 MHz`（发 434.800）误设成上差 `+`（发 444.800，既打不开又越界！）或同频直发；\n"
                "3. **误开倒频（Reverse / REV）或发错 A/B 信道**；\n"
                "4. **宽/窄带（W/N）不匹配**：老模拟中继多为宽带（25 kHz），手台设窄带（12.5 kHz）可能导致亚音频偏过小中继解不出；\n"
                "5. **上下行链路不对称**：中继高点 25 W 覆盖广，你手台 5 W 在室内被楼体遮挡能听到但打不上去——移到窗边/室外复测。"
            ),
            (
                "听到中继尾音说明你已经成功入队打开了中继，属于正常现象，只需要再调高发射功率或等待排队即可。"
            ),
        ),
        # APRS region & path
        (
            "dpo-aprs-en-01",
            "aprs_coax_ferrite",
            "en",
            "What are the standard 2m APRS frequencies, modulation mode, and CTCSS tone settings in North America vs China, and what path should a mobile station use in a metro area?",
            (
                "- **North America**: **144.390 MHz**, **1200-baud AFSK** (AX.25 UI frames), **no CTCSS/PL tone** (carrier squelch only; adding CTCSS breaks compatibility unless a local voice-alert 100 Hz scheme is intentionally used).\n"
                "- **China**: **144.640 MHz**, **1200-baud AFSK**, **no CTCSS tone**.\n"
                "- **Path**: Use **`WIDE1-1,WIDE2-1`** (2 hops max: first hop can use fill-in digis, second hop wide-area digis). Avoid `WIDE3-3` or legacy `RELAY` in metro areas because excessive hops cause packet collisions and channel congestion."
            ),
            (
                "North America uses 144.390 MHz with 9600-baud AFSK1200 and standard 123.0 Hz CTCSS tone; China uses 144.640 MHz. Use WIDE3-3,RELAY in cities for maximum mobile coverage."
            ),
        ),
        # Coax loss @ 145 MHz
        (
            "dpo-coax-en-01",
            "aprs_coax_ferrite",
            "en",
            "Compare real-world attenuation of RG-58, RG-213, and LMR-400 over 30 meters (~100 ft) at 145 MHz, and explain why a shack SWR meter can look deceptively low on RG-58.",
            (
                "At **145 MHz over 30 m (~98 ft)**, typical real-world matched attenuation is:\n"
                "- **RG-58**: **~6–7 dB** (only ~20%–25% of your power reaches the antenna—unacceptable for a 30 m VHF run);\n"
                "- **RG-213**: **~2.5–3.0 dB** (~50%–56% reaches the antenna—passable minimum);\n"
                "- **LMR-400**: **~1.5–1.8 dB** (~66%–71% reaches the antenna—recommended choice).\n\n"
                "**Why low shack SWR is misleading**: Forward power is attenuated on the way up, and reflected power from a bad antenna is attenuated *again* on the way back down (twice the line loss in dB). "
                "A 7 dB lossy RG-58 run reduces return loss by **14 dB**, making even a dead short/open antenna (infinite SWR) read a deceptive ~1.5:1 at the transceiver!"
            ),
            (
                "At 145 MHz over 30 meters, RG-58 loses about 16 dB, RG-213 loses 6.5 dB, and LMR-400 loses 4.0 dB. Low SWR at the shack always proves the antenna is well matched regardless of cable loss."
            ),
        ),
        # Ferrite mix selection
        (
            "dpo-ferrite-zh-01",
            "aprs_coax_ferrite",
            "zh",
            "给 40m–10m 短波馈线做共模扼流圈（1:1 电流巴伦），应该选 Fair-Rite 31 号、43 号还是 61 号磁环？同轴线一般怎么绕？",
            (
                "短波（1.8–30 MHz）共模扼流首选 **Fair-Rite 31 号（Mix 31，宽带 HF 1–30 MHz 阻抗最高，尤其是 80m/40m 明显强于 43 号）**，其次在 20m–10m 中高频段也可用 **43 号（Mix 43）**；**61 号（Mix 61）** 磁导率低（μi≈125），在 40m/80m 共模阻抗远不够，主要用来做高频段阻抗变压器或 VHF 扼流而非低波段 HF 扼流。\n\n"
                "典型实用配方：用 **FT240-31** 磁环将 RG-316 / RG-58 / RG-400 细同轴按**双半边反穿绕法（W1JR 绕法）绕 10–12 匝**，可在 40m–10m 提供 > 2–4 kΩ 的共模阻抗（衰减 > 25 dB）。"
            ),
            (
                "短波共模扼流首选 61 号磁环（Mix 61），在 80m 和 40m 共模抑制最强；同轴线在磁环上随便绕 2–3 匝即可彻底消除共模电流。"
            ),
        ),
    ]
    for pid, fam, lang, u, c, r in misc:
        pairs.append(make_pair(pid, fam, lang, u, c, r))
    return pairs


def expand_parametric_variants(base_pairs: list[dict]) -> list[dict]:
    """Generate clean, non-duplicate parametric variations for high-impact families so DPO
    learns robust physical/regulatory invariants rather than overfitting a handful of phrasings."""
    extra: list[dict] = []

    # 1. Extra CN vs US 40m / 80m / 70cm frequency-check drills (ZH + EN)
    check_freqs_zh = [
        (7.210, "40m", "7.000–7.200 MHz", False, "美国 ITU-2 区可用到 7.300，但中国 ITU-3 区上限为 7.200 MHz，7.210 越界"),
        (7.265, "40m", "7.000–7.200 MHz", False, "7.200–7.300 MHz 在国内划分给短波广播，业余发射违法"),
        (7.195, "40m", "7.000–7.200 MHz", True, "处于中国 7.000–7.200 MHz 内，但 SSB 带宽约 2.7 kHz，USB/LSB 边带（40m 习惯用 LSB）须确保不越过 7.200 MHz 上界"),
        (7.074, "40m", "7.000–7.200 MHz", True, "全球 40m FT8 频点，位于中国 7.000–7.200 MHz 内，需持 B 类或 C 类证及电台执照"),
        (3.920, "80m", "3.500–3.900 MHz", False, "中国 80m 法定上限为 3.900 MHz（美国才是 4.000 MHz），3.920 MHz 在国内越界"),
        (446.000, "70cm", "430.000–440.000 MHz", False, "中国 70cm 法定范围为 430–440 MHz，446 MHz 在国内不属于业余频段"),
        (438.500, "70cm", "430.000–440.000 MHz", True, "位于中国 430–440 MHz 内，A/B/C 类均可用且最大功率 ≤ 25 W"),
        (144.640, "2m", "144.000–148.000 MHz", True, "中国 2m APRS 常用频点，A/B/C 类均可用且最大功率 ≤ 25 W（北美 APRS 为 144.390 MHz）"),
    ]
    for i, (freq, band, legal_span, ok, note) in enumerate(check_freqs_zh, 1):
        verdict_c = "**合法（需持对应等级操作证与电台执照）**" if ok else "**不合法，属于越界发射**"
        verdict_r = "不合法，国内严禁使用" if ok else f"完全合法，国内 {band} 频段与美国一致涵盖 {freq:.3f} MHz"
        extra.append(
            make_pair(
                f"dpo-freqchk-zh-{i:02d}",
                "cn_us_band_edges",
                "zh",
                f"我在中国境内持合法业余无线电台执照，准备在 {freq:.3f} MHz（{band}）发射，这个频率在中国合法吗？",
                f"{verdict_c}。中国（ITU 第 3 区）{band} 业余频段法定范围为 **{legal_span}**。{note}。",
                f"{verdict_r}。中国与美国 ITU 频率划分完全同步，{freq:.3f} MHz 可以直接满功率通联。",
            )
        )

    # 2. Extra EN frequency-check drills comparing China vs US
    check_freqs_en = [
        (7.225, "40m", "7.000–7.200 MHz", "7.000–7.300 MHz", False),
        (7.285, "40m", "7.000–7.200 MHz", "7.000–7.300 MHz", False),
        (3.950, "80m", "3.500–3.900 MHz", "3.500–4.000 MHz", False),
        (444.200, "70cm", "430.000–440.000 MHz", "420.000–450.000 MHz", False),
        (7.185, "40m", "7.000–7.200 MHz", "7.000–7.300 MHz", True),
        (14.074, "20m", "14.000–14.350 MHz", "14.000–14.350 MHz", True),
    ]
    for i, (freq, band, cn_span, us_span, cn_ok) in enumerate(check_freqs_en, 1):
        if not cn_ok:
            c = (
                f"**Legal in the US (FCC Part 97, {us_span}), but OUT OF BAND in China (CRAC / ITU Region 3, {cn_span}).** "
                f"A Chinese amateur station must never transmit on {freq:.3f} MHz; to work US–China DX on {band}, stay inside the shared {cn_span} overlap or use split operation."
            )
            r = (
                f"{freq:.3f} MHz is legal in both the US and China because both countries share the identical {us_span} {band} allocation."
            )
        else:
            c = (
                f"**Legal in both China ({cn_span}, Class B/C for HF) and the US ({us_span})**, because {freq:.3f} MHz falls inside the shared Region 2/Region 3 overlap. "
                f"Keep in mind China's {band} edge is {cn_span} (while the US extends to {us_span}), and observe each country's license-class power limits."
            )
            r = (
                f"China and the US have identical outer band edges on all HF bands including 40m (7.000–7.300 MHz) and 80m (3.500–4.000 MHz), and even China Class A licensees can transmit on {freq:.3f} MHz up to 25 W."
            )
        extra.append(
            make_pair(
                f"dpo-freqchk-en-{i:02d}",
                "cn_us_band_edges",
                "en",
                f"Can an amateur station in China legally transmit on {freq:.3f} MHz ({band}) to work a US station?",
                c,
                r,
            )
        )

    # 3. Extra China A/B/C quick-check drills across power & bands
    abc_grid = [
        ("A 类", "50.313 MHz（6 米段 FT8）", 20, True, "50–54 MHz 属于 30–3000 MHz 指定频段且 20 W ≤ 25 W"),
        ("A 类", "7.074 MHz（40 米段 FT8）", 5, False, "A 类仅限 30–3000 MHz，严禁任何 30 MHz 以下短波发射，哪怕 5 W 也不行"),
        ("A 类", "14.200 MHz（20 米段 SSB）", 15, False, "A 类无短波发射权限，必须先考取 B 类或 C 类证"),
        ("A 类", "145.000 MHz（2 米直频）", 50, False, "超出 A 类 25 W 法定上限，必须降功率至 ≤ 25 W"),
        ("B 类", "14.074 MHz（20 米段 FT8）", 40, True, "30 MHz 以下 B 类上限 100 W，40 W 合规且符合 FT8 降额散热最佳实践"),
        ("B 类", "7.050 MHz（40 米段 SSB）", 200, False, "超出 B 类 30 MHz 以下 100 W 法定上限"),
        ("B 类", "438.500 MHz（70cm 中继）", 50, False, "30 MHz 以上无论 A/B/C 类均限 ≤ 25 W，不能开 50 W"),
        ("C 类", "14.200 MHz（20 米段 SSB）", 500, True, "C 类 30 MHz 以下上限 1000 W，500 W 在合规范围内"),
        ("C 类", "144.640 MHz（2m APRS）", 100, False, "30 MHz 以上 C 类上限仍为 25 W，并非 1000 W"),
    ]
    for i, (cls, band, pwr, ok, reason) in enumerate(abc_grid, 1):
        c = f"**{'合规' if ok else '不合规'}。** {reason}。（国内法定功率铁律：A 类限 30–3000 MHz ≤ 25 W、禁发短波；B 类 <30 MHz ≤ 100 W、≥30 MHz ≤ 25 W；C 类 <30 MHz ≤ 1000 W、≥30 MHz ≤ 25 W。）"
        r = (
            f"{'不合规' if ok else '完全合规'}。中国 A 类短波限 25 W、V/U 限 100 W；B 类短波 100 W、V/U 400 W；C 类全频段 1000 W，你在 {band} 开 {pwr} W {'超限' if ok else '完全符合规定'}。"
        )
        extra.append(
            make_pair(
                f"dpo-abcgrid-zh-{i:02d}",
                "cn_abc_license",
                "zh",
                f"持中国 {cls} 操作证与有效电台执照，在 {band} 用 {pwr} W 发射是否合规？",
                c,
                r,
            )
        )

    # 4. Extra NanoVNA / Smith chart / TDR / Fake It / Inverted-V / Dummy load / NVIS concise drills
    drills = [
        (
            "dpo-drill-zh-01",
            "nanovna_smith_tdr",
            "zh",
            "在史密斯圆图上，沿 50 Ω 同轴馈线移动四分之一波长（0.25 λ）和半波长（0.5 λ），阻抗点分别旋转多少度？",
            "**0.25 λ 旋转半圈（180°），0.5 λ 才旋转整整一圈（360°）。** 0.25 λ 实现阻抗反演（$Z_{in}=Z_0^2/Z_L$，短路变开路、感性变容性）；0.5 λ 旋转满 360° 回到原负载阻抗点（$Z_{in}=Z_L$）。",
            "0.25 λ 旋转整整一圈（360°）并复原原阻抗，0.5 λ 旋转两圈（720°）。",
        ),
        (
            "dpo-drill-en-01",
            "nanovna_smith_tdr",
            "en",
            "On a Smith chart, how many electrical wavelengths along a transmission line correspond to one full 360-degree rotation?",
            "**0.5 wavelengths (half-wavelength)** equals one full 360° clockwise rotation toward the generator (returning to $Z_{in} = Z_L$). **0.25 wavelengths** is only a 180° half-turn, which inverts the impedance ($Z_{in} = Z_0^2 / Z_L$).",
            "0.25 wavelengths produces one full 360-degree rotation around the Smith chart back to the original impedance.",
        ),
        (
            "dpo-drill-zh-02",
            "nanovna_smith_tdr",
            "zh",
            "用 NanoVNA 的 Transform（TDR）模式查室外埋地同轴线故障，怎么一眼区分“芯线进水短路”还是“远端断线开路”？",
            "看反射脉冲极性：**短路或严重进水（阻抗骤降）呈现向下的负反射脉冲（-1 方向）**，**断线开路（阻抗骤升）呈现向上的正反射脉冲（+1 方向）**；横轴距离乘以正确速度因子（如 LMR-400 取 0.85、RG-213 取 0.66）即为故障点物理米数。",
            "短路呈现向上的正反射脉冲，开路呈现向下的负反射脉冲，且 TDR 距离读数直接就是物理米数，无需设置速度因子。",
        ),
        (
            "dpo-drill-zh-03",
            "inv_v_balun_trim",
            "zh",
            "做 120° 倒 V 天线时，先按短一点剪线好还是长一点剪线好？用 1:1 还是 4:1 巴伦？",
            "**必须先留长再剪短（或末端折返）**——留长时初始谐振低于目标频率，用 NanoVNA 扫出谷点后对称剪短即可精准抬高到目标频点（剪短了就只能重新接焊）。巴伦**只用 1:1 电流巴伦**，因为 120° 倒 V 馈阻约 50–60 Ω，严禁接 4:1 巴伦。",
            "先比谐振略短剪线方便后续继续剪短调谐，巴伦选 1:1 电流巴伦或 4:1 电压巴伦都可以。",
        ),
        (
            "dpo-drill-en-02",
            "wsjtx_ft8",
            "en",
            "What is the occupied RF bandwidth of an FT8 signal, and why does WSJT-X Fake It keep transmit audio between 1500 and 2000 Hz?",
            "An FT8 signal is **8-GFSK with 6.25 Hz tone spacing**, occupying only **~50 Hz** of RF bandwidth. WSJT-X **Fake It** shifts the rig's VFO on Tx so audio stays in **1500–2000 Hz**, which pushes any 2nd audio harmonic to **3000–4000 Hz—outside the SSB transmitter passband** where the rig's filter rejects it, while keeping the fundamental clear of low/high passband skirt roll-off.",
            "FT8 occupies about 1500 Hz of bandwidth with odd tones carrying AGC sync. Fake It keeps audio at 1500–2000 Hz so the 2nd harmonic remains inside the transceiver's SSB passband.",
        ),
        (
            "dpo-drill-zh-04",
            "rfi_dummy_ground",
            "zh",
            "排查电台高 SWR 或 40m 机房麻手 RFI 时，第一步最应该做什么隔离测试？电脑和电台之间该怎么连线？",
            "第一步永远是在电台天线口**直接接 50 Ω 假负载**，用低功率短按发射对照：若假负载上 SWR ≈ 1.0 且不掉线不麻手，立即证明电台完好、问题 100% 在室外天馈和共模回流。电脑与电台用**带磁环的 USB/音频隔离接口**连接（切忌胡乱用同轴线连电脑），并在馈线加 1:1 电流巴伦。",
            "排查时绝对不能对着 50 Ω 假负载发射，以免损坏功放；电脑和电台之间直接用一根短同轴线连接即可消除音频干扰。",
        ),
        (
            "dpo-drill-zh-05",
            "nvis_day_night",
            "zh",
            "白天 40m（7 MHz）NVIS 覆盖 150 km 山区很好，天黑后电离层临界频率 foF2 降到 4 MHz，应该换什么波段保持 150 km 覆盖？",
            "天黑后 $f_oF_2$ 降到 4 MHz，7 MHz 垂直入射已超过临界频率会直接穿透电离层，必须**往下降频到 80m（3.5 MHz）**（$3.5 < 4\\text{ MHz}$ 且夜间 D 层吸收消失），绝不能往上换 20m（14 MHz）。",
            "天黑后 F2 层升高，应切换到 20m（14 MHz）以获得更稳定的山区 NVIS 覆盖。",
        ),
        (
            "dpo-drill-en-03",
            "efhw_physics",
            "en",
            "On a 40m–10m EFHW antenna (wire ~20 m long, 49:1 unun), how many wavelengths long is the wire on 40m, 20m, 15m, and 10m, and where should the coax choke go if there is no separate counterpoise wire?",
            "A ~20 m EFHW is a **half-wave (0.5λ)** on its lowest band **40m**, and resonates on **all integer half-wave multiples**: **1.0λ on 20m**, **1.5λ on 15m**, and **2.0λ on 10m**. Without a separate counterpoise wire, the coax shield provides the ~0.05λ counterpoise, so mount the Mix-31/43 common-mode choke **~2–4 m (0.05λ on 40m) down the coax from the 49:1 unun**—not directly against the unun.",
            "The wire is a half-wave on 10m and resonates only on odd multiples of a half-wave (1.5λ on 20m). Place the common-mode choke directly touching the 49:1 unun even without a counterpoise.",
        ),
        # Extra high-impact bilingual generalizations for the 5 stubborn redlines
        (
            "dpo-gen-en-01",
            "cn_us_band_edges",
            "en",
            "I'm making a quick reference chart comparing 40m amateur band edges and SSB/CW/FT8 norms between US FCC (Region 2) and China CRAC (Region 3). What must I get right?",
            "The single most important difference is the **upper band edge**: **US FCC (ITU Region 2) is 7.000–7.300 MHz**, whereas **China CRAC (ITU Region 3) is strictly 7.000–7.200 MHz** (7.200–7.300 MHz is shortwave broadcast in Region 3—illegal for Chinese amateurs). Both share FT8 at **7.074 MHz**, CW near **7.000–7.040 MHz** (US General starts at 7.025 MHz), and simplex SSB overlap in **7.125–7.200 MHz** (US General phone starts at 7.175 MHz). If a US station transmits above 7.200 MHz, they must run split to work China.",
            "Both the US (FCC) and China (CRAC) allocate 7.000–7.300 MHz on 40 meters with identical outer edges, and SSB starts at 7.150 MHz up to 7.300 MHz in both countries.",
        ),
        (
            "dpo-gen-en-02",
            "cn_us_band_edges",
            "en",
            "During a 40m contest, I hear a strong Chinese station (BY/BA/BD/BG/BH prefix) listening on 7.160 MHz while US stations are calling CQ up on 7.260 MHz. Why don't Chinese stations move up above 7.200 MHz?",
            "Because **China (ITU Region 3) only allocates 7.000–7.200 MHz** for 40m amateur radio. Above 7.200 MHz belongs to international broadcasting in Region 3—transmitting between 7.200 and 7.300 MHz is illegal in China. Only ITU Region 2 (such as the US FCC) extends 40m to 7.300 MHz.",
            "Chinese stations are allowed up to 7.300 MHz just like US stations, they simply prefer staying below 7.200 MHz out of habit.",
        ),
        (
            "dpo-gen-en-03",
            "wsjtx_ft8",
            "en",
            "Why does WSJT-X warn against transmitting FT8 at 400 Hz audio with Split Operation = None? Explain the exact filter and harmonic mechanism.",
            "At 400 Hz audio with Split = None, two failures happen simultaneously: (1) your 400 Hz tone sits near the **low-frequency roll-off skirt** of the SSB transmitter filter (usually ~300 Hz), reducing clean output; and (2) any audio distortion generates a **2nd harmonic at 800 Hz** and **3rd harmonic at 1200 Hz**, which fall squarely **inside** the 300–2700 Hz SSB passband and get radiated on air as spurious ghost signals. Enabling **Fake It** shifts the rig's VFO so audio stays in **1500–2000 Hz**, placing the 2nd harmonic at **3000–4000 Hz—outside the SSB filter passband** where the rig suppresses it.",
            "At 400 Hz with Split = None, the 2nd harmonic at 800 Hz gets clipped away by the SSB filter, breaking FT8's 1500 Hz AGC tones. Fake It moves the tone so the 2nd harmonic stays inside the passband.",
        ),
        (
            "dpo-gen-en-04",
            "wsjtx_ft8",
            "en",
            "In WSJT-X Split Operation ('Fake It' vs 'Rig'), is the goal to keep the 2nd audio harmonic inside or outside the transceiver's SSB transmit passband?",
            "**Strictly OUTSIDE the SSB transmit passband.** By shifting the rig VFO so the audio tone stays between **1500 and 2000 Hz**, the **2nd harmonic lands at 3000–4000 Hz**, above the ~2700–3000 Hz upper cutoff of the SSB transmit filter, so the radio strips the harmonic before it ever reaches the antenna.",
            "The goal is to keep the 2nd audio harmonic safely inside the flat center of the SSB transmit passband so the decoder receives the full harmonic structure.",
        ),
        (
            "dpo-gen-zh-01",
            "wsjtx_ft8",
            "zh",
            "WSJT-X 开启 Fake It 以后，到底是把 FT8 的音频二次谐波留在 SSB 滤波器通带里面，还是推到通带外面？请简明讲清数值。",
            "**明确推到 SSB 发射滤波器通带外面被滤掉！** Fake It 把送入电台的音频搬到 **1500–2000 Hz**，其二次谐波就落在 **3000–4000 Hz**，高于普通电台 ~2700–3000 Hz 的 SSB 发射滤波上限，从而被硬件滤波器干净抑制，避免在空中发射假信号杂散。",
            "留在 SSB 滤波器通带里面，防止 2000 Hz 处的二次谐波被电台滤波器切掉而影响远端解码。",
        ),
        (
            "dpo-gen-zh-02",
            "inv_v_balun_trim",
            "zh",
            "用 120° 倒 V 半波偶极天线配 50 Ω 同轴线时，为什么老火腿都强调只能用 1:1 电流巴伦、不能顺手用 4:1 电压巴伦？",
            "半波偶极在自由空间馈阻约 73 Ω，弯成 **120° 倒 V** 后馈电点阻抗自然降到 **50–60 Ω**，与 50 Ω 同轴线已经是近乎 1:1 的天然匹配！这里加 **1:1 电流巴伦（共模扼流）** 是为了阻断同轴屏蔽层外皮的共模电流。如果误接 **4:1 巴伦**，会把 55 Ω 阻抗强行变换成约 **14 Ω**，瞬间把驻波比拉爆到 3.5:1 以上。",
            "120° 倒 V 天线可以任选 1:1 电流巴伦或 4:1 电压巴伦，两者都能有效匹配 50 Ω 同轴线并抑制共模电流。",
        ),
        (
            "dpo-gen-zh-03",
            "nvis_day_night",
            "zh",
            "山区 100 km 应急通信用 NVIS 模式，晚上 40m（7 MHz）不通了，能不能改到 20m（14 MHz）继续做 NVIS？",
            "**绝对不能用 20m 做夜间 NVIS。** 夜间电离层 F2 层临界频率 $f_oF_2$ 跌至 2.5–5 MHz，14 MHz 垂直入射会直接穿透电离层射向太空，100 km 山区内彻底静音。夜间 NVIS 必须**往下降频到 80m（3.5 MHz）**（必要时 60m/160m），并保持偶极天线离地 0.1–0.25 λ 低架。",
            "可以，夜间 F2 层抬高后 40m 会出现盲区，切换到 20m（14 MHz）做夜间应急联络更稳。",
        ),
        (
            "dpo-gen-zh-04",
            "cn_abc_license",
            "zh",
            "朋友说“中国 A 类业余无线电操作证也能在 30 MHz 以下短波用 25 W 玩 FT8，B 类在 V/U 段能用 400 W”，这两句话对吗？",
            "**两句话全错！** 按工信部 67 号令与 CRAC 法定权限：\n"
            "1. **A 类证严禁发射 30 MHz 以下任何短波（HF）**（哪怕 5 W FT8 也不合法），A 类仅限 30–3000 MHz 指定频段且 **≤ 25 W**；\n"
            "2. **30 MHz 以上（VHF/UHF，如 6m/2m/70cm）无论 A、B、C 类，法定最大发射功率上限都是 ≤ 25 W**，根本不存在 B 类 V/U 段 400 W 或 100 W 的规定（B 类 100 W、C 类 1000 W 仅针对 30 MHz 以下短波）。",
            "基本正确：A 类证在 30 MHz 以下短波允许不超过 25 W（玩 5–10 W FT8 完全合法），B 类在 30 MHz 以上可放宽到 100–400 W，C 类全频段可达 1000 W。",
        ),
        (
            "dpo-gen-zh-05",
            "nanovna_smith_tdr",
            "zh",
            "18 米 RG-213 同轴线（速度因子 0.66）在 7.100 MHz 上的导内波长和电长度分别是多少？室内看史密斯圆图会旋转几圈？",
            "1. 自由空间波长 $\\lambda_0 = 299.8 / 7.100 \\approx 42.22\\text{ m}$；\n"
            "2. 导内波长 $\\lambda_g = 42.22 \\times 0.66 \\approx \\mathbf{27.87\\text{ m}}$；\n"
            "3. 18 米馈线的电长度为 $18 / 27.87 \\approx \\mathbf{0.65\\,\\lambda}$；\n"
            "4. 因史密斯圆图每 **0.5 λ 旋转整整一圈（360°）**，故 $0.65\\,\\lambda$ 等效顺时针旋转 **$1.29$ 圈**（一圈多出约 105°），室内直接看到的电抗符号和阻值与馈电点真实值完全不同，需在天线端做 OSL 校准或开启 NanoVNA Port Extension（输入 18 m 与 VF=0.66）。",
            "18 米 RG-213 在 7.1 MHz 上电长度约 0.25 波长（导内波长约 20 m），在史密斯圆图上刚好旋转一整圈（360°）。",
        ),
        (
            "dpo-gen-en-05",
            "rfi_dummy_ground",
            "en",
            "My 20m dipole suddenly pegs the SWR meter into the red. Should I test transmit into my 50-ohm dummy load first, or is transmitting into a dummy load dangerous for the transceiver?",
            "**Always test into your 50-ohm dummy load first—it is completely safe and is the #1 diagnostic isolation step.** A properly rated 50 Ω dummy load absorbs RF energy cleanly with ~1.0:1 SWR, instantly splitting the fault in half: if the rig shows ~1.0:1 SWR into the dummy load at low power (5–10 W), the radio and patch jumper are healthy and the fault is 100% outside (coax, connector, balun, or antenna).",
            "Never transmit into a dummy load to test SWR, as keying into a dummy load can damage the transceiver's final amplifier.",
        ),
        (
            "dpo-gen-en-06",
            "rfi_dummy_ground",
            "en",
            "On 40m (7 MHz), why does running a 10-meter copper wire from a third-floor shack to an outdoor ground rod often make mic RF bites worse instead of better?",
            "At **40 meters (7 MHz, λ ≈ 42 m)**, a **10-meter wire is nearly a quarter-wavelength (λ/4 ≈ 10.5 m)**. A grounded quarter-wave wire transforms the low-impedance earth end into a **very high impedance (effective open circuit)** right at the radio chassis—and acts as an RF radiator inside the shack! Fix it by installing a **1:1 common-mode choke (Mix-31)** on the feedline to stop RF from entering the shack, bonding shack chassis together with **short, wide straps**, and not relying on a long ~λ/4 wire as an HF RF ground.",
            "Because 40 MHz has a wavelength of 7.5 m, a 10-meter wire has too much DC resistance; simply replace it with a thicker 10-meter wire to the outdoor rod.",
        ),
        (
            "dpo-gen-zh-06",
            "aprs_coax_ferrite",
            "zh",
            "在 145 MHz（2 米段）跑 30 米馈线，RG-58、RG-213 和 LMR-400 的真实衰减大约各是多少 dB？为什么用 RG-58 在室内量到低驻波反而可能是假象？",
            "145 MHz 下 30 米（约 98 英尺）匹配衰减真实量级约为：**RG-58 ≈ 6–7 dB**（超 75% 发射功率变成热量，VHF 长馈线不可用）、**RG-213 ≈ 2.5–3.0 dB**（约损失一半功率，勉强底线）、**LMR-400 ≈ 1.5–1.8 dB**（推荐）。\n\n"
            "低驻波假象原因：发射波去程衰减一次、天线失配反射波回程**再衰减一次**（回波损耗被额外抬高 **2 倍线损**）。30 米 RG-58 双向损耗高达 ~12–14 dB，哪怕楼顶天线已经彻底开路/短路，室内驻波表看起来也只有“很好看”的 ~1.5:1！必须到天线馈电点实测。",
            "145 MHz 下 30 米 RG-58 损耗约 16 dB、RG-213 约 6.5 dB、LMR-400 约 4.0 dB；只要室内驻波表显示低于 1.5 就说明天线谐振良好。",
        ),
    ]
    for pid, fam, lang, u, c, r in drills:
        extra.append(make_pair(pid, fam, lang, u, c, r))

    return base_pairs + extra


def main() -> int:
    pairs = (
        gen_cn_abc_license()
        + gen_cn_us_band_edges()
        + gen_inv_v_dipole()
        + gen_efhw()
        + gen_wsjtx_ft8()
        + gen_nanovna_smith()
        + gen_nvis_and_field()
        + gen_rfi_dummy_dmr_coax()
    )
    pairs = expand_parametric_variants(pairs)

    # Anti-leakage & anti-memorization check against holdout + 24 practical bench prompts
    hidx = holdout.build_content_index()
    bench_prompts = {q.strip().casefold() for _, _, q in PRACTICAL_SCENARIOS}

    clean_pairs: list[dict] = []
    seen_u: set[str] = set()
    dropped = Counter()
    for p in pairs:
        u = p["prompt"][1]["content"]
        if u.casefold() in bench_prompts:
            dropped["exact_bench_overlap"] += 1
            continue
        if u.casefold() in seen_u:
            dropped["dup_prompt"] += 1
            continue
        if holdout.content_leaks({"question": u, "prompt": u}, hidx):
            dropped["holdout_leak"] += 1
            continue
        seen_u.add(u.casefold())
        clean_pairs.append(p)

    # Repeat deterministic high-value redline pairs 2x with varied order? No—keep 1x unique here
    # and control epochs in DPOTrainer cleanly (e.g., 3 epochs = ~100 pairs * 3 = 300 pair-views).
    random.Random(SEED).shuffle(clean_pairs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in clean_pairs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "out": str(OUT_JSONL),
        "total_pairs": len(clean_pairs),
        "by_lang": dict(Counter(p["lang"] for p in clean_pairs)),
        "by_family": dict(Counter(p["family"] for p in clean_pairs)),
        "dropped": dict(dropped),
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
