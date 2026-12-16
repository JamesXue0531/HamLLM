#!/usr/bin/env python3
"""Deterministic amateur-radio propagation & space-weather physics seed generator.

Zero LLM/API calls. Every numeric answer is computed from closed-form radio
physics (spherical great-circle / Maidenhead geometry, ionospheric secant law
& NVIS geometry, NOAA R/G space-weather rules, VHF/UHF/SHF link budgets &
4/3-Earth radio horizon, LEO satellite Doppler & EME lunar path loss).

Outputs:
- data/seeds/propagation_v1.jsonl (300 bilingual zh/en verifiable seeds by default)
- data/seeds/propagation_v1_manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT, si_freq, write_jsonl  # noqa: E402

C_MPS = 299_792_458.0
R_EARTH_KM = 6371.0
CIRCUMFERENCE_KM = 2.0 * math.pi * R_EARTH_KM
SEED_DEFAULT = 20261120

SEEDS_OUT = DATA / "seeds" / "propagation_v1.jsonl"
MANIFEST_OUT = DATA / "seeds" / "propagation_v1_manifest.json"
SOURCE_LABEL = "HamLLM deterministic radio-propagation physics engine v1 (Python closed-form)"
LICENSE_LABEL = "Original programmatic physics synthesis (CC0 / project-owned)"

# Realistic amateur QTH anchors (city_zh, city_en, callsign_hint, 6-char Maidenhead grid)
QTH_CATALOG = [
    ("北京", "Beijing", "BY1PK", "OM89ex"),
    ("上海", "Shanghai", "BY4AA", "PM01rf"),
    ("广州", "Guangzhou", "BY7KP", "OL63pd"),
    ("成都", "Chengdu", "BY8AC", "OM20ap"),
    ("哈尔滨", "Harbin", "BY2HIT", "PN35hr"),
    ("乌鲁木齐", "Urumqi", "BY0AA", "NN33ts"),
    ("拉萨", "Lhasa", "BY0AB", "NL59nq"),
    ("东京", "Tokyo", "JA1YVT", "PM95vq"),
    ("悉尼", "Sydney", "VK2WI", "QF56od"),
    ("新加坡", "Singapore", "9V1YC", "OJ11vg"),
    ("伦敦", "London", "G3PQA", "IO91wm"),
    ("柏林", "Berlin", "DL0DX", "JO62qm"),
    ("纽约", "New York", "W2NSD", "FN20xr"),
    ("洛杉矶", "Los Angeles", "W6TRW", "DM04wb"),
    ("安克雷奇", "Anchorage", "KL7AA", "BP51ip"),
    ("巴西利亚", "Brasilia", "PY1AA", "GH64cb"),
]


# ---------------------------------------------------------------------------
# Exact radio-propagation physics kernels (reusable by verifiers / GRPO)
# ---------------------------------------------------------------------------

def maidenhead_to_latlon(grid: str) -> tuple[float, float]:
    """Decode a 4- or 6-character Maidenhead locator to center (lat_deg, lon_deg)."""
    g = grid.strip()
    if len(g) not in (4, 6):
        raise ValueError(f"Expected 4 or 6 char Maidenhead grid, got {grid!r}")
    f_lon = ord(g[0].upper()) - ord("A")
    f_lat = ord(g[1].upper()) - ord("A")
    s_lon = int(g[2])
    s_lat = int(g[3])
    if not (0 <= f_lon < 18 and 0 <= f_lat < 18 and 0 <= s_lon < 10 and 0 <= s_lat < 10):
        raise ValueError(f"Out-of-range Maidenhead grid: {grid!r}")
    lon = -180.0 + f_lon * 20.0 + s_lon * 2.0
    lat = -90.0 + f_lat * 10.0 + s_lat * 1.0
    if len(g) == 6:
        sub_lon = ord(g[4].lower()) - ord("a")
        sub_lat = ord(g[5].lower()) - ord("a")
        if not (0 <= sub_lon < 24 and 0 <= sub_lat < 24):
            raise ValueError(f"Out-of-range Maidenhead subsquare: {grid!r}")
        lon += (sub_lon + 0.5) * (2.0 / 24.0)
        lat += (sub_lat + 0.5) * (1.0 / 24.0)
    else:
        lon += 1.0
        lat += 0.5
    return lat, lon


def great_circle(lat1_d: float, lon1_d: float, lat2_d: float, lon2_d: float) -> dict[str, float]:
    """Return exact short-path & long-path distance (km) and initial azimuth (deg)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1_d, lon1_d, lat2_d, lon2_d))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    dist_km = R_EARTH_KM * c
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    az_sp = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    az_lp = (az_sp + 180.0) % 360.0
    return {
        "distance_km": dist_km,
        "long_path_km": CIRCUMFERENCE_KM - dist_km,
        "azimuth_deg": az_sp,
        "long_path_azimuth_deg": az_lp,
    }


def iono_secant_hop(fof2_mhz: float, virtual_h_km: float, elev_deg: float) -> dict[str, float]:
    """Spherical-Earth single-hop F2 geometry + secant-law MUF and FOT."""
    el = math.radians(elev_deg)
    # Snell / spherical geometry: sin(theta_i) = (R / (R + h)) * cos(el)
    sin_i = (R_EARTH_KM / (R_EARTH_KM + virtual_h_km)) * math.cos(el)
    sin_i = min(max(sin_i, 0.0), 0.999999)
    theta_i = math.asin(sin_i)
    cos_i = math.cos(theta_i)
    muf_mhz = fof2_mhz / cos_i
    fot_mhz = 0.85 * muf_mhz
    # Central half-angle beta = (pi/2 - el) - theta_i; ground hop distance = 2 * R * beta
    beta = max(0.0, (math.pi / 2.0 - el) - theta_i)
    hop_km = 2.0 * R_EARTH_KM * beta
    return {
        "incidence_deg": math.degrees(theta_i),
        "muf_mhz": muf_mhz,
        "fot_mhz": fot_mhz,
        "hop_km": hop_km,
        "is_nvis": float(elev_deg >= 75.0),
    }


def plasma_critical_freq_mhz(n_max_m3: float) -> float:
    """Critical frequency f_c (MHz) = 8.98e-6 * sqrt(N_max [m^-3])."""
    return 8.98e-6 * math.sqrt(n_max_m3)


def fspl_db(freq_mhz: float, dist_km: float) -> float:
    """Free-space path loss in dB: 32.4478 + 20*log10(f_MHz) + 20*log10(d_km)."""
    return 32.4478 + 20.0 * math.log10(freq_mhz) + 20.0 * math.log10(dist_km)


def radio_horizon_km(h1_m: float, h2_m: float) -> float:
    """4/3-Earth VHF/UHF radio horizon distance in km: 4.12 * (sqrt(h1) + sqrt(h2))."""
    return 4.12 * (math.sqrt(h1_m) + math.sqrt(h2_m))


def thermal_noise_floor_dbm(bw_hz: float, nf_db: float) -> float:
    """Receiver noise floor in dBm: -173.98 + 10*log10(B_Hz) + NF_dB."""
    return -173.98 + 10.0 * math.log10(bw_hz) + nf_db


def doppler_shift_hz(freq_hz: float, radial_vel_mps: float) -> float:
    """Classical radio Doppler shift (positive = approaching, negative = receding)."""
    return freq_hz * (radial_vel_mps / C_MPS)


def eme_path_loss_db(freq_mhz: float, earth_moon_km: float) -> float:
    """Empirical standard amateur EME total path loss (dB) referenced to 144 MHz at 384,400 km (~252.3 dB)."""
    # Scaled precisely by 20*log10(f/144) + 40*log10(d/384400) for radar-equation two-way lunar reflection.
    return 252.3 + 20.0 * math.log10(freq_mhz / 144.0) + 40.0 * math.log10(earth_moon_km / 384_400.0)


def noaa_scales(kp: int, flare_class: str) -> tuple[int, int]:
    """Map Kp (0..9) -> NOAA G-scale (0..5) and flare_class ('None','M1','M5','X1','X5','X10','X20') -> R-scale (0..5)."""
    g_scale = max(0, min(5, kp - 4))
    r_map = {"None": 0, "C5": 0, "M1": 1, "M5": 2, "X1": 3, "X2": 3, "X5": 3, "X10": 4, "X20": 5}
    return g_scale, r_map.get(flare_class, 0)


# ---------------------------------------------------------------------------
# Seed builders (5 families × 60 = 300 seeds; 50% zh, 50% en)
# ---------------------------------------------------------------------------

def _make_seed(
    seed_id: str,
    lang: str,
    prop_kind: str,
    source_text: str,
    gold_answer: str,
    gold_values: dict,
    reference_explanation: str,
    notes: str,
) -> dict:
    return {
        "id": seed_id,
        "source": SOURCE_LABEL,
        "license": LICENSE_LABEL,
        "lang": lang,
        "type": "propagation",
        "category": "propagation",
        "pool": f"prop-{prop_kind}",
        "prop_kind": prop_kind,
        "source_id": seed_id,
        "source_text": source_text,
        "gold_answer": gold_answer,
        "gold_values": gold_values,
        "reference_explanation": reference_explanation,
        "netlist": None,
        "circuit_kind": None,
        "notes": notes,
    }


def build_maidenhead_seeds(rng: random.Random, n: int = 60) -> list[dict]:
    pairs = [
        (QTH_CATALOG[i], QTH_CATALOG[j])
        for i in range(len(QTH_CATALOG))
        for j in range(len(QTH_CATALOG))
        if i != j
    ]
    rng.shuffle(pairs)
    out: list[dict] = []
    for idx, (a, b) in enumerate(pairs[:n], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        lat1, lon1 = maidenhead_to_latlon(a[3])
        lat2, lon2 = maidenhead_to_latlon(b[3])
        gc = great_circle(lat1, lon1, lat2, lon2)
        sid = f"prop-gc-{idx:03d}"
        if lang == "zh":
            src = (
                f"电台 {a[2]}（{a[0]}，梅登黑德网格 {a[3]}，中心经纬度 {lat1:.2f}°, {lon1:.2f}°）"
                f"拟与 {b[2]}（{b[0]}，网格 {b[3]}，中心经纬度 {lat2:.2f}°, {lon2:.2f}°）通联。"
                f"求短路径大圆距离、长路径距离、短路径天线指向方位角及长路径方位角（取地球半径 R=6371 km）。"
            )
            gold = (
                f"短路径距离约 {gc['distance_km']:.0f} km，短路径方位角约 {gc['azimuth_deg']:.1f}°；"
                f"长路径距离约 {gc['long_path_km']:.0f} km，长路径方位角约 {gc['long_path_azimuth_deg']:.1f}°。"
            )
            expl = (
                f"1. 网格解码：{a[3]} 中心约 ({lat1:.2f}°, {lon1:.2f}°)，{b[3]} 中心约 ({lat2:.2f}°, {lon2:.2f}°)。\n"
                f"2. 球面半正矢公式（Haversine，R=6371 km）得短路径大圆距离 d_SP = {gc['distance_km']:.1f} km。\n"
                f"3. 地球大圆周长约 2πR ≈ 40030 km，故长路径距离 d_LP = 40030 - {gc['distance_km']:.1f} ≈ {gc['long_path_km']:.1f} km。\n"
                f"4. 初始大圆方位角 θ_SP = {gc['azimuth_deg']:.1f}°，长路径指向 θ_LP = (θ_SP + 180°) mod 360° = {gc['long_path_azimuth_deg']:.1f}°。"
            )
        else:
            src = (
                f"Station {a[2]} ({a[1]}, Maidenhead grid {a[3]}, center {lat1:.2f}°, {lon1:.2f}°) "
                f"plans a DX contact with {b[2]} ({b[1]}, grid {b[3]}, center {lat2:.2f}°, {lon2:.2f}°). "
                f"Compute short-path great-circle distance, long-path distance, short-path initial azimuth, "
                f"and long-path azimuth using R_Earth = 6371 km."
            )
            gold = (
                f"Short path: {gc['distance_km']:.0f} km at {gc['azimuth_deg']:.1f}°; "
                f"long path: {gc['long_path_km']:.0f} km at {gc['long_path_azimuth_deg']:.1f}°."
            )
            expl = (
                f"1. Grid decode: {a[3]} -> ({lat1:.2f}°, {lon1:.2f}°), {b[3]} -> ({lat2:.2f}°, {lon2:.2f}°).\n"
                f"2. Haversine formula with R = 6371 km yields short-path distance d_SP = {gc['distance_km']:.1f} km.\n"
                f"3. Long-path distance d_LP = 2πR - d_SP = 40030 - {gc['distance_km']:.1f} ≈ {gc['long_path_km']:.1f} km.\n"
                f"4. Short-path initial bearing θ_SP = {gc['azimuth_deg']:.1f}°; long-path bearing θ_LP = (θ_SP + 180°) mod 360° = {gc['long_path_azimuth_deg']:.1f}°."
            )
        gv = {
            "lat1_deg": round(lat1, 4), "lon1_deg": round(lon1, 4),
            "lat2_deg": round(lat2, 4), "lon2_deg": round(lon2, 4),
            "distance_km": round(gc["distance_km"], 2),
            "long_path_km": round(gc["long_path_km"], 2),
            "azimuth_deg": round(gc["azimuth_deg"], 2),
            "long_path_azimuth_deg": round(gc["long_path_azimuth_deg"], 2),
        }
        out.append(_make_seed(sid, lang, "great_circle", src, gold, gv, expl, f"from={a[3]}; to={b[3]}"))
    return out


def build_ionosphere_seeds(rng: random.Random, n: int = 60) -> list[dict]:
    out: list[dict] = []
    fof2_pool = [3.2, 4.0, 4.8, 5.5, 6.2, 7.0, 8.1, 9.4, 10.8, 12.0]
    h_pool = [250.0, 280.0, 300.0, 320.0, 350.0]
    # Include both low-angle DX elevations (6°..30°) and NVIS high-angle elevations (75°..85°)
    elev_pool = [6.0, 10.0, 14.0, 18.0, 24.0, 30.0, 76.0, 80.0, 84.0]
    combos = [(f, h, e) for f in fof2_pool for h in h_pool for e in elev_pool]
    rng.shuffle(combos)
    for idx, (fof2, h_km, elev) in enumerate(combos[:n], start=1):
        lang = "zh" if idx % 2 == 1 else "en"
        res = iono_secant_hop(fof2, h_km, elev)
        n_max = (fof2 / 8.98e-6) ** 2
        is_nvis = elev >= 75.0
        sid = f"prop-iono-{idx:03d}"
        if lang == "zh":
            mode_note = "属于 NVIS 近垂直入射天波（可消除 0–400 km 越距盲区）" if is_nvis else "属于低仰角斜入射天波（远距单跳/多跳 DX）"
            src = (
                f"某时刻电离层 F2 层临界频率 foF2 = {fof2:.1f} MHz（对应峰值电子密度 N_max ≈ {n_max:.2e} m^-3），"
                f"虚高 h' = {h_km:.0f} km，天线辐射仰角 α = {elev:.0f}°。"
                f"按球面地球电离层几何与割线定律（FOT = 0.85 × MUF），计算入射角 θ_i、最高可用频率 MUF、"
                f"最佳工作频率 FOT、单跳地面跨距，并判断是否属于 NVIS 模式。"
            )
            gold = (
                f"入射角 θ_i ≈ {res['incidence_deg']:.1f}°，MUF ≈ {res['muf_mhz']:.2f} MHz，"
                f"FOT ≈ {res['fot_mhz']:.2f} MHz，单跳跨距约 {res['hop_km']:.0f} km；{mode_note}。"
            )
            expl = (
                f"1. 球面入射角：sin(θ_i) = [R/(R+h')]·cos(α) = (6371/{6371+h_km:.0f})·cos({elev:.0f}°) "
                f"→ θ_i = {res['incidence_deg']:.2f}°。\n"
                f"2. 割线定律：MUF = foF2 / cos(θ_i) = {fof2:.1f} / cos({res['incidence_deg']:.2f}°) = {res['muf_mhz']:.2f} MHz。\n"
                f"3. 最佳工作频率：FOT = 0.85 × MUF = 0.85 × {res['muf_mhz']:.2f} = {res['fot_mhz']:.2f} MHz。\n"
                f"4. 单跳地面距离：半地心角 β = (90° - α) - θ_i = {90.0 - elev - res['incidence_deg']:.2f}°，"
                f"d = 2Rβ ≈ {res['hop_km']:.0f} km。因仰角 α = {elev:.0f}°，{mode_note}。"
            )
        else:
            mode_note = "NVIS (Near Vertical Incidence Skywave, filling the 0–400 km skip zone)" if is_nvis else "oblique low-angle skywave (DX single/multi-hop)"
            src = (
                f"An F2 ionospheric layer has critical frequency foF2 = {fof2:.1f} MHz "
                f"(peak electron density N_max ≈ {n_max:.2e} m^-3) and virtual height h' = {h_km:.0f} km. "
                f"For an antenna take-off elevation angle α = {elev:.0f}°, use spherical-Earth geometry and "
                f"the secant law (FOT = 0.85 × MUF) to find incidence angle θ_i, MUF, FOT, single-hop ground range, "
                f"and whether the geometry is NVIS."
            )
            gold = (
                f"θ_i ≈ {res['incidence_deg']:.1f}°, MUF ≈ {res['muf_mhz']:.2f} MHz, "
                f"FOT ≈ {res['fot_mhz']:.2f} MHz, single-hop distance ≈ {res['hop_km']:.0f} km; {mode_note}."
            )
            expl = (
                f"1. Spherical incidence: sin(θ_i) = (6371 / {6371+h_km:.0f}) * cos({elev:.0f}°) -> θ_i = {res['incidence_deg']:.2f}°.\n"
                f"2. Secant law: MUF = foF2 / cos(θ_i) = {fof2:.1f} / cos({res['incidence_deg']:.2f}°) = {res['muf_mhz']:.2f} MHz.\n"
                f"3. Optimum working frequency: FOT = 0.85 * {res['muf_mhz']:.2f} = {res['fot_mhz']:.2f} MHz.\n"
                f"4. Single-hop range: central half-angle β = (90° - {elev:.0f}°) - {res['incidence_deg']:.2f}° -> "
                f"d = 2 * 6371 * β_rad ≈ {res['hop_km']:.0f} km. At α = {elev:.0f}°, this is {mode_note}."
            )
        gv = {
            "fof2_hz": round(fof2 * 1e6, 1),
            "f0_hz": round(res["muf_mhz"] * 1e6, 1),
            "fot_hz": round(res["fot_mhz"] * 1e6, 1),
            "incidence_deg": round(res["incidence_deg"], 2),
            "hop_km": round(res["hop_km"], 1),
            "is_nvis": is_nvis,
        }
        out.append(_make_seed(sid, lang, "ionosphere", src, gold, gv, expl, f"foF2={fof2}; h={h_km}; el={elev}"))
    return out


def build_space_weather_seeds(rng: random.Random, n: int = 60) -> list[dict]:
    scenarios = [
        ("high_sfi_quiet_day", 185, 130, 1, "None", "day", "midlat"),
        ("high_sfi_quiet_day", 210, 165, 2, "None", "day", "midlat"),
        ("low_sfi_quiet_night", 72, 10, 1, "None", "night", "midlat"),
        ("low_sfi_quiet_day", 78, 18, 2, "None", "day", "midlat"),
        ("xray_blackout_day", 160, 95, 2, "X2", "day", "midlat"),
        ("xray_blackout_day", 190, 120, 3, "X10", "day", "midlat"),
        ("geomag_storm_polar", 145, 85, 7, "M1", "day", "polar"),
        ("geomag_storm_polar", 130, 70, 8, "M5", "night", "polar"),
        ("greyline_quiet", 140, 80, 2, "None", "greyline", "midlat"),
        ("moderate_m1_day", 125, 65, 3, "M1", "day", "midlat"),
    ]
    out: list[dict] = []
    for idx in range(1, n + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        kind, sfi0, ssn0, kp0, flare, tod, path_type = scenarios[(idx - 1) % len(scenarios)]
        sfi = max(65, sfi0 + rng.randint(-8, 12))
        ssn = max(0, ssn0 + rng.randint(-6, 10))
        kp = kp0
        g_scale, r_scale = noaa_scales(kp, flare)

        if r_scale >= 3 and tod == "day":
            bands_zh, bands_en = "避开日照面 80m/40m/20m（强 D 层吸收导致 R3+ 短波中断），可等待 30–60 分钟恢复或转 VHF/卫星", "Avoid sunlit 80m/40m/20m (strong D-layer blackout R3+); wait 30–60 min for recovery or use VHF/satellites"
            mech_zh = f"X 级耀斑触发 R{r_scale} 级无线电中断，强 X 射线电离日照面 D 层导致低频段吸收剧增（吸收近似与 1/f² 成正比）。"
            mech_en = f"X-class flare triggers an R{r_scale} radio blackout: intense X-rays ionize the sunlit D-layer, sharply increasing absorption (~1/f²) on lower HF bands."
        elif g_scale >= 3 and path_type == "polar":
            bands_zh, bands_en = "极区高纬 HF 路径严重劣化（G3+ 磁暴），建议避开跨极区 10m/15m/20m，改走低纬路径或 40m/80m（注意极光吸收）", "High-latitude polar HF paths severely degraded (G3+ storm); avoid trans-polar 10m/15m/20m, shift to lower-latitude paths or 40m/80m"
            mech_zh = f"Kp = {kp} 对应 G{g_scale} 级地磁暴，显著压低高纬 F2 层 MUF 并增强极光带吸收。"
            mech_en = f"Kp = {kp} corresponds to a G{g_scale} geomagnetic storm, depressing high-latitude F2 MUF and intensifying auroral absorption."
        elif tod == "greyline" and kp <= 2:
            bands_zh, bands_en = "40m / 30m / 80m（晨昏灰线长距 DX 黄金窗口）", "40m / 30m / 80m (grey-line twilight long-haul DX window)"
            mech_zh = f"SFI = {sfi}、Kp = {kp}（地磁平静），晨昏线附近 D 层吸收迅速减弱而 F 层仍维持足够电离度，利于 40m/30m/80m 低损耗远程通联。"
            mech_en = f"With SFI = {sfi} and quiet Kp = {kp}, D-layer absorption drops rapidly along the terminator while F-layer ionization remains sufficient for low-loss 40m/30m/80m DX."
        elif sfi >= 150 and kp <= 2 and tod == "day":
            bands_zh, bands_en = "10m / 12m / 15m / 17m（高波段日间远程 DX 大开）", "10m / 12m / 15m / 17m (upper HF daytime DX wide open)"
            mech_zh = f"SFI = {sfi}（高太阳活动）抬高 F2 层临界频率与 MUF，且 Kp = {kp} 地磁平静（G0），日间高波段衰减小、适合远距 DX。"
            mech_en = f"High solar flux SFI = {sfi} raises F2 critical frequency and MUF, while quiet Kp = {kp} (G0) keeps absorption low so upper HF bands support daytime DX."
        elif tod == "night":
            bands_zh, bands_en = "40m / 80m / 160m（夜间中低波段，D 层消失）", "40m / 80m / 160m (nighttime lower HF bands after D-layer recombination)"
            mech_zh = f"夜间 D 层复合消失，低波段吸收骤降；低 SFI ({sfi}) 下 F2 层 MUF 较低，10m/15m 关闭，主力为 40m/80m。"
            mech_en = f"At night the D-layer recombines, lowering absorption on 40m/80m/160m, while lower F2 MUF (SFI = {sfi}) closes 10m/15m."
        else:
            bands_zh, bands_en = "20m / 17m / 40m（中频主力波段，注意轻微 D 层吸收或波动）", "20m / 17m / 40m (mid-HF workhorse bands with minor D-layer absorption)"
            mech_zh = f"中等太阳活动（SFI = {sfi}）、Kp = {kp}（G{g_scale}）、耀斑 {flare}（R{r_scale}），20m/17m 在日间最稳健。"
            mech_en = f"Moderate solar flux (SFI = {sfi}), Kp = {kp} (G{g_scale}), flare {flare} (R{r_scale}) make 20m/17m the most reliable daytime bands."

        sid = f"prop-swx-{idx:03d}"
        tod_zh = {"day": "日照面白天", "night": "当地夜间", "greyline": "晨昏灰线（Grey-line）"}[tod]
        path_zh = "跨高纬极区路径" if path_type == "polar" else "中低纬路径"
        if lang == "zh":
            src = (
                f"NOAA 空间天气实况：10.7 cm 太阳射电通量 SFI = {sfi}，太阳黑子数 SSN = {ssn}，"
                f"地磁指数 Kp = {kp}，X 射线耀斑 = {flare}，通联时段 = {tod_zh}，路径 = {path_zh}。"
                f"请判断 NOAA 地磁暴等级（G0–G5）与无线电中断等级（R0–R5），分析电离层物理机理并给出推荐波段策略。"
            )
            gold = f"NOAA 等级：G{g_scale}、R{r_scale}。策略：{bands_zh}。"
            expl = f"1. NOAA 等级换算：Kp = {kp} → G{g_scale}；耀斑 {flare} → R{r_scale}。\n2. 物理机理：{mech_zh}\n3. 波段建议：{bands_zh}。"
        else:
            src = (
                f"NOAA space weather bulletin: 10.7 cm Solar Flux Index SFI = {sfi}, Sunspot Number SSN = {ssn}, "
                f"geomagnetic index Kp = {kp}, X-ray flare = {flare}, local time = {tod}, path = {path_type}. "
                f"Determine NOAA G-scale (G0–G5) and R-scale (R0–R5), explain the ionospheric physics, and recommend HF band strategy."
            )
            gold = f"NOAA scales: G{g_scale}, R{r_scale}. Strategy: {bands_en}."
            expl = f"1. NOAA scales: Kp = {kp} -> G{g_scale}; flare {flare} -> R{r_scale}.\n2. Ionospheric mechanism: {mech_en}\n3. Band strategy: {bands_en}."

        gv = {"sfi": sfi, "ssn": ssn, "kp": kp, "g_scale": g_scale, "r_scale": r_scale, "scenario": kind}
        out.append(_make_seed(sid, lang, "space_weather", src, gold, gv, expl, f"scenario={kind}; G{g_scale}; R{r_scale}"))
    return out


def build_link_budget_seeds(rng: random.Random, n: int = 60) -> list[dict]:
    freqs = [144.2, 145.5, 432.1, 438.5, 1296.1, 2400.0]
    dists = [10.0, 25.0, 45.0, 80.0, 120.0, 200.0]
    tx_dbms = [30.0, 37.0, 40.0, 47.0]  # 1W, 5W, 10W, 50W
    bws = [2400.0, 12500.0, 500.0]  # SSB, FM, CW
    out: list[dict] = []
    for idx in range(1, n + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        f_mhz = rng.choice(freqs)
        d_km = rng.choice(dists)
        pt_dbm = rng.choice(tx_dbms)
        gt_dbi = rng.choice([2.15, 6.0, 9.0, 12.0])
        gr_dbi = rng.choice([2.15, 6.0, 9.0, 12.0])
        lt_db = rng.choice([1.0, 2.0, 3.0])
        lr_db = rng.choice([1.0, 2.0])
        bw_hz = rng.choice(bws)
        nf_db = rng.choice([2.0, 4.0, 6.0])
        h1_m = rng.choice([10.0, 20.0, 35.0, 60.0, 120.0])
        h2_m = rng.choice([10.0, 25.0, 50.0, 100.0])

        loss = fspl_db(f_mhz, d_km)
        eirp = pt_dbm + gt_dbi - lt_db
        pr = eirp - loss + gr_dbi - lr_db
        nfloor = thermal_noise_floor_dbm(bw_hz, nf_db)
        snr = pr - nfloor
        hor = radio_horizon_km(h1_m, h2_m)
        sid = f"prop-link-{idx:03d}"

        if lang == "zh":
            src = (
                f"VHF/UHF 视距链路预算：工作频率 f = {f_mhz} MHz，距离 d = {d_km:g} km，"
                f"发射功率 Pt = {pt_dbm:g} dBm，发/收天线增益 Gt = {gt_dbi} dBi、Gr = {gr_dbi} dBi，"
                f"发/收馈线损耗 Lt = {lt_db} dB、Lr = {lr_db} dB；接收机带宽 B = {bw_hz:g} Hz，噪声系数 NF = {nf_db} dB；"
                f"两端天线有效高度 h1 = {h1_m:g} m、h2 = {h2_m:g} m。"
                f"计算 EIRP、自由空间路径损耗 FSPL、接收功率 Pr、热噪声基底 N、信噪比 SNR 以及 4/3 地球无线电地平线视距。"
            )
            gold = (
                f"EIRP = {eirp:.2f} dBm，FSPL ≈ {loss:.2f} dB，Pr ≈ {pr:.2f} dBm，"
                f"噪声基底 N ≈ {nfloor:.2f} dBm，SNR ≈ {snr:.2f} dB，无线电地平线视距 ≈ {hor:.1f} km。"
            )
            expl = (
                f"1. EIRP = Pt + Gt - Lt = {pt_dbm:g} + {gt_dbi} - {lt_db} = {eirp:.2f} dBm。\n"
                f"2. FSPL = 32.45 + 20·log10({f_mhz}) + 20·log10({d_km:g}) = {loss:.2f} dB。\n"
                f"3. 接收功率 Pr = EIRP - FSPL + Gr - Lr = {eirp:.2f} - {loss:.2f} + {gr_dbi} - {lr_db} = {pr:.2f} dBm。\n"
                f"4. 接收机热噪声基底 N = -173.98 + 10·log10({bw_hz:g}) + {nf_db} = {nfloor:.2f} dBm。\n"
                f"5. 信噪比 SNR = Pr - N = {pr:.2f} - ({nfloor:.2f}) = {snr:.2f} dB。\n"
                f"6. 无线电地平线（k=4/3）：d_hor = 4.12 × (√{h1_m:g} + √{h2_m:g}) = {hor:.1f} km。"
            )
        else:
            src = (
                f"VHF/UHF line-of-sight link budget: f = {f_mhz} MHz, distance d = {d_km:g} km, "
                f"Pt = {pt_dbm:g} dBm, Gt = {gt_dbi} dBi, Gr = {gr_dbi} dBi, feedline losses Lt = {lt_db} dB and Lr = {lr_db} dB; "
                f"receiver bandwidth B = {bw_hz:g} Hz, noise figure NF = {nf_db} dB; antenna heights h1 = {h1_m:g} m and h2 = {h2_m:g} m. "
                f"Calculate EIRP, FSPL, received power Pr, thermal noise floor N, SNR, and 4/3-Earth radio horizon."
            )
            gold = (
                f"EIRP = {eirp:.2f} dBm, FSPL ≈ {loss:.2f} dB, Pr ≈ {pr:.2f} dBm, "
                f"noise floor N ≈ {nfloor:.2f} dBm, SNR ≈ {snr:.2f} dB, radio horizon ≈ {hor:.1f} km."
            )
            expl = (
                f"1. EIRP = {pt_dbm:g} + {gt_dbi} - {lt_db} = {eirp:.2f} dBm.\n"
                f"2. FSPL = 32.45 + 20*log10({f_mhz}) + 20*log10({d_km:g}) = {loss:.2f} dB.\n"
                f"3. Pr = {eirp:.2f} - {loss:.2f} + {gr_dbi} - {lr_db} = {pr:.2f} dBm.\n"
                f"4. Noise floor N = -173.98 + 10*log10({bw_hz:g}) + {nf_db} = {nfloor:.2f} dBm.\n"
                f"5. SNR = {pr:.2f} - ({nfloor:.2f}) = {snr:.2f} dB.\n"
                f"6. Radio horizon (k=4/3): 4.12 * (sqrt({h1_m:g}) + sqrt({h2_m:g})) = {hor:.1f} km."
            )
        gv = {
            "input_f_hz": round(f_mhz * 1e6, 1),
            "eirp_dbm": round(eirp, 2),
            "fspl_db": round(loss, 2),
            "pr_dbm": round(pr, 2),
            "noise_floor_dbm": round(nfloor, 2),
            "snr_db": round(snr, 2),
            "horizon_km": round(hor, 2),
        }
        out.append(_make_seed(sid, lang, "link_budget", src, gold, gv, expl, f"f={f_mhz}MHz; d={d_km}km"))
    return out


def build_sat_eme_seeds(rng: random.Random, n: int = 60) -> list[dict]:
    out: list[dict] = []
    sat_freqs = [145.9e6, 435.3e6, 437.8e6, 1269.0e6, 2400.2e6]
    eme_freqs = [144.1e6, 432.1e6, 1296.1e6]
    for idx in range(1, n + 1):
        lang = "zh" if idx % 2 == 1 else "en"
        sid = f"prop-sateme-{idx:03d}"
        if idx <= n // 2:
            # LEO Satellite Doppler
            f0 = rng.choice(sat_freqs)
            vr = rng.choice([-7200.0, -5400.0, -3100.0, 2800.0, 5200.0, 7000.0])  # m/s (+ approaching)
            df = doppler_shift_hz(f0, vr)
            f_rx = f0 + df
            dir_zh = "靠近地面站（频移为正，接收频率偏高）" if vr > 0 else "远离地面站（频移为负，接收频率偏低）"
            dir_en = "approaching (positive shift, higher received frequency)" if vr > 0 else "receding (negative shift, lower received frequency)"
            if lang == "zh":
                src = (
                    f"低轨业余卫星下行标称频率 f0 = {si_freq(f0)}，当前卫星相对地面站的径向速度 "
                    f"v_r = {vr:+.0f} m/s（正号表示靠近，负号表示远离）。"
                    f"计算下行多普勒频移 Δf 及地面站实际应调谐的接收频率 f_rx（取 c = 299792458 m/s）。"
                )
                gold = f"Δf ≈ {df:+.1f} Hz（{df/1e3:+.3f} kHz），实际接收频率 f_rx ≈ {f_rx/1e6:.6f} MHz。"
                expl = (
                    f"1. 多普勒公式 Δf = f0 × (v_r / c) = {f0:.0f} × ({vr:+.0f} / 299792458) = {df:+.1f} Hz。\n"
                    f"2. 卫星{dir_zh}，因此地面接收频率 f_rx = f0 + Δf = {f_rx:.1f} Hz = {f_rx/1e6:.6f} MHz。"
                )
            else:
                src = (
                    f"A LEO amateur satellite transmits at nominal downlink frequency f0 = {si_freq(f0)} "
                    f"with radial velocity v_r = {vr:+.0f} m/s relative to the ground station (+ = approaching, - = receding). "
                    f"Compute the Doppler shift Δf and received frequency f_rx (c = 299792458 m/s)."
                )
                gold = f"Δf ≈ {df:+.1f} Hz ({df/1e3:+.3f} kHz); f_rx ≈ {f_rx/1e6:.6f} MHz."
                expl = (
                    f"1. Doppler shift Δf = f0 * (v_r / c) = {f0:.0f} * ({vr:+.0f} / 299792458) = {df:+.1f} Hz.\n"
                    f"2. The satellite is {dir_en}, so f_rx = f0 + Δf = {f_rx:.1f} Hz = {f_rx/1e6:.6f} MHz."
                )
            gv = {"input_f_hz": f0, "radial_vel_mps": vr, "doppler_hz": round(df, 2), "rx_freq_hz": round(f_rx, 2)}
            out.append(_make_seed(sid, lang, "sat_doppler", src, gold, gv, expl, f"sat_f0={f0}; vr={vr}"))
        else:
            # EME lunar path loss & round-trip delay
            f0 = rng.choice(eme_freqs)
            f_mhz = f0 / 1e6
            d_km = rng.choice([363_000.0, 375_000.0, 384_400.0, 395_000.0, 405_000.0])
            loss = eme_path_loss_db(f_mhz, d_km)
            rtt_s = (2.0 * d_km * 1000.0) / C_MPS
            if lang == "zh":
                src = (
                    f"地月地（EME）月面反射通联：工作频率 f = {f_mhz:.1f} MHz，当前地月距离 d = {d_km:.0f} km。"
                    f"以 144 MHz、384400 km 处标准 EME 路径损耗 252.3 dB 为基准（按频率 20·log10、距离 40·log10 比例换算），"
                    f"计算本次 EME 总路径损耗（dB）以及电磁波往返月球一次的传播时延（s）。"
                )
                gold = f"EME 总路径损耗 ≈ {loss:.2f} dB，往返时延 τ ≈ {rtt_s:.3f} s。"
                expl = (
                    f"1. 频率与距离标定：L_EME = 252.3 + 20·log10({f_mhz:.1f}/144) + 40·log10({d_km:.0f}/384400) = {loss:.2f} dB。\n"
                    f"2. 往返传播时延：τ = 2d / c = 2 × {d_km*1000:.0f} / 299792458 = {rtt_s:.3f} s。"
                )
            else:
                src = (
                    f"Earth-Moon-Earth (EME) moonbounce at f = {f_mhz:.1f} MHz when Earth-Moon distance is d = {d_km:.0f} km. "
                    f"Using the standard 252.3 dB EME path loss reference at 144 MHz and 384,400 km "
                    f"(scaling as 20*log10(f/144) + 40*log10(d/384400)), compute total EME path loss (dB) and round-trip delay (s)."
                )
                gold = f"EME path loss ≈ {loss:.2f} dB; round-trip delay τ ≈ {rtt_s:.3f} s."
                expl = (
                    f"1. EME loss = 252.3 + 20*log10({f_mhz:.1f}/144) + 40*log10({d_km:.0f}/384400) = {loss:.2f} dB.\n"
                    f"2. Round-trip delay τ = 2 * {d_km*1000:.0f} / 299792458 = {rtt_s:.3f} s."
                )
            gv = {"input_f_hz": f0, "earth_moon_km": d_km, "eme_loss_db": round(loss, 2), "rtt_s": round(rtt_s, 4)}
            out.append(_make_seed(sid, lang, "eme", src, gold, gv, expl, f"eme_f={f_mhz}MHz; d={d_km}km"))
    return out


def build_all(per_family: int = 60, seed: int = SEED_DEFAULT,
              out_path: Path = SEEDS_OUT, manifest_path: Path = MANIFEST_OUT) -> dict:
    rng = random.Random(seed)
    seeds = (
        build_maidenhead_seeds(rng, per_family)
        + build_ionosphere_seeds(rng, per_family)
        + build_space_weather_seeds(rng, per_family)
        + build_link_budget_seeds(rng, per_family)
        + build_sat_eme_seeds(rng, per_family)
    )
    ids = [s["id"] for s in seeds]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate propagation seed IDs")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, seeds)

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "random_seed": seed,
        "seed_path": str(out_path.relative_to(ROOT)).replace("\\", "/") if out_path.is_relative_to(ROOT) else str(out_path),
        "license": LICENSE_LABEL,
        "counts": {
            "total": len(seeds),
            "by_lang": dict(Counter(s["lang"] for s in seeds)),
            "by_kind": dict(Counter(s["prop_kind"] for s in seeds)),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build deterministic propagation & space-weather physics seeds")
    p.add_argument("--per-family", type=int, default=60)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--out", default=str(SEEDS_OUT))
    p.add_argument("--manifest", default=str(MANIFEST_OUT))
    args = p.parse_args(argv)
    m = build_all(args.per_family, args.seed, Path(args.out), Path(args.manifest))
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
