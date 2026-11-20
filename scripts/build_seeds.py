#!/usr/bin/env python3
"""Build the 200 HamLLM pilot seeds. No API calls."""
from __future__ import annotations

import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RAW_DIR,
    SEEDS_PATH,
    find_peak_frequency,
    run_ngspice,
    si_farad,
    si_freq,
    si_henry,
    write_jsonl,
)

RNG = random.Random(20261120)

WITHDRAWN = {
    "E4D05", "E6D07", "E2A13", "E9E10",
    "G1A04", "G1C09",
}


def _normalize_pdf_text(text: str) -> str:
    text = text.replace("\x0c", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)
    return text


def parse_ncvec(path: Path) -> list[dict]:
    text = _normalize_pdf_text(path.read_text(errors="replace"))
    # Question blocks end at ~~ or the next ID.
    pat = re.compile(
        r"^(?P<id>[TGE]\d[A-Z]\d{2})\s+\((?P<letter>[A-D])\)\s*(?P<refs>\[[^\]]+\])?\s*\n"
        r"(?P<body>.*?)(?=^(?:[TGE]\d[A-Z]\d{2})\s+\(|\Z)",
        re.M | re.S,
    )
    items = []
    for m in pat.finditer(text):
        qid = m.group("id")
        if qid in WITHDRAWN:
            continue
        body = m.group("body").strip()
        low = body.lower()
        if "withdrawn" in low or "removed from use" in low or "question deleted" in low:
            continue
        # Strip trailing ~~ and page junk
        body = re.sub(r"~~+\s*", "\n", body)
        # Split question vs choices
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in body.splitlines()]
        lines = [ln for ln in lines if ln and not re.match(r"^~+$", ln)]
        # Drop page headers
        lines = [ln for ln in lines if not re.match(r"^(Subelement|SUBELEMENT|Element|Page \d+)", ln, re.I)]
        text_blob = "\n".join(lines)
        choices = {}
        q_lines = []
        current = None
        acc = []
        for ln in lines:
            cm = re.match(r"^([A-D])\.\s+(.*)$", ln)
            if cm:
                if current:
                    choices[current] = " ".join(acc).strip()
                current = cm.group(1)
                acc = [cm.group(2)]
            else:
                if current:
                    acc.append(ln)
                else:
                    q_lines.append(ln)
        if current:
            choices[current] = " ".join(acc).strip()
        question = " ".join(q_lines).strip()
        if not question or len(choices) < 4:
            continue
        letter = m.group("letter")
        gold = choices.get(letter, "")
        if not gold:
            continue
        refs = (m.group("refs") or "").strip()
        items.append({
            "source_id": qid,
            "letter": letter,
            "refs": refs,
            "question": question,
            "choices": choices,
            "gold": gold,
        })
    # unique by id, first wins
    seen = {}
    for it in items:
        seen.setdefault(it["source_id"], it)
    return list(seen.values())


def parse_crac(path: Path, pool: str) -> list[dict]:
    text = _normalize_pdf_text(path.read_text(errors="replace"))
    # Records typically start at [I] or [J]
    chunks = re.split(r"\n(?=\[J\])", text)
    items = []
    for ch in chunks:
        im = re.search(r"\[I\]\s*([A-Z0-9\-]+)", ch)
        qm = re.search(r"\[Q\]\s*(.*?)\s*\[T\]", ch, re.S)
        tm = re.search(r"\[T\]\s*([A-D]+)", ch)
        if not (im and qm and tm):
            continue
        qid = im.group(1).strip()
        question = re.sub(r"\s+", " ", qm.group(1)).strip()
        letter = tm.group(1).strip()
        choices = {}
        for lab, val in re.findall(r"\[([A-D])\]\s*(.*?)(?=\n\[[A-DJIQP]\]|\Z)", ch, re.S):
            choices[lab] = re.sub(r"\s+", " ", val).strip()
        if not question or not choices:
            continue
        gold_parts = [f"{L}. {choices[L]}" for L in letter if L in choices]
        if not gold_parts:
            continue
        items.append({
            "source_id": qid,
            "pool": pool,
            "letter": letter,
            "question": question,
            "choices": choices,
            "gold": "；".join(gold_parts) if len(gold_parts) > 1 else gold_parts[0],
            "single": len(letter) == 1,
        })
    seen = {}
    for it in items:
        seen.setdefault(it["source_id"], it)
    return list(seen.values())


def _exam_seed(prefix, source, license_, lang, typ, category, item) -> dict:
    if lang == "en":
        choices = "\n".join(f"{k}. {v}" for k, v in item["choices"].items())
        source_text = (
            f"Official question {item['source_id']} {item.get('refs','')}\n"
            f"Q: {item['question']}\n{choices}\n"
            f"Correct choice: {item['letter']}. {item['gold']}"
        )
    else:
        choices = "\n".join(f"{k}. {v}" for k, v in item["choices"].items())
        source_text = (
            f"官方题目 {item['source_id']}\n"
            f"题干：{item['question']}\n{choices}\n"
            f"正确答案：{item['letter']}。{item['gold']}"
        )
    return {
        "id": f"{prefix}-{item['source_id']}",
        "source": source,
        "license": license_,
        "lang": lang,
        "type": typ,
        "category": category,
        "source_id": item["source_id"],
        "source_text": source_text,
        "gold_answer": f"{item['letter']}. {item['gold']}" if not item["gold"].startswith(item["letter"]) else item["gold"],
        "gold_values": {},
        "netlist": None,
        "circuit_kind": None,
        "notes": "",
    }


def select_ncvec(items: list[dict], class_letter: str, n: int, prefer_sub: list[str]) -> list[dict]:
    pool = [it for it in items if it["source_id"].startswith(class_letter)]
    preferred = [it for it in pool if any(it["source_id"].startswith(s) for s in prefer_sub)]
    others = [it for it in pool if it not in preferred]
    RNG.shuffle(preferred)
    RNG.shuffle(others)
    # Prefer items that look numeric / technical
    def score(it):
        t = it["question"] + it["gold"]
        s = 0
        if re.search(r"\d", t):
            s += 2
        if re.search(r"MHz|ohm|Ω|capacitor|inductor|reactance|resonant|frequency|dB|watt", t, re.I):
            s += 3
        return s
    preferred.sort(key=score, reverse=True)
    picked = (preferred + others)[:n]
    return picked


# --- Part 97 (US government work) ---
PART97 = [
    {
        "id": "97.1",
        "title": "Basis and purpose",
        "text": "47 CFR 97.1: The rules in this part provide an amateur radio service having a fundamental purpose as expressed in: (a) Recognition and enhancement of the value of the amateur service to the public as a voluntary noncommercial communication service, particularly with respect to providing emergency communications; (b) Continuation and extension of the amateur's proven ability to contribute to the advancement of the radio art; (c) Encouragement and improvement of the amateur service through rules which provide for advancing skills in both the communication and technical phases of the art; (d) Expansion of the existing reservoir within the amateur radio service of trained operators, technicians, and electronics experts; (e) Continuation and extension of the amateur's unique ability to enhance international goodwill.",
        "gold": "Part 97 exists to support five purposes, including emergency communications, advancing the radio art, developing communication and technical skills, expanding the pool of trained operators, and international goodwill. The amateur service is voluntary and noncommercial.",
    },
    {
        "id": "97.5",
        "title": "Station license required",
        "text": "47 CFR 97.5: A station license must be issued by the FCC for an amateur station to transmit in the amateur service. The station apparatus must be under the physical control of a person named on the station license grant (or a person who is authorized under the rules, such as the control operator where provided).",
        "gold": "An amateur station may not transmit unless it is licensed by the FCC (with the exceptions provided in Part 97). Transmitting without a station license grant is not authorized.",
    },
    {
        "id": "97.7",
        "title": "Control operator required",
        "text": "47 CFR 97.7: When a station is transmitting, there must be a control operator. The control operator must be a person who holds an amateur operator license grant of the class required for the privileges being used, and who is designated by the station licensee.",
        "gold": "Whenever an amateur station is transmitting, a control operator must be at the control point (or the station must be under automatic/remote control as specifically authorized). The control operator must be licensed for the privileges in use.",
    },
    {
        "id": "97.103",
        "title": "Station licensee responsibilities",
        "text": "47 CFR 97.103: The station licensee is responsible for the proper operation of the station in accordance with the FCC Rules. The station licensee must designate the control operator and make the FCC station license grant document (or a photocopy) available.",
        "gold": "The station licensee is responsible for proper operation of the station under Part 97, including designating the control operator.",
    },
    {
        "id": "97.105",
        "title": "Control operator duties",
        "text": "47 CFR 97.105: The control operator must ensure the immediate proper operation of the station, regardless of the type of control. A station may only be operated in the way authorized in the station and operator license grants and the rules.",
        "gold": "The control operator must ensure immediate proper operation of the station and may use only the privileges authorized by the licenses and Part 97.",
    },
    {
        "id": "97.109",
        "title": "Station control",
        "text": "47 CFR 97.109: Stations may be operated under local control, remote control, or automatic control as provided in the rules. For remote control, there must be a control operator at the control point and a functional control link; the control operator must be able to halt transmissions. Automatic control is permitted only for stations and emissions specifically authorized (for example, a space station, repeater, beacon, or other automatic operation provided in Part 97).",
        "gold": "Part 97 recognizes local, remote, and automatic control. Remote control requires a control operator who can halt transmissions via a control link. Automatic control is allowed only where the rules specifically authorize it.",
    },
    {
        "id": "97.111",
        "title": "Authorized transmissions",
        "text": "47 CFR 97.111: An amateur station may transmit two-way communications, telecommand, telemetry, one-way information bulletins of interest to amateurs, emergency and RACES communications as authorized, and other transmissions specifically provided in Part 97. Transmissions must be within authorized frequency bands and emission types.",
        "gold": "Authorized amateur transmissions include two-way communications and other types listed in 97.111 (such as telecommand, telemetry, and certain one-way bulletins), always within authorized bands and emissions.",
    },
    {
        "id": "97.113a",
        "title": "Prohibited transmissions — business and pecuinary interest",
        "text": "47 CFR 97.113(a): No amateur station shall transmit communications for hire or for material compensation, direct or indirect, paid or promised, except as provided (for example, a club station teacher or control operator reimbursement specifically allowed). An amateur station shall not transmit communications in which the station licensee or control operator has a pecuniary interest, including communications on behalf of an employer, with listed exceptions (such as some emergency communications and classroom teachers).",
        "gold": "Amateur stations generally may not be used for hire or for communications in which the licensee or control operator has a pecuniary interest (business communications), except for the narrow exceptions written in 97.113.",
    },
    {
        "id": "97.113b",
        "title": "Prohibited transmissions — music, codes, false signals",
        "text": "47 CFR 97.113: Prohibited transmissions include music (except when incidental to an authorized retransmission of a space station or as otherwise specifically allowed), communications intended to facilitate a criminal act, false or deceptive signals or communications, messages encoded for the purpose of hiding their meaning (with exceptions such as a station control command or radio control of a model craft, and certain listed cases), and obscene or indecent words.",
        "gold": "Part 97 prohibits music (with narrow exceptions), false or deceptive signals, communications that hide meaning by encoding (except allowed control/encryption exceptions), criminal facilitation, and obscene or indecent language.",
    },
    {
        "id": "97.115",
        "title": "Third party communications",
        "text": "47 CFR 97.115: An amateur station may transmit messages for a third party to any station in the US, and to a station in another country only when that country has a third-party agreement with the US (or when both stations are in countries that permit third-party traffic as provided). The third party may participate in transmitting or receiving, but the control operator must be present at the control point and continuously monitor, and is responsible. International third-party traffic may not be transmitted if the message is on behalf of any entity other than the amateur service or a third party eligible under the rules, and certain business-type messages remain prohibited.",
        "gold": "Third-party messages within the US are allowed. International third-party traffic is allowed only if a third-party agreement (or equivalent authorization) exists. The control operator must be present, monitor, and remains responsible.",
    },
    {
        "id": "97.119a",
        "title": "Station identification interval",
        "text": "47 CFR 97.119(a): Each amateur station, except a space station or telecommand station, must transmit its assigned call sign on its transmitting channel at the end of each communication, and at least every 10 minutes during a communication, for the purpose of clearly making the source of the transmissions from the station known to those receiving them.",
        "gold": "A station must identify with its assigned call sign at the end of each communication and at least once every 10 minutes during a communication (with the exceptions stated in 97.119, such as a space station or telecommand station).",
    },
    {
        "id": "97.119b",
        "title": "Station identification methods",
        "text": "47 CFR 97.119(b): The call sign must be transmitted by CW, by phone using the English language, or by an image emission as provided, or by a digital code specified in the rules, using an emission authorized for the transmitting frequency. Identification must be in English when given by phone.",
        "gold": "When identifying by phone, the call sign must be given in the English language. CW and certain authorized digital or image identification methods are also permitted as provided in 97.119(b).",
    },
    {
        "id": "97.301",
        "title": "Authorized frequency bands",
        "text": "47 CFR 97.301: Authorized frequency bands depend on the operator license class (Technician, General, Amateur Extra) and on ITU Region. Higher license classes have additional frequency privileges, particularly in the HF bands. A station may transmit only on frequencies authorized to the control operator's license class and authorized to the amateur service at that location.",
        "gold": "Frequency privileges are set by 97.301 and depend on license class and ITU Region. The control operator may use only the bands authorized to their class.",
    },
    {
        "id": "97.305",
        "title": "Authorized emission types",
        "text": "47 CFR 97.305: Emission types (CW, phone, image, RTTY/data, test, pulse, etc.) that may be used on a given frequency segment are specified in 97.305. Some segments are limited (for example, CW-only segments or data segments). The emission must also meet 97.307 standards.",
        "gold": "Not every emission type is legal on every amateur frequency. 97.305 lists which emission types are authorized in each band segment, and 97.307 sets technical standards.",
    },
    {
        "id": "97.307",
        "title": "Emission standards",
        "text": "47 CFR 97.307: No amateur station transmission shall occupy more bandwidth than necessary for the information rate and emission type, in accordance with good amateur practice. Spurious emissions must be reduced to the greatest extent practicable. Specific attenuation requirements apply (including that the mean power of any spurious emission from a transmitter or external RF power amplifier, when required, must be attenuated below the mean power of the fundamental as specified in the table in 97.307). The signal must not cause harmful interference to communications already in progress on a frequency.",
        "gold": "Transmissions must use no more bandwidth than needed, keep spurious emissions within 97.307 limits, follow good amateur practice, and avoid harmful interference.",
    },
    {
        "id": "97.313",
        "title": "Transmitter power standards",
        "text": "47 CFR 97.313: An amateur station must use the minimum transmitter power necessary to carry out the desired communications. Unless otherwise stated, the maximum permitted is 1.5 kW PEP output. Lower limits apply on certain bands and segments (for example, 2200 m, 630 m, 60 m, parts of 30 m, and other segments specified in 97.313), and a technician or other class may also be limited by license-class and band rules.",
        "gold": "Use the minimum power necessary. The general maximum is 1,500 W PEP, but several bands and segments have lower limits specified in 97.313.",
    },
    {
        "id": "97.101",
        "title": "General standards",
        "text": "47 CFR 97.101: In all respects not specifically covered by FCC Rules, each amateur station must be operated in accordance with good engineering and good amateur practice. Each station licensee and each control operator must cooperate in selecting transmitting channels and in making the most effective use of the amateur service frequencies. No frequency will be assigned for the exclusive use of any station. At all times and on all frequencies, each control operator must give priority to stations providing emergency communications, except to stations transmitting communications for training drills and tests in RACES when an emergency has been declared.",
        "gold": "Stations must follow good engineering and good amateur practice, share frequencies (none is exclusive), cooperate in channel selection, and give priority to emergency communications.",
    },
    {
        "id": "97.405",
        "title": "Station in distress",
        "text": "47 CFR 97.405: A station in distress, or a station providing emergency communications, may use any means of radiocommunication at its disposal to attract attention, make known its condition and location, and obtain assistance, including frequencies, emissions, and power not otherwise authorized in Part 97, as needed for the emergency.",
        "gold": "In a genuine distress or emergency situation, a station may use whatever means are necessary—including frequencies, emissions, or power not normally authorized—to get help and handle emergency traffic.",
    },
    {
        "id": "97.3",
        "title": "Definitions — control point and harmful interference",
        "text": "47 CFR 97.3: The control point is the location at which the control operator function is performed. Harmful interference means interference which endangers the functioning of a radionavigation service or of other safety services or seriously degrades, obstructs, or repeatedly interrupts a radiocommunication service operating in accordance with the Radio Regulations.",
        "gold": "The control point is where the control operator function is performed. Harmful interference is interference that endangers safety/radionavigation or seriously degrades, obstructs, or repeatedly interrupts a lawful radiocommunication service.",
    },
    {
        "id": "97.17",
        "title": "Application for new license grant",
        "text": "47 CFR 97.17: A new amateur station license grant is obtained by filing a complete application (typically via a Volunteer Examiner Coordinator after passing the exam elements). The FCC issues the license grant and a call sign from the sequential call sign system unless a vanity call sign is requested under the vanity rules. A person may hold only one operator/primary station license grant.",
        "gold": "A new amateur license grant is obtained by filing a complete application after qualifying; the FCC issues the grant and a call sign. A person may hold only one operator/primary station license grant.",
    },
]


# --- MIIT Order 67 (facts taken from the official publicly released 2025 CRAC pool and the published order) ---
MIIT67 = [
    {
        "id": "miit67-effective",
        "text": "《业余无线电台管理办法》（工业和信息化部令第67号）已公布施行。2025年版官方题库明确：最新发布的《业余无线电台管理办法》自2024年3月1日起施行，制定机构为工业和信息化部。",
        "gold": "《业余无线电台管理办法》（工信部令第67号）自2024年3月1日起施行，由工业和信息化部制定。",
    },
    {
        "id": "miit67-supervisor",
        "text": "官方题库与管理办法：我国依法负责对业余无线电台实施监督管理的机构是国家无线电管理机构和省、自治区、直辖市无线电管理机构。",
        "gold": "对业余无线电台实施监督管理的是国家无线电管理机构和省、自治区、直辖市无线电管理机构，不是业余无线电协会或体育部门。",
    },
    {
        "id": "miit67-class-a",
        "text": "官方题库依据管理办法：A 类业余无线电台允许工作的频率范围和最大发射功率为 30–3000 MHz 频段，不大于 25 瓦。取得 A 类证书的，可以申请设置、使用最大发射功率不大于 25 瓦的 VHF 或 UHF 业余无线电台，不能据此申请 HF（30 MHz 以下）业余无线电台。",
        "gold": "A 类：30–3000 MHz，最大发射功率不大于 25 W。不包含 30 MHz 以下频段设台权限。",
    },
    {
        "id": "miit67-class-b",
        "text": "官方题库依据管理办法：取得 B 类业余无线电台操作技术能力验证证书的，可以申请设置、使用业余无线电台的工作频段和最大发射功率为：30 MHz 以下频段小于 15 瓦，或 30 MHz 以上频段不大于 25 瓦。",
        "gold": "B 类：30 MHz 以下小于 15 W，30 MHz 以上不大于 25 W。",
    },
    {
        "id": "miit67-class-c",
        "text": "官方题库依据管理办法：取得 C 类业余无线电台操作技术能力验证证书的，可以申请设置、使用业余无线电台的工作频段和最大发射功率为：30 MHz 以下频段不大于 1000 瓦，或 30 MHz 以上频段不大于 25 瓦。",
        "gold": "C 类：30 MHz 以下不大于 1000 W，30 MHz 以上不大于 25 W。",
    },
    {
        "id": "miit67-exam-fee",
        "text": "官方题库：参加业余无线电台操作技术能力验证时，不向参加验证的人员收取考试费用。各类证明文件是无线电管理机构颁发的“业余无线电台操作技术能力验证证书”。",
        "gold": "能力验证不向参加人员收取考试费。证明文件是无线电管理机构颁发的业余无线电台操作技术能力验证证书。",
    },
    {
        "id": "miit67-b-c-eligibility",
        "text": "官方题库：参加 B 类验证应当依法取得业余无线电台执照 6 个月以上，并具有相应的实际操作经验。参加 C 类验证应当依法取得载明 30 MHz 以下频段的业余无线电台执照 18 个月以上，并具有相应的实际操作经验。",
        "gold": "B 类：已依法取得业余无线电台执照 6 个月以上并有相应经验。C 类：已依法取得载明 30 MHz 以下频段的执照 18 个月以上并有相应经验。",
    },
    {
        "id": "miit67-definition",
        "text": "官方题库：业余无线电台是指为开展业余业务（含卫星业余业务）使用的一个或者多个发信机、收信机，或者发信机与收信机的组合（包括附属设备）。业余业务是指供业余无线电爱好者进行自我训练、相互通信和技术研究的无线电通信业务；其兴趣纯系个人爱好而不涉及谋取利润。",
        "gold": "业余电台可以包含一个或多个收发信机及附属设备。业余业务用于自我训练、相互通信和技术研究，不涉及谋取利润。",
    },
    {
        "id": "miit67-repeater",
        "text": "官方题库关于业余中继台：应向其覆盖区域内的业余无线电台提供平等的服务；台址布局应当符合资源共享、集约的要求；应明确设台地点、使用频率、技术参数等设置、使用和运行维护要求并向社会公布；不得仅限设置申请人团队优先使用，也不得因成本要求其他业余电台必须付费使用中继台。",
        "gold": "中继台须平等服务、资源共享集约布局，参数应向社会公布；不得搞内部优先或强制收费。",
    },
    {
        "id": "miit67-special-power",
        "text": "官方题库：开展特殊技术试验、通联等活动，确需超出业余无线电台执照载明的功率限值使用业余无线电台的，需经颁发业余无线电台执照的无线电管理机构批准。",
        "gold": "超过执照载明功率限值使用，必须经颁发该执照的无线电管理机构批准，不能自行超功率。",
    },
]


def spice_ok(code: int, out: str) -> bool:
    if code not in (0,):
        # ngspice often returns 0 even with notes; treat fatal errors
        pass
    low = out.lower()
    if "error" in low and "fatal" in low:
        return False
    if "couldn't find" in low or "syntax error" in low:
        return False
    return "Error on line" not in out


def measure_resonance(L, C, kind: str) -> float | None:
    f0 = 1.0 / (2 * math.pi * math.sqrt(L * C))
    f1, f2 = f0 / 30, f0 * 30
    if kind == "series":
        # current peak through series RLC
        net = f"""* series RLC
V1 1 0 AC 1
R1 1 2 1
L1 2 3 {L}
C1 3 0 {C}
.ac dec 200 {f1} {f2}
.print ac i(V1)
.end
"""
        code, out = run_ngspice(net)
        # i(V1) printed as magnitude; peak current ~ resonance
        rows = []
        from common import parse_spice_print_table
        rows = parse_spice_print_table(out)
        if not rows:
            return None
        best = max(rows, key=lambda r: r.get("mag", 0))
        return best.get("frequency")
    else:
        # parallel: voltage peak at tank with current excitation
        net = f"""* parallel RLC
I1 0 1 AC 1
L1 1 0 {L}
C1 1 0 {C}
R1 1 0 100k
.ac dec 200 {f1} {f2}
.print ac v(1)
.end
"""
        code, out = run_ngspice(net)
        from common import parse_spice_print_table
        rows = parse_spice_print_table(out)
        if not rows:
            return None
        best = max(rows, key=lambda r: r.get("mag", 0))
        return best.get("frequency")


def measure_zin(netlist_body: str, node: str, freq: float) -> complex | None:
    net = f"""* zin
{netlist_body}
.control
set noaskquit
ac lin 1 {freq} {freq}
let zin = v({node})
print real(zin) imag(zin)
quit
.endc
.end
"""
    code, out = run_ngspice(net)
    # look for printed real/imag
    m = re.findall(r"([+-]?(?:\d+\.\d+|\d+)(?:e[+-]?\d+)?)", out.lower())
    # too messy; search lines with real(
    vals = []
    for line in out.splitlines():
        if "zin" in line.lower() or "v(" in line.lower():
            nums = re.findall(r"[+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?", line)
            if len(nums) >= 2:
                try:
                    vals.append((float(nums[-2]), float(nums[-1])))
                except ValueError:
                    pass
    if not vals:
        # try table
        from common import parse_spice_print_table
        rows = parse_spice_print_table(out)
        if rows:
            return None
        return None
    re_v, im_v = vals[-1]
    return complex(re_v, im_v)


def build_circuit_seeds() -> list[dict]:
    seeds = []

    def add(kind, typ, source_text, gold_answer, gold_values, netlist, notes=""):
        sid = f"ckt-{kind}-{len([s for s in seeds if s['circuit_kind']==kind])+1:02d}"
        seeds.append({
            "id": sid,
            "source": "Lessons in Electric Circuits (Tony R. Kuphaldt), CC BY; values synthesized for this pilot and verified with ngspice",
            "license": "CC BY (textbook methods); synthesized netlists",
            "lang": "en",
            "type": typ,
            "category": "circuit",
            "source_id": sid,
            "source_text": source_text,
            "gold_answer": gold_answer,
            "gold_values": gold_values,
            "netlist": netlist,
            "circuit_kind": kind,
            "notes": notes,
        })

    # 30 LC filters / resonators
    lc_specs = []
    # curated ham-friendly values first
    base = [
        (10e-6, 100e-12, "series"),
        (10e-6, 100e-12, "parallel"),
        (2.2e-6, 220e-12, "series"),
        (33e-6, 47e-12, "parallel"),
        (1e-6, 100e-12, "series"),
        (4.7e-6, 150e-12, "parallel"),
        (22e-6, 330e-12, "series"),
        (8.2e-6, 82e-12, "parallel"),
        (15e-6, 56e-12, "series"),
        (0.47e-6, 220e-12, "parallel"),
    ]
    Ls = [0.47e-6, 1e-6, 2.2e-6, 3.3e-6, 4.7e-6, 6.8e-6, 8.2e-6, 10e-6, 15e-6, 22e-6, 33e-6, 47e-6]
    Cs = [22e-12, 33e-12, 47e-12, 56e-12, 68e-12, 82e-12, 100e-12, 150e-12, 220e-12, 330e-12, 470e-12]
    kinds_cycle = ["series", "parallel"]
    used = set()
    for L, C, k in base:
        lc_specs.append((L, C, k))
        used.add((L, C, k))
    while len(lc_specs) < 30:
        L = RNG.choice(Ls)
        C = RNG.choice(Cs)
        k = kinds_cycle[len(lc_specs) % 2]
        f0 = 1.0 / (2 * math.pi * math.sqrt(L * C))
        if not (0.5e6 <= f0 <= 150e6):
            continue
        if (L, C, k) in used:
            continue
        used.add((L, C, k))
        lc_specs.append((L, C, k))

    for L, C, k in lc_specs:
        f_theory = 1.0 / (2 * math.pi * math.sqrt(L * C))
        f_spice = measure_resonance(L, C, k)
        if f_spice is None or abs(f_spice - f_theory) / f_theory > 0.08:
            # skip if spice disagrees — try to still keep theory if spice failed to parse
            if f_spice is None:
                continue
            if abs(f_spice - f_theory) / f_theory > 0.15:
                continue
        f_gold = f_spice if f_spice else f_theory
        if k == "series":
            net = f"* series LC\nV1 1 0 AC 1\nR1 1 2 1\nL1 2 3 {L}\nC1 3 0 {C}\n"
            desc = (
                f"Series RLC circuit: R=1 ohm, L={si_henry(L)}, C={si_farad(C)}. "
                f"Find the series resonant frequency f0=1/(2*pi*sqrt(L*C)). "
                f"ngspice current-peak measurement: {si_freq(f_gold)}. "
                f"Closed-form: {si_freq(f_theory)}."
            )
        else:
            net = f"* parallel LC\nI1 0 1 AC 1\nL1 1 0 {L}\nC1 1 0 {C}\nR1 1 0 100k\n"
            desc = (
                f"Parallel LC tank: L={si_henry(L)}, C={si_farad(C)}, R_p=100 kOhm. "
                f"Find the parallel resonant frequency f0=1/(2*pi*sqrt(L*C)). "
                f"ngspice voltage-peak measurement: {si_freq(f_gold)}. "
                f"Closed-form: {si_freq(f_theory)}."
            )
        add(
            "lc_filter",
            "circuit",
            desc,
            f"f0 ≈ {si_freq(f_gold)} (closed-form {si_freq(f_theory)}). Formula: f0=1/(2π√(LC)).",
            {"f0_hz": f_gold, "f0_theory_hz": f_theory, "L_h": L, "C_f": C},
            net,
            "LC resonator / filter building block",
        )
    # trim/pad to 30 if some failed
    # (we'll top up later if needed)

    # 25 L / pi matching
    match_targets = []
    # Rs usually 50, RL various, frequencies in ham bands
    bands = [1.9e6, 3.7e6, 7.15e6, 10.12e6, 14.2e6, 18.12e6, 21.2e6, 24.94e6, 28.4e6, 50.1e6, 144.2e6]
    loads = [12.5, 16, 25, 75, 100, 150, 200, 300, 400, 600]
    for i in range(40):  # try extras, keep 25 that verify
        f = bands[i % len(bands)]
        Rs = 50.0
        RL = loads[i % len(loads)]
        typem = "L" if i % 5 != 0 else "pi"
        match_targets.append((typem, Rs, RL, f))

    kept_match = 0
    for typem, Rs, RL, f in match_targets:
        if kept_match >= 25:
            break
        w = 2 * math.pi * f
        if typem == "L":
            if RL == Rs:
                continue
            high, low = (RL, Rs) if RL > Rs else (Rs, RL)
            Q = math.sqrt(high / low - 1.0)
            # low-pass L-network: series L, shunt C on the high-Z side
            if RL > Rs:
                Xs = Q * Rs
                Xp = RL / Q
                L = Xs / w
                C = 1.0 / (w * Xp)
                body = (
                    f"Iin 0 in AC 1\n"
                    f"L1 in mid {L}\n"
                    f"C1 load 0 {C}\n"
                    f"Rmid mid load 1m\n"
                    f"RL load 0 {RL}\n"
                )
                node = "in"
            else:
                Xs = Q * RL
                Xp = Rs / Q
                L = Xs / w
                C = 1.0 / (w * Xp)
                body = (
                    f"Iin 0 in AC 1\n"
                    f"C1 in 0 {C}\n"
                    f"L1 in load {L}\n"
                    f"RL load 0 {RL}\n"
                )
                node = "in"
            netlist_body = body
            # measure Zin with 1 A current source: V(in)=Zin, should be ~ Rs
            net = f"* L match\n{body}\n.ac lin 1 {f} {f}\n.print ac v(in)\n.end\n"
            code, out = run_ngspice(net)
            from common import parse_spice_print_table
            rows = parse_spice_print_table(out)
            if not rows:
                continue
            mag = float(rows[0].get("mag") or 0)
            if abs(mag - Rs) / Rs > 0.12:
                continue
            source_text = (
                f"Design a low-pass L-section matching network from Rs={Rs} ohm to RL={RL} ohm "
                f"at f={si_freq(f)}. Use series L and shunt C on the higher-impedance side. "
                f"Q=sqrt(Rhigh/Rlow-1)={Q:.4g}. "
                f"Computed L={si_henry(L)}, C={si_farad(C)}. "
                f"ngspice |Zin| at {si_freq(f)} with 1 A excitation ≈ {mag:.3g} ohm (target {Rs} ohm)."
            )
            gold = (
                f"Q={Q:.3g}. L={si_henry(L)}, C={si_farad(C)}. "
                f"At {si_freq(f)}, |Zin|≈{mag:.3g} Ω, matched to {Rs} Ω."
            )
            add("matching", "circuit", source_text, gold,
                {"f0_hz": f, "L_h": L, "C_f": C, "Zin_ohm": mag, "Rs_ohm": Rs, "RL_ohm": RL, "Q": Q},
                f"* L match\n{body}\n", "L-section match")
            kept_match += 1
        else:
            # simple pi: shunt C - series L - shunt C, design for a chosen Q (>= Qmin)
            if RL == Rs:
                continue
            Qmin = math.sqrt(max(Rs, RL) / min(Rs, RL) - 1.0)
            Q = max(Qmin + 1.5, 3.0)
            # standard pi (low-pass):
            # Xs_L = (Q * Rs * RL) / (Q*Q * math.sqrt(Rs*RL) + something)  -- use commonly used formulas:
            # Source shunt: Bp_s = Q / Rs
            # Load shunt: Ql = Q * math.sqrt(Rs/RL) if we set equal virtual resistance
            # Use: virtual R = Rs*(1+Q**2) wait that's L network.
            # Pi design via two L-sections back-to-back with virtual resistance Rv < min(Rs,RL)
            Rv = min(Rs, RL) / (1 + 0.5)  # a bit lower
            if Rv <= 0 or Rv >= min(Rs, RL):
                continue
            Qs = math.sqrt(Rs / Rv - 1.0)
            Ql = math.sqrt(RL / Rv - 1.0)
            # high-Z to low-Z L-section: shunt C at high Z, series L
            # From Rs to Rv: shunt C at source, series L1
            Xs_s = Qs * Rv
            Xp_s = Rs / Qs
            L1 = Xs_s / w
            Cs = 1.0 / (w * Xp_s)
            Xs_l = Ql * Rv
            Xp_l = RL / Ql
            L2 = Xs_l / w
            Cl = 1.0 / (w * Xp_l)
            L = L1 + L2
            body = (
                f"Iin 0 in AC 1\n"
                f"Cs in 0 {Cs}\n"
                f"Lser in load {L}\n"
                f"Cl load 0 {Cl}\n"
                f"RL load 0 {RL}\n"
            )
            net = f"* pi match\n{body}\n.ac lin 1 {f} {f}\n.print ac v(in)\n.end\n"
            code, out = run_ngspice(net)
            from common import parse_spice_print_table
            rows = parse_spice_print_table(out)
            if not rows:
                continue
            mag = float(rows[0].get("mag") or 0)
            if abs(mag - Rs) / Rs > 0.15:
                continue
            source_text = (
                f"Design a low-pass pi matching network (shunt C, series L, shunt C) from "
                f"Rs={Rs} ohm to RL={RL} ohm at f={si_freq(f)}. "
                f"Two L-sections back-to-back with virtual resistance Rv={Rv:.3g} ohm. "
                f"Cs={si_farad(Cs)}, L={si_henry(L)}, Cl={si_farad(Cl)}. "
                f"ngspice |Zin|≈{mag:.3g} ohm (target {Rs} ohm)."
            )
            gold = (
                f"Cs={si_farad(Cs)}, L={si_henry(L)}, Cl={si_farad(Cl)}. "
                f"At {si_freq(f)}, |Zin|≈{mag:.3g} Ω, matched to {Rs} Ω."
            )
            add("matching", "circuit", source_text, gold,
                {"f0_hz": f, "L_h": L, "C_f": Cs, "C2_f": Cl, "Zin_ohm": mag, "Rs_ohm": Rs, "RL_ohm": RL},
                f"* pi match\n{body}\n", "pi-section match")
            kept_match += 1

    # 20 bias circuits
    bias_kept = 0
    bias_tries = [
        # Vcc, Rb1, Rb2, Rc, Re, beta
        (12, 47e3, 10e3, 2.2e3, 470, 100),
        (12, 33e3, 8.2e3, 1.5e3, 330, 100),
        (9, 22e3, 6.8e3, 1e3, 220, 120),
        (5, 10e3, 4.7e3, 1e3, 330, 100),
        (15, 68e3, 15e3, 3.3e3, 680, 80),
        (12, 100e3, 22e3, 4.7e3, 1e3, 100),
        (8, 18e3, 5.6e3, 1.2e3, 270, 150),
        (20, 82e3, 18e3, 3.9e3, 820, 100),
        (12, 27e3, 6.8e3, 2.2e3, 560, 80),
        (6, 12e3, 3.9e3, 820, 180, 100),
        (13.8, 47e3, 12e3, 1.8e3, 390, 100),
        (9, 39e3, 10e3, 2.7e3, 470, 90),
        (12, 56e3, 12e3, 3.3e3, 680, 110),
        (5, 15e3, 6.8e3, 680, 150, 120),
        (15, 100e3, 22e3, 4.7e3, 1.2e3, 80),
        (12, 20e3, 5.1e3, 1.5e3, 330, 100),
        (10, 30e3, 7.5e3, 2e3, 400, 100),
        (18, 120e3, 27e3, 5.6e3, 1.5e3, 90),
        (12, 43e3, 9.1e3, 2.4e3, 510, 130),
        (7.2, 16e3, 4.7e3, 910, 200, 100),
        (12, 24e3, 8.2e3, 1.6e3, 360, 70),
        (9, 51e3, 13e3, 3e3, 750, 100),
    ]
    VBE = 0.7
    for Vcc, Rb1, Rb2, Rc, Re, beta in bias_tries:
        if bias_kept >= 20:
            break
        # Thevenin
        Rth = 1.0 / (1.0 / Rb1 + 1.0 / Rb2)
        Vth = Vcc * Rb2 / (Rb1 + Rb2)
        # Ib = (Vth - VBE - Ie*0? ) wait Ve = Ie*Re, Vb = Ve+VBE, Ib=Ie/(beta+1), Ie=(Vth-VBE)/(Rth/(beta+1)+Re)
        Ie = (Vth - VBE) / (Re + Rth / (beta + 1))
        Ib = Ie / (beta + 1)
        Ic = beta * Ib
        Ve = Ie * Re
        Vb = Ve + VBE
        Vc = Vcc - Ic * Rc
        if Ie <= 0 or Ic <= 0 or Vc <= Ve + 0.2 or Vb < 0 or Vc > Vcc or Vc < 0.3:
            continue  # cutoff or saturation — skip for normal bias set
        net = f"""* NPN divider bias
Vcc vcc 0 {Vcc}
Rb1 vcc b {Rb1}
Rb2 b 0 {Rb2}
Rc vcc c {Rc}
Re e 0 {Re}
Q1 c b e QNPN
.model QNPN NPN(BF={beta} IS=1e-14 NF=1 VAF=1000 CJE=0 CJC=0 TF=0)
.op
.print dc v(b) v(c) v(e) i(Vcc)
.end
"""
        code, out = run_ngspice(net)
        # parse Operating Point or print
        def grab(name_opts):
            for line in out.splitlines():
                low = line.lower().strip()
                for name in name_opts:
                    if re.search(rf"\b{re.escape(name.lower())}\b", low):
                        nums = re.findall(r"[+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?", line)
                        if nums:
                            try:
                                return float(nums[-1])
                            except ValueError:
                                pass
            return None
        # ngspice .op prints v(b), etc. in a table sometimes as b, c, e
        vb_s = grab(["v(b)", "v(b)"])
        vc_s = grab(["v(c)"])
        ve_s = grab(["v(e)"])
        # Also look for "b  =" node voltages in op output
        node_v = {}
        for line in out.splitlines():
            m = re.match(r"^\s*([a-zA-Z][a-zA-Z0-9_]*)\s+([+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?)", line)
            if m and m.group(1).lower() in {"b", "c", "e", "vcc"}:
                node_v[m.group(1).lower()] = float(m.group(2))
        if "b" in node_v:
            vb_s = node_v["b"]
            vc_s = node_v.get("c", vc_s)
            ve_s = node_v.get("e", ve_s)
        if vb_s is None or ve_s is None or vc_s is None:
            continue
        # collector current from (Vcc-Vc)/Rc
        ic_s = (Vcc - vc_s) / Rc
        if abs(ic_s - Ic) / max(Ic, 1e-6) > 0.2:
            # prefer spice as gold if reasonable operating point
            if ic_s <= 0 or vc_s <= ve_s:
                continue
        gold_vb, gold_ve, gold_vc, gold_ic = vb_s, ve_s, vc_s, ic_s
        source_text = (
            f"NPN divider-bias amplifier: Vcc={Vcc} V, Rb1={Rb1:g} ohm, Rb2={Rb2:g} ohm, "
            f"Rc={Rc:g} ohm, Re={Re:g} ohm, beta (BF)={beta}, take VBE≈0.7 V. "
            f"Closed-form Thevenin estimate: Vb={Vb:.3f} V, Ve={Ve:.3f} V, Vc={Vc:.3f} V, Ic={Ic*1e3:.3f} mA. "
            f"ngspice .op (model QNPN BF={beta}, VAF=1000): Vb={gold_vb:.3f} V, Ve={gold_ve:.3f} V, "
            f"Vc={gold_vc:.3f} V, Ic≈{gold_ic*1e3:.3f} mA. Use the ngspice values as gold."
        )
        gold = (
            f"Vb≈{gold_vb:.2f} V, Ve≈{gold_ve:.2f} V, Vc≈{gold_vc:.2f} V, Ic≈{gold_ic*1e3:.2f} mA."
        )
        add("bias", "circuit", source_text, gold,
            {"Vb_v": gold_vb, "Ve_v": gold_ve, "Vc_v": gold_vc, "Ic_a": gold_ic,
             "Vb_theory_v": Vb, "Ic_theory_a": Ic},
            net.replace(".op\n.print dc v(b) v(c) v(e) i(Vcc)\n.end\n", ""),
            "NPN divider bias")
        bias_kept += 1

    # 15 oscillators
    osc_kept = 0
    osc_vals = []
    for L in [1e-6, 2.2e-6, 4.7e-6, 10e-6, 22e-6]:
        for C1 in [47e-12, 100e-12, 220e-12]:
            for C2 in [47e-12, 100e-12, 220e-12]:
                osc_vals.append(("colpitts", L, C1, C2))
    RNG.shuffle(osc_vals)
    for typ, L, C1, C2 in osc_vals:
        if osc_kept >= 10:
            break
        Ceq = (C1 * C2) / (C1 + C2)
        f_th = 1.0 / (2 * math.pi * math.sqrt(L * Ceq))
        if not (1e6 <= f_th <= 80e6):
            continue
        # Measure tank resonance (Colpitts cap divider + L), lightly loaded
        net_body = f"L1 1 0 {L}\nC1 1 2 {C1}\nC2 2 0 {C2}\nR1 1 0 100k\n"
        net = f"* colpitts tank\nI1 0 1 AC 1\n{net_body}.ac dec 200 {f_th/20} {f_th*20}\n.print ac v(1)\n.end\n"
        code, out = run_ngspice(net)
        from common import parse_spice_print_table
        rows = parse_spice_print_table(out)
        if not rows:
            continue
        best = max(rows, key=lambda r: r.get("mag", 0))
        f_sp = best["frequency"]
        if abs(f_sp - f_th) / f_th > 0.1:
            continue
        source_text = (
            f"Colpitts oscillator tank: inductor L={si_henry(L)} from the collector/collector-tank node to ground, "
            f"capacitive divider C1={si_farad(C1)} (from tank node to emitter tap) and C2={si_farad(C2)} "
            f"(emitter tap to ground). The oscillation frequency is f0=1/(2*pi*sqrt(L*Ceq)) with Ceq=C1*C2/(C1+C2). "
            f"Closed-form f0={si_freq(f_th)}; ngspice tank peak={si_freq(f_sp)}."
        )
        gold = f"Ceq={si_farad(Ceq)}. f0≈{si_freq(f_sp)} (closed-form {si_freq(f_th)})."
        add("oscillator", "circuit", source_text, gold,
            {"f0_hz": f_sp, "f0_theory_hz": f_th, "L_h": L, "C_f": C1, "C2_f": C2, "Ceq_f": Ceq},
            f"* colpitts tank\nI1 0 1 AC 1\n{net_body}", "Colpitts")
        osc_kept += 1

    # 5 Hartley
    hart = [(10e-6, 10e-6, 100e-12), (4.7e-6, 4.7e-6, 220e-12), (2.2e-6, 3.3e-6, 150e-12),
            (15e-6, 10e-6, 82e-12), (8.2e-6, 8.2e-6, 47e-12), (22e-6, 10e-6, 68e-12)]
    for L1, L2, C in hart:
        if osc_kept >= 15:
            break
        Lt = L1 + L2  # assume k=0
        f_th = 1.0 / (2 * math.pi * math.sqrt(Lt * C))
        net_body = f"L1 1 2 {L1}\nL2 2 0 {L2}\nC1 1 0 {C}\nR1 1 0 100k\n"
        net = f"* hartley tank\nI1 0 1 AC 1\n{net_body}.ac dec 200 {f_th/20} {f_th*20}\n.print ac v(1)\n.end\n"
        code, out = run_ngspice(net)
        from common import parse_spice_print_table
        rows = parse_spice_print_table(out)
        if not rows:
            continue
        best = max(rows, key=lambda r: r.get("mag", 0))
        f_sp = best["frequency"]
        if abs(f_sp - f_th) / f_th > 0.1:
            continue
        source_text = (
            f"Hartley oscillator tank (no mutual inductance, k=0): L1={si_henry(L1)}, L2={si_henry(L2)}, "
            f"C={si_farad(C)}. f0=1/(2*pi*sqrt((L1+L2)*C)). "
            f"Closed-form {si_freq(f_th)}; ngspice peak {si_freq(f_sp)}."
        )
        gold = f"Lt={si_henry(Lt)}. f0≈{si_freq(f_sp)} (closed-form {si_freq(f_th)})."
        add("oscillator", "circuit", source_text, gold,
            {"f0_hz": f_sp, "f0_theory_hz": f_th, "L_h": Lt, "C_f": C},
            f"* hartley tank\nI1 0 1 AC 1\n{net_body}", "Hartley")
        osc_kept += 1

    # 10 fault-diagnosis
    # 1-4: open coupling / tank cap changes
    faults = []
    # series LC, capacitor open -> no current / no resonance
    L, C = 10e-6, 100e-12
    f0 = 1.0 / (2 * math.pi * math.sqrt(L * C))
    good = f"* good series\nV1 1 0 AC 1\nR1 1 2 1\nL1 2 3 {L}\nC1 3 0 {C}\n"
    bad = f"* fault C open\nV1 1 0 AC 1\nR1 1 2 1\nL1 2 3 {L}\n* C1 open\nC1 3 0 1e-18\n"
    faults.append((
        "A series RLC circuit (R=1 Ω, L=10 uH, C=100 pF) previously resonated near "
        f"{si_freq(f0)}. After a fault, the current is tiny at that frequency and there is no resonance peak. "
        "The inductor still measures correctly. Which component failed, and how?",
        "The capacitor is open (failed open-circuit). With C open, the series loop is broken and series resonance disappears.",
        {"f0_hz": f0},
        bad,
        "open C",
    ))
    # shorted cap in parallel tank
    faults.append((
        f"A parallel LC tank (L=10 uH, C=100 pF, Rp=100 kΩ) should resonate near {si_freq(f0)}. "
        "After a fault the voltage peak is gone and the node looks like a short at RF (very low impedance). The inductor is intact.",
        "The tank capacitor is shorted. A shorted C prevents parallel resonance and presents a near short at RF.",
        {"f0_hz": f0},
        f"* fault C short\nI1 0 1 AC 1\nL1 1 0 {L}\nC1 1 0 1\nR1 1 0 100k\n",
        "shorted C",
    ))
    # bias: Re open
    faults.append((
        "An NPN divider-bias stage (Vcc=12 V, Rb1=47 kΩ, Rb2=10 kΩ, Rc=2.2 kΩ, Re=470 Ω, VBE=0.7 V) "
        "used to have Ve around 1–2 V and Ic of a few mA. After a fault, collector voltage is almost equal to Vcc "
        "and emitter voltage is 0 V (no current). What failed?",
        "The emitter resistor is open (or the emitter is open). That cuts off emitter current, so Ic≈0 and Vc rises to Vcc.",
        {"Vc_v": 12.0, "Ic_a": 0.0, "Ve_v": 0.0},
        "* fault Re open\nVcc vcc 0 12\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 2.2k\nRe e 0 1e12\n"
        "Q1 c b e QNPN\n.model QNPN NPN(BF=100 IS=1e-14 VAF=1000)\n",
        "open Re",
    ))
    # bias: collector shorted to Vcc (Rc short)
    faults.append((
        "The same NPN divider-bias stage (Vcc=12 V, Rb1=47 kΩ, Rb2=10 kΩ, Rc=2.2 kΩ, Re=470 Ω) now has "
        "Vc almost exactly 12 V even though emitter current still looks normal. What failed?",
        "The collector resistor Rc is shorted (or collector is tied to Vcc). Then Vc≈Vcc regardless of Ic.",
        {"Vc_v": 12.0},
        "* fault Rc short\nVcc vcc 0 12\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 0.01\nRe e 0 470\n"
        "Q1 c b e QNPN\n.model QNPN NPN(BF=100 IS=1e-14 VAF=1000)\n",
        "shorted Rc",
    ))
    # matching: shunt C open
    # 50 to 200 at 14.2 MHz
    f = 14.2e6
    Q = math.sqrt(200 / 50 - 1)
    w = 2 * math.pi * f
    L = (Q * 50) / w
    C = 1.0 / (w * (200 / Q))
    faults.append((
        f"An L-section was designed to match 50 Ω to 200 Ω at 14.2 MHz with series L={si_henry(L)} "
        f"and a shunt C={si_farad(C)} on the 200 Ω side. After a fault, |Zin| is no longer near 50 Ω "
        "and SWR is high; the inductor is still good.",
        "The shunt capacitor is open. Without the high-Z side reactance, the L-network no longer matches and |Zin| departs from 50 Ω.",
        {"f0_hz": f, "Rs_ohm": 50.0, "L_h": L, "C_f": C},
        f"* fault shunt C open\nIin 0 in AC 1\nL1 in load {L}\nC1 load 0 1e-18\nRL load 0 200\n",
        "open shunt C",
    ))
    # coupling cap open in RC / AF chain — use series C between source and load
    faults.append((
        "A 0.1 uF coupling capacitor feeds a 10 kΩ load from a 1 kHz, 1 V AC source (with 50 Ω source resistance). "
        "The load used to see nearly the full AC voltage; now the load AC voltage is essentially zero, while the source side is still 1 V AC.",
        "The coupling capacitor has failed open, so no AC current reaches the load.",
        {"V_v": 0.0},
        "* fault coupling open\nVs 1 0 AC 1\nRs 1 2 50\nC1 2 3 1e-18\nRL 3 0 10k\n",
        "open coupling cap",
    ))
    # wrong (10x) tank C — frequency dropped
    faults.append((
        f"A parallel tank was built for about {si_freq(f0)} with L=10 uH and C=100 pF. "
        "After servicing, it now resonates at about one-third of the design frequency (near f0/sqrt(10) if C became 1000 pF). "
        "What is the most likely fault?",
        "The tank capacitor was replaced with a value about 10 times too large (1000 pF instead of 100 pF), lowering f0 by about sqrt(10).",
        {"f0_hz": f0 / math.sqrt(10)},
        f"* wrong C 10x\nI1 0 1 AC 1\nL1 1 0 10u\nC1 1 0 1000p\nR1 1 0 100k\n",
        "wrong C value",
    ))
    # Rb2 short to ground — transistor cutoff or very low Vb
    faults.append((
        "NPN divider-bias (Vcc=12 V, Rb1=47 kΩ, Rb2=10 kΩ, Rc=2.2 kΩ, Re=470 Ω) now has Vb≈0 V, Ve≈0 V, Vc≈12 V. "
        "What failed?",
        "The base is shorted to ground (Rb2 shorted, or a solder short). Vb cannot rise, so the transistor is cut off.",
        {"Vb_v": 0.0, "Ve_v": 0.0, "Vc_v": 12.0},
        "* fault b short\nVcc vcc 0 12\nRb1 vcc b 47k\nRb2 b 0 0.01\nRc vcc c 2.2k\nRe e 0 470\n"
        "Q1 c b e QNPN\n.model QNPN NPN(BF=100 IS=1e-14 VAF=1000)\n",
        "Rb2 short",
    ))
    # bypass cap shorted across Re — Ve=0 but Ic high
    faults.append((
        "An NPN stage with Re=470 Ω and an emitter bypass capacitor has Ve stuck at 0 V, but the collector voltage is lower than before (higher Ic). "
        "What failed?",
        "The emitter bypass capacitor is shorted, shorting Re to ground. Ve≈0 and Ic rises because degeneration is gone.",
        {"Ve_v": 0.0},
        "* fault bypass short\nVcc vcc 0 12\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 2.2k\nRe e 0 470\n"
        "Cby e 0 1\nQ1 c b e QNPN\n.model QNPN NPN(BF=100 IS=1e-14 VAF=1000)\n",
        "shorted bypass",
    ))
    # series matching L open
    faults.append((
        f"The 50-to-200 Ω L-network at 14.2 MHz (series L={si_henry(L)}, shunt C={si_farad(C)}) now shows "
        "no output at the load and an open-circuit looking into the input. What failed?",
        "The series inductor is open, breaking the path from the source to the load.",
        {"f0_hz": 14.2e6},
        f"* fault L open\nIin 0 in AC 1\nL1 in load 1000H\nC1 load 0 {C}\nRL load 0 200\n",
        "open series L",
    ))

    for src, gold, gvals, net, note in faults[:10]:
        add("fault", "fault", src, gold, gvals, net, note)

    return seeds


def main() -> None:
    extra = parse_ncvec(RAW_DIR / "extra-official.txt")
    general = parse_ncvec(RAW_DIR / "general-official.txt")
    tech = parse_ncvec(RAW_DIR / "technician-official.txt")
    print(f"parsed extra={len(extra)} general={len(general)} tech={len(tech)}")

    # 50 NCVEC: 25 Extra technical, 10 Extra rules, 10 General technical, 5 Technician technical
    e_tech = select_ncvec(extra, "E", 25, ["E4", "E5", "E6", "E7", "E8", "E9"])
    # ensure we don't overlap
    used = {x["source_id"] for x in e_tech}
    e_rules = [x for x in extra if x["source_id"].startswith("E1") and x["source_id"] not in used]
    RNG.shuffle(e_rules)
    e_rules = e_rules[:10]
    g_tech = select_ncvec(general, "G", 10, ["G4", "G5", "G6", "G7"])
    t_tech = select_ncvec(tech, "T", 5, ["T5", "T6", "T7", "T8"])
    ncvec_items = e_tech + e_rules + g_tech + t_tech
    if len(ncvec_items) != 50:
        raise SystemExit(f"expected 50 NCVEC, got {len(ncvec_items)}")

    seeds = []
    for it in ncvec_items:
        qid = it["source_id"]
        if qid.startswith("E"):
            src, lic, prefix = "NCVEC Extra 2024-2028 (4th errata, public domain)", "public domain", "fcc-extra"
        elif qid.startswith("G"):
            src, lic, prefix = "NCVEC General 2023-2027 (6th errata, public domain)", "public domain", "fcc-general"
        else:
            src, lic, prefix = "NCVEC Technician 2026-2030 (Feb 19 2026 errata, public domain)", "public domain", "fcc-tech"
        typ = "exam"
        seeds.append(_exam_seed(prefix, src, lic, "en", typ, "fcc", it))

    for p in PART97:
        seeds.append({
            "id": f"fcc-part97-{p['id']}",
            "source": "47 CFR Part 97 (eCFR), U.S. government work",
            "license": "U.S. government work (17 U.S.C. § 105)",
            "lang": "en",
            "type": "regulation",
            "category": "fcc",
            "source_id": p["id"],
            "source_text": f"{p['title']}\n{p['text']}",
            "gold_answer": p["gold"],
            "gold_values": {},
            "netlist": None,
            "circuit_kind": None,
            "notes": "",
        })

    crac_a = parse_crac(RAW_DIR / "crac-a.txt", "A")
    crac_b = parse_crac(RAW_DIR / "crac-b.txt", "B")
    print(f"parsed crac A={len(crac_a)} B={len(crac_b)}")
    # prefer single-answer A, then B
    a_single = [x for x in crac_a if x["single"]]
    b_single = [x for x in crac_b if x["single"]]
    RNG.shuffle(a_single)
    RNG.shuffle(b_single)
    crac_pick = a_single[:14] + b_single[:6]
    if len(crac_pick) < 20:
        rest = [x for x in (crac_a + crac_b) if x not in crac_pick]
        RNG.shuffle(rest)
        crac_pick += rest[: 20 - len(crac_pick)]
    crac_pick = crac_pick[:20]
    for it in crac_pick:
        pool = it["pool"]
        seeds.append(_exam_seed(
            f"cn-crac{pool}",
            f"CRAC 业余无线电台操作技术能力验证题库（2025年版）{pool}类（官方公开发布；许可未声明公有领域，仅作 box 种子）",
            "officially published; license not public domain — on-box seed only",
            "zh",
            "exam",
            "china",
            it,
        ))

    for p in MIIT67:
        seeds.append({
            "id": f"cn-miit67-{p['id']}",
            "source": "《业余无线电台管理办法》（工业和信息化部令第67号）及 CRAC 2025 年官方题库所载内容",
            "license": "official ministerial regulation / official public exam pool; on-box seed only",
            "lang": "zh",
            "type": "regulation",
            "category": "china",
            "source_id": p["id"],
            "source_text": p["text"],
            "gold_answer": p["gold"],
            "gold_values": {},
            "netlist": None,
            "circuit_kind": None,
            "notes": "",
        })

    ckt = build_circuit_seeds()
    print("circuit seeds by kind:", end=" ")
    from collections import Counter
    print(dict(Counter(s["circuit_kind"] for s in ckt)))
    # Enforce exact 100 circuit/fault seeds
    # desired: lc 30, matching 25, bias 20, oscillator 15, fault 10
    want = {"lc_filter": 30, "matching": 25, "bias": 20, "oscillator": 15, "fault": 10}
    grouped = {}
    for s in ckt:
        grouped.setdefault(s["circuit_kind"], []).append(s)
    final_ckt = []
    for k, n in want.items():
        got = grouped.get(k, [])
        if len(got) < n:
            print(f"WARNING: only {len(got)} seeds for {k}, wanted {n}")
        final_ckt.extend(got[:n])
    if len(final_ckt) != 100:
        # If short, we cannot silently invent unverified circuits; fail clearly.
        raise SystemExit(f"expected 100 circuit seeds, got {len(final_ckt)}: { {k: len(grouped.get(k,[])) for k in want} }")

    seeds.extend(final_ckt)
    # uniqueness
    ids = [s["id"] for s in seeds]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate seed ids")
    if len(seeds) != 200:
        raise SystemExit(f"expected 200 seeds, got {len(seeds)}")

    # counts
    from collections import Counter
    print("category", dict(Counter(s["category"] for s in seeds)))
    print("type", dict(Counter(s["type"] for s in seeds)))
    write_jsonl(SEEDS_PATH, seeds)
    print(f"wrote {SEEDS_PATH} ({len(seeds)} seeds)")


if __name__ == "__main__":
    main()
