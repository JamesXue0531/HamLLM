"""Offline tests for §14 Chinese CRAC + regulation corpus pipeline and multi-choice LoRA format."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_cn_seeds as bcs  # noqa: E402
import common  # noqa: E402
import holdout  # noqa: E402
import lora_format as lf  # noqa: E402
import run_cn_corpus as rcc  # noqa: E402

CN_SEEDS = ROOT / "data/seeds/cn_crac.jsonl"
CN_MANIFEST = ROOT / "data/seeds/cn_crac_manifest.json"
CRAC_RAW = ROOT / "data/raw/crac-all.txt"


def _sample_single_seed() -> dict:
    return {
        "id": "cn-crac-MC1-0003",
        "source": "CRAC 2025",
        "lang": "zh",
        "type": "exam",
        "category": "china",
        "pool": "crac-2025",
        "source_id": "MC1-0003",
        "multi": False,
        "source_text": (
            "官方题目 MC1-0003（适用类别：A/B/C；大纲小节：1.1.1；单选题）\n"
            "题干：我国依法负责对业余无线电台实施监督管理的机构是：\n"
            "A. 国家无线电管理机构和省、自治区、直辖市无线电管理机构\n"
            "B. 民间协会\n"
            "C. 体育部门\n"
            "D. 公安部门\n"
            "正确答案：A. 国家无线电管理机构和省、自治区、直辖市无线电管理机构"
        ),
        "gold_answer": "A. 国家无线电管理机构和省、自治区、直辖市无线电管理机构",
    }


def _sample_multi_seed() -> dict:
    return {
        "id": "cn-crac-MC2-0001",
        "source": "CRAC 2025",
        "lang": "zh",
        "type": "exam",
        "category": "china",
        "pool": "crac-2025",
        "source_id": "MC2-0001",
        "multi": True,
        "source_text": (
            "官方题目 MC2-0001（适用类别：A/B/C；大纲小节：1.1.1；多选题）\n"
            "题干：我国专门针对无线电管理的行政法规及其制定机构是：\n"
            "A. 《中华人民共和国无线电管理条例》\n"
            "B. 《中华人民共和国无线电管理办法》\n"
            "C. 国务院和中央军委\n"
            "D. 工业和信息化部\n"
            "正确答案：AC。A. 《中华人民共和国无线电管理条例》；C. 国务院和中央军委"
        ),
        "gold_answer": "AC。A. 《中华人民共和国无线电管理条例》；C. 国务院和中央军委",
    }


def test_parse_crac_seed_and_record_to_messages_single_and_multi():
    single = _sample_single_seed()
    multi = _sample_multi_seed()
    seeds = {single["id"]: single, multi["id"]: multi}

    stem1, ch1, key1 = lf.parse_crac_seed(single)
    assert "监督管理" in stem1 and len(ch1) == 4 and key1 == "A"
    m1 = lf.record_to_messages(
        {
            "id": "cn-crac-MC1-0003-flash-open",
            "seed_id": single["id"],
            "type": "exam",
            "question": "我国依法监督管理业余无线电台的机构是什么？",
            "answer": "A",
            "explanation": "适用 A/B/C 类。正确选项为 A，由无线电管理机构依法实施监督管理。",
            "verdicts": {"gold_match": True},
        },
        seeds,
    )
    assert lf.INSTRUCTION_SINGLE[:20] in m1[1]["content"]
    got_k1 = lf.extract_letters(m1[2]["content"])
    assert len(got_k1) == 1 and got_k1 in "ABCD"
    assert m1[2]["content"].startswith(f"Answer: {got_k1}\n\n")
    assert f"{got_k1}. 国家无线电管理机构和省、自治区、直辖市无线电管理机构" in m1[1]["content"]
    assert "适用 A/B/C 类" in m1[2]["content"]
    assert f"正确选项为 {got_k1}" in m1[2]["content"]

    stem2, ch2, key2 = lf.parse_crac_seed(multi)
    assert "行政法规" in stem2 and len(ch2) == 4 and key2 == "AC"
    m2 = lf.record_to_messages(
        {
            "id": "cn-crac-MC2-0001-flash-open",
            "seed_id": multi["id"],
            "type": "exam",
            "question": "我国无线电管理的专门行政法规及制定主体有哪些？",
            "answer": "AC",
            "explanation": "《条例》对应选项 A，制定机构对应选项 C，组合为 A+C=AC。",
            "verdicts": {"gold_match": True},
        },
        seeds,
    )
    assert lf.INSTRUCTION_MULTI in m2[1]["content"]
    got_k2 = lf.extract_letters(m2[2]["content"])
    assert len(got_k2) == 2 and "".join(sorted(got_k2)) == got_k2
    assert m2[2]["content"].startswith(f"Answer: {got_k2}\n\n")
    assert f"={got_k2}" in m2[2]["content"]
    # Verify the two remapped letters in the prompt actually point to the two gold texts
    gold_texts = {"《中华人民共和国无线电管理条例》", "国务院和中央军委"}
    shown_gold = set()
    for letter in got_k2:
        for line in m2[1]["content"].splitlines():
            if line.startswith(f"{letter}. "):
                shown_gold.add(line[3:].strip())
    assert shown_gold == gold_texts


def test_parse_html_articles_synthetic():
    html = """
    <html><body>
      <script>ignore_me();</script>
      <h1>测试办法</h1>
      <p>第一章 总则</p>
      <p>第一条</p><p>第一条第一款内容。</p>
      <p>第二章 管理</p>
      <p>第二条</p><p>第二条第一款。</p><p>第二条第二款。</p>
      <p>第五十八条</p><p>自施行之日起废止旧办法。</p>
      <p>附件：1. 申请表</p><p>不应收入正文的内容</p>
    </body></html>
    """
    arts = bcs.parse_html_articles(html)
    assert [a["number"] for a in arts] == [1, 2, 58]
    assert arts[0]["text"] == "第一条第一款内容。"
    assert "第二条第二款" in arts[1]["text"]
    assert "不应收入正文" not in arts[2]["text"]


def test_gold_agrees_chinese_multi_choice_strict():
    multi = _sample_multi_seed()
    assert common.gold_agrees(multi, "AC", "《条例》由国务院和中央军委制定。") is True
    assert common.gold_agrees(multi, "A、C", "") is True
    assert common.gold_agrees(multi, "Answer: C and A", "") is True
    # Subset or wrong multi-answer must fail even if one option's Chinese text appears
    assert common.gold_agrees(multi, "A", "A. 《中华人民共和国无线电管理条例》") is False
    assert common.gold_agrees(multi, "A. 《中华人民共和国无线电管理条例》", "") is False
    assert common.gold_agrees(multi, "ABD", "") is False
    # Prose paraphrase mentioning both gold options passes
    assert common.gold_agrees(
        multi,
        "《中华人民共和国无线电管理条例》，制定机构为国务院和中央军委。",
        "",
    ) is True


def test_cn_manifest_is_ids_and_metadata_only():
    if not CN_MANIFEST.exists():
        pytest.skip("cn_crac_manifest.json not yet built")
    text = CN_MANIFEST.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["counts"]["crac_exam_total"] == 1375
    assert data["counts"]["crac_single"] == 1123
    assert data["counts"]["crac_multi"] == 252
    assert data["counts"]["crac_class_counts"] == {"A": 683, "B": 1143, "C": 1282}
    assert data["counts"]["regulation_by_pool"]["cn-miit67"] == 58
    # Manifest must never store CRAC exam stems or option choices.
    assert "题干：" not in text
    assert "[Q]" not in text
    if CRAC_RAW.exists():
        raw_items = holdout.parse_crac_raw(CRAC_RAW)
        sample_stem, sample_choices = raw_items["MC1-0003"]
        assert sample_stem not in text
        assert sample_choices[0] not in text


@pytest.mark.skipif(not CN_SEEDS.exists(), reason="gitignored cn_crac.jsonl absent")
def test_cn_seeds_counts_and_closed_mix():
    seeds = holdout.load_jsonl(CN_SEEDS)
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))
    exam = [s for s in seeds if s["type"] == "exam"]
    regs = [s for s in seeds if s["type"] == "regulation"]
    assert len(exam) == 1375
    assert sum(1 for s in exam if not s["multi"]) == 1123
    assert sum(1 for s in exam if s["multi"]) == 252
    assert sum(1 for s in exam if "A" in s["classes"]) == 683
    assert sum(1 for s in exam if "B" in s["classes"]) == 1143
    assert sum(1 for s in exam if "C" in s["classes"]) == 1282
    assert sum(1 for s in regs if s["pool"] == "cn-miit67") == 58
    assert sum(1 for s in regs if s["pool"] == "cn-order672") == 20
    assert sum(1 for s in regs if s["pool"] == "cn-order62") == 4

    c1 = rcc.pick_closed_seeds(seeds, 80)
    c2 = rcc.pick_closed_seeds(seeds, 80)
    assert [s["id"] for s in c1] == [s["id"] for s in c2]
    assert len(c1) == 80
    assert sum(1 for s in c1 if s["type"] == "regulation") == 25
    assert sum(1 for s in c1 if s.get("multi")) == 20


def test_run_cn_corpus_dry_run_and_cap_offline(monkeypatch, capsys):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    if CN_SEEDS.exists():
        rc = rcc.main(["--dry-run"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["dry_run"] is True
        assert out["n_exam"] == 1375 and out["n_closed"] == 80
    with pytest.raises(SystemExit):
        rcc.parse_args(["--cap-cny", "13.0"])


def test_run_cn_corpus_assemble_offline():
    reg_seed = {
        "id": "cn-miit67-art03",
        "source": "《业余无线电台管理办法》（工信部令第67号）",
        "lang": "zh",
        "type": "regulation",
        "category": "china",
        "pool": "cn-miit67",
        "source_id": "miit67-art03",
        "heading": "《业余无线电台管理办法》（工信部令第67号）第三条",
        "source_text": "业余无线电台只能用于相互通信、技术研究和自我训练，不得用于谋取商业利益。",
        "gold_answer": "业余无线电台只能用于相互通信、技术研究和自我训练，不得用于谋取商业利益。",
    }
    judge_ok = {"fabrication": False, "steps": [{"step": "核心用途合规", "verdict": "pass", "reason": "一致"}]}
    rec = rcc.assemble(
        reg_seed,
        {
            "question": "业余无线电台可以用于哪些用途？",
            "answer": "只能用于相互通信、技术研究和自我训练，不得用于谋取商业利益。",
            "explanation": "依据《业余无线电台管理办法》第三条，业余台禁止商业牟利。",
        },
        judge_ok,
        "open",
        100.0,
        120.0,
    )
    assert rec["verified"] is True
    assert rec["pool"] == "cn-miit67"
