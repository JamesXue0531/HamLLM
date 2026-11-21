# HamLLM

业余无线电专用语言模型的语料试点（CPT → SFT → DPO，基座预定 Qwen3 8B）。本仓库是**私有**试点代码与核验结果，不是训练权重。

A ham-radio-only language-model corpus pilot (CPT → SFT → DPO; planned base Qwen3 8B). This **private** repo holds pilot code and verification results, not trained weights.

## 规则 / Rules

1. **先有正确答案，再写讲解。** 金标准只来自官方题库答案、正式法规，或 Python / ngspice 计算结果。模型不得自行发明问答。
   **Known-correct answers first.** Gold comes only from an official pool key, enacted regulation, or a Python / ngspice result. The model must not invent Q+A.
2. **评委只打逐步分，总分由脚本计算。** 模型输出每一步的 pass/fail 与原因，不再写总判（已在 `compute_script_verdict` 中落地）。
   **The script computes the final verdict** from per-step pass/fail + reason. The model must not write an overall verdict (implemented in `compute_script_verdict`).

## 第二轮摘要 / Round-2 snapshot

闭卷 `deepseek-flash` 只看答案字段：**70%**（35/50）。最弱的是**中国规章**与**振荡器**。详见 `RESULTS.md` 与 `PLAN.md`。

Closed-book `deepseek-flash`, answer field only: **70%** (35/50). Weakest areas: **China regulations** and **oscillators**. See `RESULTS.md` and `PLAN.md`.

## 本地运行 / Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入 DEEPSEEK_API_KEY，切勿提交 .env
# export DEEPSEEK_API_KEY=...   # 或只放环境变量，不要写入仓库
pytest -q
```

密钥只从环境变量 `DEEPSEEK_API_KEY` 读取，禁止写入仓库、日志或 JSONL。生成必须在 DeepSeek **非高峰**窗口，并关闭思考模式。官方题库原文在 `data/raw/`（已 gitignore），不要公开发布 CRAC 题干全文。

The API key is read only from `DEEPSEEK_API_KEY`. Never commit it, log it, or write it into JSONL. Generation must be off-peak, with thinking disabled. Official pool PDFs live in `data/raw/` (gitignored); do not republish CRAC item text.

## 布局 / Layout

- `PLAN.md` — 方案与规则 / plan and standing rules
- `RESULTS.md` — 第一、二轮结果 / Round-1 and Round-2 results
- `scripts/` — 种子、生成、严格重算 / seeds, generation, strict checks
- `tests/` — 自动化测试 / automated tests
- `data/seeds/` — 200 条种子 / 200 seeds
- `data/verified/` — 核验后的 JSONL（小文件） / verified JSONL (small files)

## 第一次 LoRA 试训 / First LoRA trial

脚本在 `scripts/lora_train.py`、`scripts/lora_eval.py`、`scripts/lora_guards.py`。完整规则见 `PLAN.md` §16。训练只读 `data/train/`；开训前必须 `python scripts/holdout.py check` 通过；按实例开机时间以 ¥6.8/小时计费，在 ¥60 硬顶前保存 adapter 并关机。评测必须在同一 281 题留出集、同一解码设置下，分别给出 Technician / General / Extra / CRAC 的基座与 adapter 准确率（不得只报总分）。**CRAC 是中文题库，本次训练只有英文语料。** 单元测试：`pytest tests/test_lora_guards.py`（无 GPU、不联网）。

Scripts: `scripts/lora_train.py`, `scripts/lora_eval.py`, `scripts/lora_guards.py`. Full rules in `PLAN.md` §16. Training reads only `data/train/`; `holdout.py check` must pass first; cost is ¥6.8/h from instance start, with a save-and-power-off before the ¥60 cap. Eval reports base vs adapter accuracy **per pool** on the same 281 items and decoding. CRAC is Chinese; training is English-only. Tests: `pytest tests/test_lora_guards.py` (no GPU, no network).
