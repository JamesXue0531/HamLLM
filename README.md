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

脚本：`scripts/lora_format.py`（训练和评测共用的提示词格式与严格字母解析）、`lora_train.py`、`lora_eval.py`、`lora_guards.py`、`lora_watchdog.py`（独立关机看门狗）、`lora_pipeline.py`（整个 GPU 会话：看门狗 → 查重 → 训练 → 评测 → 关机）、`autodl_shutdown_check.sh`（无卡模式关机实测）。完整规则见 `PLAN.md` §16。开机时间必须带时区，费用上限不能超过 ¥60；**开 GPU 之前先在无卡模式做一次关机实测**。评测按 Technician / General / Extra / CRAC 分别报告，**CRAC 是中文题库，本次训练只有英文语料。** 测试：`.venv/bin/python -m pytest -q`（无 GPU、不联网）；CPU 冒烟测试见 §16.6。训练文件 `data/train/*.jsonl` 不入库（已加入 `.gitignore`），用 `python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl` 重新生成，再跑 `python scripts/holdout.py check`。

第一次上 GPU：把模型放到仓库根目录的 `Qwen/Qwen3-8B/`（已 gitignore），设 `HF_HUB_OFFLINE=1`，先跑 `python scripts/lora_pipeline.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B` 试跑两步（不评测、不关机），再去掉 `--smoke-steps` 正式开训。不要把 `--smoke-steps` 误用成以前那种“pipeline 不认这个参数”的写法；现在 pipeline 会把它传给 `lora_train.py`。只用训练脚本也可以：`python scripts/lora_train.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B`（GPU 上默认不关机，除非显式 `--poweroff-on-exit yes`）。

Scripts: `scripts/lora_format.py` (shared train/eval prompt format and strict letter parsing), `lora_train.py`, `lora_eval.py`, `lora_guards.py`, `lora_watchdog.py` (independent power-off watchdog), `lora_pipeline.py` (whole GPU session: watchdog → holdout check → train → eval → power off), `autodl_shutdown_check.sh` (no-GPU-mode shutdown dry-run). Rules in `PLAN.md` §16. Start times need a timezone; the cap can never exceed ¥60; **do the no-GPU shutdown dry-run before any GPU session**. Eval reports per pool; CRAC is Chinese, training is English-only. Tests: `.venv/bin/python -m pytest -q`; CPU smoke test in §16.6. Training exports `data/train/*.jsonl` are gitignored; regenerate with `python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl`, then run `python scripts/holdout.py check`.

First GPU session: put the weights at `Qwen/Qwen3-8B/` in the repo root (gitignored), set `HF_HUB_OFFLINE=1`, run `python scripts/lora_pipeline.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B` (two Unsloth steps, no eval, no power-off), then drop `--smoke-steps` for the real run. `lora_pipeline.py` now accepts and forwards `--smoke-steps`; it used to reject the flag. The trainer alone also works: `python scripts/lora_train.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B` (does not power off on GPU unless `--poweroff-on-exit yes`).
