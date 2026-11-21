# HamLLM 语料试点方案 / Corpus Pilot Plan

**状态 Status：** 已批准。第一、二轮试点已跑完（见 `RESULTS.md`）。本文件记录现行规则与第二轮结论。评委总分已改由脚本根据逐步 JSON 计算（见 `compute_script_verdict`）；模型写的总判被忽略。
**Status:** Approved. Rounds 1 and 2 of the pilot are done (see `RESULTS.md`). This file records the standing rules and Round-2 findings. The overall judge verdict is now computed by the script from per-step JSON (`compute_script_verdict`); any overall verdict the model writes is ignored.

**日期 Date：** 2026-11-20（America/New_York）
**试点范围 Scope：** 仅 DeepSeek（不用百炼 / Qwen）。基座仍定为后续训练用的 Qwen3 8B（CPT → SFT → DPO），本步只比较生成质量。
**Scope:** DeepSeek only (no Bailian / Qwen). The eventual training base remains Qwen3 8B (CPT → SFT → DPO); this step only compares generation quality.

---

## 1. 目标 / Goal

用同一组 200 条种子，分别让 `deepseek-flash` 和 `deepseek-v4-pro` 生成问答，再交叉核验、用 Python 重算数值、用 ngspice 核对电路，输出 JSONL 和对比表（正确率、编造率、核验通过率、每千条成本、时延），据此选定后续大规模生成用的模型。

Generate Q&A from the same 200 seeds with `deepseek-flash` and `deepseek-v4-pro`, then cross-check, recompute numeric answers in Python, and verify circuits with ngspice. Emit JSONL plus a comparison table (accuracy, fabrication rate, verification pass rate, cost per 1k items, latency) to choose the generator for the full corpus.

---

---

## 1.1 两条硬规则 / Two standing rules

**(a) 生成必须从已知正确答案出发。** 每条语料的标准答案只能来自：官方题库答案、正式法规条文，或 Python / ngspice 算出的结果。模型只负责把已知正确答案写成教学讲解（题目可以改写，但不得改答案）。**禁止**让模型凭空发明问答或自拟数值/条款后再“讲解”。
**(a) Generation must always start from a known-correct answer.** Gold may only come from an official pool key, enacted regulation text, or a Python / ngspice result. The model only writes a teaching explanation of that gold (it may paraphrase the question, but must not change the answer). It must **never** invent a Q+A pair or make up values / rule citations and then “explain” them.

**(b) 总分由脚本根据逐步结果计算，模型不再写总判。** 评委模型只输出结构化逐步 JSON，每一步含 `verdict: pass|fail` 与简短 `reason`。脚本根据这些逐步结果计算最终结论（任一步失败则总分失败等）。模型不得再输出 `verdict` / `final_correct` 一类总判字段，以免出现“逐步全过、总判却是 fail”的不一致（第二轮已见到）。本条已在 `scripts/common.py` 的 `compute_script_verdict` 中实现，并由 `run_pilot.py` / `run_round2.py` / `reverify.py` 调用。
**(b) The final verdict is computed by the script from per-step structured judge results.** The judge model outputs only structured per-step JSON: each step has `verdict: pass|fail` and a short `reason`. The script derives the overall result from those steps (for example, any failed step means an overall fail). The model must no longer write an overall `verdict` / `final_correct` field, which in Round 2 already produced inconsistencies (all steps pass, overall fail). This is implemented in `compute_script_verdict` (`scripts/common.py`) and used by `run_pilot.py` / `run_round2.py` / `reverify.py`.


## 2. 样本构成 / Sample mix（共 200 条 / 200 items）

| 数量 Qty | 类型 Type | 构成 Breakdown |
| ---: | --- | --- |
| 70 | 美国题库与法规 US pool / rules | 约 50 条 NCVEC 题库（Technician / General / Extra，偏技术与 Extra），约 20 条 47 CFR Part 97。~50 NCVEC pool items (Tech / General / Extra, weighted to technical and Extra), ~20 from 47 CFR Part 97. |
| 30 | 中国题库与法规 CN pool / rules | 约 20 条 CRAC《2025 年版》A/B 类公开题，约 10 条《业余无线电台管理办法》（工信部令第 67 号）。~20 items from the public CRAC 2025 A/B pools, ~10 from MIIT Order No. 67. |
| 100 | 电路 Circuits | LC 滤波器 ~30，L 型 / π 型匹配 ~25，偏置 ~20，振荡器 ~15，故障排查 ~10。~30 LC filters, ~25 L / π matching networks, ~20 bias circuits, ~15 oscillators, ~10 fault-diagnosis items. |

考试类种子用于生成讲解型问答（可改写题目，不只是抄选项），**答案必须是官方题库或法规中的已知正确答案**。电路类先由 Python 随机出网表，用 ngspice / 闭合公式算出标准答案，再让模型根据该标准答案写题目与讲解。模型不得自拟答案。

Exam seeds produce teaching-style Q&A (paraphrase the question; do not merely copy multiple-choice options), and **the answer must be the known-correct official pool or regulation key**. For circuits, Python first samples a netlist and ngspice / closed-form math computes the gold; the model then writes the question and explanation from that gold. The model must not invent the answer.

---

## 3. 来源与许可 / Sources and licenses

| 来源 Source | URL | 许可 License |
| --- | --- | --- |
| NCVEC 题库 Question pools（Technician 2026–2030, General 2023–2027, Extra 2024–2028，用含最新勘误的版本 / use the latest-errata releases） | https://ncvec.org/index.php/2026-2030-technician-question-pool · https://www.ncvec.org/index.php/2023-2027-general-question-pool-release · https://ncvec.org/index.php/2024-2028-extra-class-question-pool-release | NCVEC 明确放入公有领域 / Explicitly released into the public domain. |
| 47 CFR Part 97 | https://www.ecfr.gov/current/title-47/chapter-I/subchapter-D/part-97 | 美国联邦政府作品，不适用版权 / U.S. federal government work (17 U.S.C. § 105). |
| CRAC《业余无线电台操作技术能力验证题库（2025 年版）》 | https://www.crac.org.cn/?p=1287（启用通知 / release notice: https://www.crac.org.cn/?p=1170） | 受工信部委托向社会公开发布，**未声明公有领域或 CC 许可**。试点仅在 box 上作种子，不把官方题库原文公开发布；扩大规模前须再确认。Officially published for public download under MIIT authorization; **no public-domain or CC license found**. Use as on-box seeds only; do not republish the official pool verbatim; reconfirm before scale-up. |
| 《业余无线电台管理办法》（工信部令第 67 号） | https://www.gov.cn/gongbao/2024/issue_11286/202404/content_6945591.html | 正式公布的部门规章，可引用；扩大规模前核对转载要求。Official ministerial regulation; citation is appropriate; recheck republication rules before scale-up. |
| *Lessons in Electric Circuits*（Tony R. Kuphaldt） | https://www.ibiblio.org/kuphaldt/electricCircuits/ | **CC BY**（见 https://www.ibiblio.org/kuphaldt/electricCircuits/DC/DC_A3.html）。使用时署名。**CC BY**; give attribution. |

本试点不使用 ADI / TI 应用笔记，也不使用许可证未核清的 KiCad / uBITX 工程。James 的个人日志不进入本步（避免把私人内容送进第三方 API）。

This pilot will not use ADI / TI app notes, or KiCad / uBITX projects whose licenses are not yet cleared. James’s personal logs are out of scope here (do not send private content to a third-party API).

---

## 4. 流水线 / Pipeline（批准后由程序专家实现 / implemented by 程序专家 after approval）

1. 编写 200 条种子（`id`、来源、原文要点），电路种子含待仿真的网表参数。Build 200 seeds (`id`, source, source points); circuit seeds include netlist parameters.
2. **在已知正确答案上生成讲解**（选定生成模型，目前为 `deepseek-flash`）。提示中必须给出金标准（官方答案、法规要点或 Python/ngspice 结果）。JSON：`question`、`answer`、`explanation`，电路题另加 `netlist`。模型不得离开金标准自编问答。Generate the explanation from a known-correct answer (chosen generator: `deepseek-flash`). The prompt must include the gold (official key, regulation point, or Python/ngspice result). JSON: `question`, `answer`, `explanation`, plus `netlist` for circuit items. The model must not invent Q+A away from the gold.
3. **逐步核验：** 评委模型（目前为 `deepseek-v4-pro`）只输出每一步的 `pass|fail` 与原因；**最终结论由脚本根据逐步结果计算**，模型不写总判。另用 Python 重算与 ngspice 核对。Step-by-step judging: the judge model (`deepseek-v4-pro`) emits only per-step `pass|fail` plus a reason; **the script computes the final verdict from those steps**, and the model does not write an overall verdict. Python recomputation and ngspice remain authoritative.
4. **Python 重算** 所有含数值的答案（频率、电抗、驻波比、偏置电流等）。Recompute every numeric answer in Python (frequency, reactance, SWR, bias current, etc.).
5. **ngspice** 仿真电路网表，频响 / 阻抗 / 电流与答案对不上则判不通过。Simulate circuit netlists with ngspice; fail the item if frequency response, impedance, or current does not match the answer.
6. 写出 JSONL 与对比报告。不训练、不合并到主分支、不部署。Write JSONL and the comparison report. No training, no merge to main, no deploy.

**API：** `https://api.deepseek.com`（OpenAI 兼容）。密钥只读环境变量 `DEEPSEEK_API_KEY`，禁止打印、写入文件、日志或 JSONL。
**API:** `https://api.deepseek.com` (OpenAI-compatible). Read the key only from `DEEPSEEK_API_KEY`. Never print it or write it to files, logs, or JSONL.

**思考模式 Thinking mode：** 默认开启且按输出计价，全量开启会超预算。主跑使用非思考模式：`extra_body={"thinking": {"type": "disabled"}}` 或 `reasoning_effort="none"`（见 https://api-docs.deepseek.com/guides/thinking_mode/）。若预算有余，可再对 20 条电路题做思考模式对照。限制 `max_tokens`，限制并发，失败重试。
Thinking is **on by default** and billed as output, so a full thinking run would blow the budget. The main run uses non-thinking mode: `extra_body={"thinking": {"type": "disabled"}}` or `reasoning_effort="none"` (see the guide above). If budget remains, optionally compare thinking mode on 20 circuit items. Cap `max_tokens`, limit concurrency, and retry failures.

**运行窗口 Run window：** 必须在 **非高峰** 计费。高峰为周一至周五（中国法定节假日除外）UTC 01:00–04:00 与 06:00–10:00（北京时间 09:00–12:00、14:00–18:00；美洲东部 20:00–23:00 与次日 01:00–05:00）。周末与中国法定节假日全天非高峰。美东日间工作时间多为非高峰，适合跑。
Run **off-peak only**. Peak hours are Monday–Friday except Chinese public holidays, 01:00–04:00 and 06:00–10:00 UTC (Beijing 09:00–12:00 and 14:00–18:00; America/New_York 20:00–23:00 and 01:00–05:00). Weekends and Chinese public holidays are off-peak all day. US Eastern daytime on weekdays is mostly off-peak and is a good window.

---

## 5. 输出格式 / JSONL schema

每条生成结果一行，字段如下 / one record per generation, fields:

```json
{
  "id": "fcc-extra-E5C07-flash",
  "seed_id": "fcc-extra-E5C07",
  "source": "NCVEC Extra 2024-2028",
  "lang": "en",
  "type": "exam|regulation|circuit|fault",
  "question": "...",
  "answer": "...",
  "explanation": "...",
  "netlist": "optional SPICE netlist or null",
  "generator_model": "deepseek-flash",
  "verdicts": {
    "cross_model": "pass|fail|unsure",
    "cross_model_by": "deepseek-v4-pro",
    "python": "pass|fail|na",
    "spice": "pass|fail|na",
    "notes": ""
  },
  "verified": true
}
```

`verdicts.cross_model` 的总分必须由脚本根据评委返回的逐步 `steps[].verdict` 计算，而不是采用模型自己写的总判（已由 `compute_script_verdict` 实现）。`verified == true` 仅当适用的 Python / ngspice 核验通过，且脚本计算的交叉核验不是 `fail`。报告中的时延与费用按模型汇总，不写入含密钥的原始响应。
The overall `verdicts.cross_model` value must be computed by the script from the judge’s per-step `steps[].verdict` fields, not taken from a model-written overall verdict (implemented by `compute_script_verdict`). `verified` is true only when applicable Python / ngspice checks pass and the script-computed cross-check is not `fail`. Latency and cost are aggregated per model in the report; raw API payloads that could contain secrets are not stored.

---

## 6. 指标与费用 / Metrics and cost

**指标 Metrics：** 正确率（与标准答案或仿真一致的比例）；编造率（无依据的法规条款、元件值或公式）；核验通过率（`verified == true`）；每千条成本；P50 / P95 时延。flash 与 v4-pro 分列，并按 exam / regulation / circuit 分组。
**Metrics:** accuracy (match to gold or simulation); fabrication rate (unsupported rule cites, component values, or formulas); verification pass rate (`verified == true`); cost per 1k items; P50 / P95 latency. Report flash and v4-pro separately, split by exam / regulation / circuit.

**已核实的模型与标价（2026-11-20，来源 / source: https://api-docs.deepseek.com/quick_start/pricing/；`GET /models` 仅返回以下两个 id）：**
**Verified model ids and prices (2026-11-20):** `GET https://api.deepseek.com/models` returned only `deepseek-flash` and `deepseek-v4-pro`. Prices are USD per 1M tokens.

| 模型 Model | 非高峰输入（未命中缓存）Off-peak input (cache miss) | 非高峰输出 Off-peak output | 高峰 Peak（均为 2 倍 / 2×） |
| --- | ---: | ---: | --- |
| `deepseek-flash`（DeepSeek-V4.1-Flash-1017） | $0.15 | $0.60 | $0.30 / $1.20 |
| `deepseek-v4-pro`（DeepSeek-V4-Pro-0813） | $0.66 | $1.98 | $1.32 / $3.96 |

（缓存命中更低：非高峰 $0.003 / $0.022。本估算按未命中。）Cache-hit input is $0.003 / $0.022 off-peak; this estimate assumes cache miss.

**费用估算 Cost estimate（非思考 + 非高峰 / non-thinking, off-peak）：** 400 次生成 + 400 次交叉核验。按生成约 1,000 输入 / 600 输出、核验约 1,400 输入 / 350 输出计：flash ≈ **$0.19**，v4-pro ≈ **$0.69**，合计约 **$0.90（约 ¥6.4，按 7.15 CNY/USD）**，含重试约 **¥5–8**，远低于 ¥10，也低于当前余额约 ¥12.37。
400 generations + 400 cross-checks. At ~1,000 in / 600 out for generation and ~1,400 in / 350 out for verification: flash ≈ **$0.19**, v4-pro ≈ **$0.69**, total about **$0.90 (~¥6.4 at 7.15 CNY/USD)**; with retries **¥5–8**, well under ¥10 and under the current ~¥12.37 balance.

**硬顶 Hard cap：** API 支出达到 **¥8** 立即停跑。若误在高峰或开启思考模式全量跑，费用可能翻倍甚至超过余额，脚本必须默认关闭思考模式并校验时段。
Stop immediately if spend reaches **¥8**. A peak-hour or full thinking-mode run could double cost or exceed the balance; the script must default to non-thinking and check the billing window.

---

## 7. 仓库布局 / Repo layout（私有仓库 `hamllm` / private repo `hamllm`）

工作都在共用 box 的 `/workspace/hamllm/` 进行。建议布局：
All work stays on the shared box at `/workspace/hamllm/`. Suggested layout:

```
PLAN.md              # 本方案 this plan
README.md            # 中英双语运行说明 bilingual runbook
REVIEW.md            # 评审意见 review notes
.env.example         # 只写变量名 DEEPSEEK_API_KEY=  variable name only
.gitignore           # 忽略 .env、密钥、原始 API 日志  ignore .env, secrets, raw API logs
data/seeds/          # 种子 seeds
data/verified/       # 通过核验的 JSONL verified JSONL
scripts/             # 生成、核验、报告 generate, verify, report
tests/               # 测试工程师用例 tests
reports/             # 对比表 comparison table
```

密钥不进仓库。JSONL 与报告可进私有仓库；官方题库原文不公开发布。
Keys never enter the repo. JSONL and reports may go in a private repo; do not publish official exam-pool text.

---

## 8. 分工 / Roles（程序工作室流程 / studio workflow）

| 角色 Role | 职责 Responsibility |
| --- | --- |
| 技术专家 | 本方案与验收标准；跑完后做对比分析。This plan and acceptance criteria; after the run, the comparison analysis. |
| 程序专家 | James 批准后写代码、在 box 上跑、开 PR。After approval: implement, run on the box, open the PR. |
| 代码评审 | 逐项打分，每项 ≥8 才通过；重点查密钥泄漏、输入校验、错误处理。Score each item; all must be ≥8. Focus on key leakage, input validation, and error handling. |
| 测试工程师 | 按本验收标准写并在 box 上跑自动化测试。Write and run automated tests on the box against these criteria. |
| 部署运维 | 本试点不部署生产、不合并主分支。仅在评审和测试通过且 James 确认后，协助私有仓库与环境变量说明。No production deploy and no merge to main in this pilot. After review, tests, and James’s confirmation, help with a private repo and env-var documentation only. |

合并主分支、建公开仓库、花钱超出本方案、或部署到 bd1dmb.com，都必须先得到 James 本人确认。
Merging to main, creating a public repo, spending beyond this plan, or deploying to bd1dmb.com all require James’s explicit confirmation.

---

## 9. 验收标准 / Acceptance criteria（须全部满足 / all required）

1. 存在 200 条互不重复的种子，每条标明来源与许可状态。There are 200 unique seeds, each with source and license status.
2. 每个种子都有 flash 与 v4-pro 各一条 JSONL 记录（共 400 条），字段完整、可解析。Each seed has one flash record and one v4-pro record (400 rows), with complete, parseable fields.
3. 所有含数值的条目都经过 Python 重算；所有电路条目都经过 ngspice；结果写入 `verdicts`。Every numeric item is recomputed in Python; every circuit item is run through ngspice; results are stored in `verdicts`.
4. 每条都有另一模型的交叉核验结论。Every row has a cross-model verdict.
5. 交付一份对比报告，分模型、分类型列出正确率、编造率、核验通过率、每千条成本、P50/P95 时延，以及实际总花费。A comparison report lists accuracy, fabrication rate, verification pass rate, cost per 1k, and P50/P95 latency by model and type, plus actual total spend.
6. 实际 API 花费 ≤ **¥8**，且在非高峰窗口完成（账单或脚本日志可核对时段，日志不得含密钥）。Actual API spend is ≤ **¥8**, and the run finished off-peak (bill or script logs can confirm the window; logs must not contain the key).
7. 仓库、日志、JSONL、报告中均不出现 API 密钥或 `Authorization` 头。The repo, logs, JSONL, and report contain no API key and no `Authorization` header.
8. 脚本仅从环境变量读取密钥，可在 box 上重复运行（已生成的 `id` 应跳过，避免重复计费）。The script reads the key only from the environment and is rerunnable on the box (skip existing `id`s to avoid double billing).
9. 自动化测试覆盖：缺密钥时失败且不把密钥打进日志；非法 JSON / 仿真失败被正确标记；种子数量与 schema 校验。Automated tests cover: missing key fails without logging any secret; invalid JSON and simulation failures are flagged correctly; seed count and schema checks pass.

---

## 10. 风险 / Risks

**用输出训练其他模型（对我们有利）：** 《DeepSeek 开放平台服务协议》第 4.2 条允许将输入与输出用于「训练其他模型（如模型蒸馏）」；英文本同样写明 *training other models (such as model distillation)*。输出权利归属于开发者。正式扩大语料或对外发布前应再核对现行文本（协议公布 7 日后生效的修订可能改变条款）。
**Training on outputs (favorable to us):** DeepSeek Open Platform Terms of Service § 4.2 allows applying inputs and outputs to “training other models (such as model distillation).” Rights in the outputs are assigned to the developer. Recheck the live terms before a full corpus or any public release (amendments can take effect 7 days after publication).

- 中文 / Chinese: https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-terms-of-service.html
- English: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
（发布 / released 2026-04-22，生效 / effective 2026-04-29。）

**反向风险（他们可能用我们的数据）：** 开放平台隐私政策写明，除另有书面约定外，在加密和去标识化前提下，可能将 API 输入与输出用于训练其自有模型。本试点只发送已公开的题库 / 法规 / 电路参数，不发送私人日志。
**Reverse risk (they may train on our data):** The Open Platform Privacy Policy states that, absent a separate written agreement, API inputs and outputs may be used to train DeepSeek’s own models after encryption and de-identification (https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-privacy-policy.html). This pilot sends only already-public pool / regulation / circuit parameters, not private logs.

**同一厂商交叉核验偏差：** 目前只有 DeepSeek，两个模型可能犯同类错误，交叉核验会偏乐观。因此数值与电路必须以 Python / ngspice 为准；法规类编造仍可能漏检，报告中单独标注。后续若加入其他厂商，再做跨厂商核验。
**Same-vendor cross-check bias:** With only DeepSeek, both models may share failure modes and the cross-check may look too good. Python / ngspice are authoritative for numeric and circuit items. Fabricated regulations can still slip through and must be called out in the report. Add a second vendor later if James chooses to.

**其他：** CRAC 题库许可不明确，扩大或公开前须确认。7B–8B 模型电路精确设计仍会出错，正式评测应另留一组未参与训练的电路题（本试点不训练）。
**Other:** The CRAC pool’s license is unclear; confirm before scale-up or publication. A 7B–8B model will still err on precise circuit design; the later eval set should hold out unseen circuit items (this pilot does not train).

---

## 11. 第二轮结论 / Round-2 findings

第二轮在同一 200 条种子上，用 `deepseek-flash` 生成、`deepseek-v4-pro` 逐步评判，并以 Python / ngspice 严格重算中间步骤；另对 50 条做闭卷（不向生成模型提供金标准）以测量真实正确率。非思考、非高峰，硬顶 ¥4，实际 token 估算约 ¥2.38，钱包实扣约 ¥2.26。
Round 2 regenerated the same 200 seeds with `deepseek-flash`, judged step-by-step with `deepseek-v4-pro`, and strictly recomputed intermediate steps in Python / ngspice. Fifty seeds were also run closed-book (gold withheld from the generator) to measure real accuracy. Non-thinking, off-peak, hard cap ¥4; token estimate about ¥2.38, settled wallet debit about ¥2.26.

- **闭卷 flash 真实正确率（只看 `answer` 字段）：70.0%**（35/50）。答案+讲解对照会偏高（92%），因为有的条目标题写错、正文后又改对。
- **Closed-book flash accuracy (answer field only): 70.0%** (35/50). Answer+explanation scoring is optimistic (92%) because some items put a wrong headline answer and then corrected it in the write-up.
- 分项（只看答案）：FCC 19/20 = 95.0%；中国 6/10 = 60.0%；电路 10/20 = 50.0%。开卷（提示含金标准）答案字段约 94%，不能代表真实水平。
- By split (answer only): FCC 19/20 = 95.0%; China 6/10 = 60.0%; circuits 10/20 = 50.0%. Open-book (gold in the prompt) answer-field accuracy is about 94% and does not measure real skill.
- **最弱的是中国规章与振荡器。** 中国闭卷 4 条未命中：一条题库选错项，三条规章题漂到设台/年龄，未答金标准中的频率/功率限额或中继台平等服务要点。闭卷振荡器 5 条标题频率与闭合公式不符（含把 5.712 MHz 写成 571.2 kHz 的单位错误）。
- **China regulations and oscillators were the weakest.** Four closed-book China misses: one wrong pool choice, and three regulation items that drifted to licensing/age instead of the gold power/frequency limits or equal-access repeater points. Five closed-book oscillator headlines disagreed with the closed-form frequency (including writing 5.712 MHz as 571.2 kHz).
- 严格重算确认：第一轮 `ckt-lc_filter-01-v4-pro` 的 `10^-7.5` 算术正确（评委误报）；`ckt-bias-17-v4-pro` 的 “发射极比基极低约 0.45 V” 是真实讲解错误，已被抓住。
- Strict recomputation confirmed that Round 1’s `ckt-lc_filter-01-v4-pro` `10^-7.5` arithmetic is correct (the judge false-alarmed), and that `ckt-bias-17-v4-pro` (“about 0.45 V below the base”) is a real explanation error and is caught.
- 评委模型曾出现“逐步全是 pass、总判却是 fail”的不一致，这是规则 (b) 的直接原因。
- The judge model sometimes returned all-pass steps with an overall fail. That is the direct reason for rule (b).

详见 `RESULTS.md`。See `RESULTS.md` for the full table.

---

## 12. 下一步 / Next steps

1. ~~规则 (b) 代码~~ 已落地（脚本计算总分，忽略模型总判）。第二轮 250 条已离线重算。Rule (b) is implemented; Round-2’s 250 records were rescored offline.
2. 后续生成一律遵守规则 (a)：先有金标准，再写讲解。All later generation must follow rule (a): gold first, then the explanation.
3. 扩大语料时优先补强中国规章与振荡器，并继续用闭卷（只看答案字段）衡量真实正确率。When scaling the corpus, strengthen China regulation and oscillator items first, and keep measuring real accuracy with closed-book, answer-only scoring.
4. ~~下一里程碑（见 §13）~~ 已在 `data/fcc-part97` 跑完：1,431 道现行 NCVEC 题 + 90 条 Part 97 eCFR 种子，开卷 1,521 / 闭卷 80。详见 RESULTS.md。The §13 milestone has been run on `data/fcc-part97` (1,431 active official NCVEC items + 90 Part 97 eCFR seeds; 1,521 open-book + 80 closed-book). See RESULTS.md.
5. 再下一里程碑见 §14：中国 CRAC A/B/C 题库 + 《业余无线电台管理办法》及配套官方规章。尚未跑批、不调用 API，待 James 批准预算与窗口。The following milestone is §14 (Chinese pools + official Chinese regulations). Not started; no API until James approves a budget and window.

---

## 13. 下一里程碑：FCC 题库 + Part 97 / Next milestone: FCC pool + Part 97

**目标 Goal：** 把全部现行 NCVEC 题库条目，加上一组 Part 97 法规讲解种子，做成遵守规则 (a)(b) 的教学语料：只从官方答案/法规正文生成讲解，评委只打逐步分，脚本给出总分，Python 重算数值题。不训练、不调用 API，直到 James 另批预算与窗口。
**Goal:** Turn every current NCVEC pool item, plus a set of Part 97 teaching seeds, into a corpus under rules (a) and (b): explanations only from official keys / regulation text, step-only judging, script-computed verdicts, and Python recomputation for numeric items. No training and no API calls until James approves a budget and window.

**状态 Status（2026-11-20 16:58 America/New_York）：已完成 / completed** on branch `data/fcc-part97`（off `fix/verdict-from-steps` @ 83d1412）。现行有效题 1,431（Technician 409 + General 423 + Extra 599；文件中另有 13 道已删除题未入种子）+ Part 97 eCFR（截至 2026-11-18）90 条种子，共 1,521 开卷 + 80 闭卷。token 估算 ¥8.3718，钱包 58.31→53.43（Δ¥4.88）。硬顶 ¥25 未触发。随后两次离线重判：金标准规则恢复使 13 条由通过改为失败；strict_check 频段/并列数字误伤修复使 15 条开卷由失败改为通过（与前者分开计）。自动假条款号检查已恢复。产物见 `data/verified/fcc_part97/` 与 RESULTS.md。

**规模 Size（来自 box 上官方文本的唯一题号，2026-11-20）：**
**Size (unique official item IDs on the box, 2026-11-20):**

| 来源 Source | 条数 Items |
| --- | ---: |
| Technician 2026–2030 | 409 |
| General 2023–2027 | 432 |
| Extra 2024–2028 | 603 |
| 47 CFR Part 97 讲解种子（拟按主要条款各一条，金标准=eCFR 原文要点）Part 97 teaching seeds (proposed: one per major section, gold = official eCFR text) | ~100 |
| **合计 Total** | **约 ~1,544** |

**流水线 Pipeline（草案）：**
1. 用现有 NCVEC 解析器从官方 PDF/TXT 抽出每题题干、选项与官方正确答案作为金标准。Parse each official stem, choices, and key.
2. Part 97：按条款（如 97.1、97.3、97.5、频率与功率、呼号识别、第三方交通等）写种子，金标准只引用 eCFR 正文，不让模型编条款号。Build Part 97 seeds from eCFR text only; the model must not invent section numbers.
3. `deepseek-flash` 在非思考、非高峰下写讲解（提示含金标准）；`deepseek-v4-pro` 只输出逐步 `pass|fail`+原因；`compute_script_verdict` 结合 Python 重算与单位/数量级检查给出总分。
4. 抽约 50–100 条闭卷（不给金标准）抽检真实正确率，尤其是 Extra 计算题与 Part 97。Hold out 50–100 closed-book items to measure real accuracy, especially Extra calculation items and Part 97.
5. 产出 JSONL + 双语对照表。硬顶建议 **¥25**。建议硬顶 ¥25。Official pool PDFs stay gitignored; do not republish stems in public docs.

**费用估算 Cost estimate（非高峰、非思考 / off-peak, non-thinking；汇率 7.15 CNY/USD）：**
标定来自第二轮实际均量，并留出题库条目更长提示的余量。Calibrated from Round-2 average tokens, with slack for longer official stems.

| 方案 Case | flash 输入/输出 /call | v4-pro 输入/输出 /call | USD | CNY |
| --- | ---: | ---: | ---: | ---: |
| 偏低 Low（接近第二轮均量 R2-like） | 280 / 380 | 570 / 300 | ~$1.92 | **~¥13.7** |
| 基准 Mid（推荐 recommended） | 700 / 400 | 800 / 300 | ~$2.27 | **~¥16.2** |
| 偏高 High | 900 / 600 | 1000 / 400 | ~$3.01 | **~¥21.5** |
| 基准 +10% 重试 Mid + 10% retries |  |  | ~$2.49 | **~¥17.8** |

标价：flash $0.15 / $0.60，v4-pro $0.66 / $1.98（每百万 tokens，未命中缓存）。一次生成 + 一次逐步评判，约 1,544 次调用对。
Prices: flash $0.15 / $0.60, v4-pro $0.66 / $1.98 per 1M tokens (cache miss). One generation + one step-judge, about 1,544 call pairs.

**建议 Suggested ask：** 批准后在非高峰窗口跑，硬顶 **¥25**，预算按 **约 ¥18** 掌握。在此之前不要调用 API。
**Suggested ask:** After approval, run off-peak with a hard cap of **¥25** and a working budget of **about ¥18**. Do not call the API before that approval.

---

## 14. 下一里程碑：中国题库 + 中国法规语料 / Next milestone: Chinese question pool + Chinese regulations corpus

**目标 Goal：** 把现行 CRAC《业余无线电台操作技术能力验证题库（2025 年版）》A/B/C 类全部官方题目，加上《业余无线电台管理办法》正文及配套官方规章，做成与 §13 同一套流水线与判定规则的教学语料。只从官方答案 / 官方法规正文生成讲解，评委只打逐步分，脚本给出总分；法规题采用 James 2026-11-20 17:11 America/New_York 的规则（仅措辞或形式不同不判失败；数字、频段、功率、允许/禁止矛盾以及伪造的条款号仍判失败）。不训练、不调用 API，直到 James 另批预算与窗口。
**Goal:** Turn every official item in the current CRAC 2025 A/B/C pools, plus the official text of the *Amateur Radio Station Administration Measures* and related official rules, into a corpus under the same pipeline and verdict rules as §13. Explanations only from official keys / official regulation text; step-only judging; script-computed verdicts; regulation items follow James’s 2026-11-20 17:11 America/New_York rule (wording-only differences are not a fail; contradictions of numbers, bands, power, or permitted/prohibited, and fabricated article numbers, still fail). No training and no API calls until James approves a budget and window.

**状态 Status（2026-11-20 17:31 America/New_York）：** 仅规划 / plan only。已在官网核对出处、版本与条数；官方源文件下载到 gitignored 的 `data/raw/`，不入库。尚未生成种子、未跑批、未调用 DeepSeek API。
Official sources, versions and counts were checked on the web; source files stay in gitignored `data/raw/`. Seeds have not been built and no API has been called.

**现行官方出处 Official sources（2026-11-20 查阅 / retrieved）：**

| 文件 Document | 版本 / 日期 Version / date | 官方 URL Official URL | 条数 Count |
| --- | --- | --- | ---: |
| CRAC《业余无线电台操作技术能力验证题库（2025 年版）》A 类 | 启用通知 2025-07-28；现行 PDF 为 2025-08-09 文件，现仍挂在官网（亦见于 2026-11 路径）。Notice 2025-07-28; current class PDFs are the 2025-08-09 files still published on the official page (also at the 2026-11 upload path). 2025-10-01 起启用 / effective 2025-10-01。经工信部无线电管理局审定、委托 CRAC 公开发布。 | 题库页 https://www.crac.org.cn/?p=1287 ；启用通知 https://www.crac.org.cn/?p=1170 ；A 类现行 PDF https://www.crac.org.cn/wp-content/uploads/2026/11/A类题库.pdf （与 https://www.crac.org.cn/userfiles/file/20250809/20250809124154_2851.zip 中 `A类题库.pdf` 字节相同） | **683**（其中单选 547、多选 136；从现行官方 A 类 PDF 按 `[I]` 题号清点 / counted from the current official A-class PDF） |
| 同上 B 类 Same, class B | 同上 same | https://www.crac.org.cn/wp-content/uploads/2026/11/B类题库.pdf | **1,143**（单选 947、多选 196；官方 B 类 PDF 清点 / counted） |
| 同上 C 类 Same, class C | 同上 same | https://www.crac.org.cn/wp-content/uploads/2026/11/C类题库.pdf | **1,282**（单选 1,072、多选 210；官方 C 类 PDF 清点 / counted） |
| 总题库 Combined official pool | 2025-08-09 `总题库.pdf`，在题库页与上述 zip 中一并发布 | zip https://www.crac.org.cn/userfiles/file/20250809/20250809124154_2851.zip ；总题库 PDF https://www.crac.org.cn/userfiles/file/20250809/20250809124208_0376.pdf | **1,375** 不重复题号（单选 1,123、多选 252）。经核对，恰为 A∪B∪C。Counted unique `[I]` IDs; equals the union of the three class files. **推荐按 1,375 条不重复题做种子，用标签标明所属类别，不要把三类文件简单相加（3,108）造成重复。** Recommend 1,375 unique seeds with class tags; do not add 683+1,143+1,282. |
| 《各类别业余无线电台操作技术能力验证考核标准》 | 通知附件 2，PDF 生成 2025-07-28 | https://www.crac.org.cn/userfiles/file/20250728/20250728133610_2877.pdf （通知页 https://www.crac.org.cn/?p=1170） | 试卷规模（**不是题库规模** / exam-paper size, **not** pool size）：A **40** 题（32 单选 + 8 多选，40 分钟，30 题合格）；B **60**（45+15，60 分钟，45 题合格）；C **90**（70+20，90 分钟，70 题合格）。官方正文清点 / counted from the official standard. |
| 《业余无线电台管理办法》（工信部令第 67 号） | 2024-01-11 部务会议通过，2024-01-18 公布，2024-03-01 施行；废止 2012 年部令第 22 号 | 中国政府网公报 https://www.gov.cn/gongbao/2024/issue_11286/202404/content_6945591.html ；工信部 https://www.miit.gov.cn/zcfg/wxdl/art/2024/art_3c0db49faea543f1a7bf54318b60df6a.html | **58** 条（第一条至第五十八条，官方正文清点 / counted from the official text） |
| 管理办法附件 2《业余无线电台呼号编制和核发要求》 | 随第 67 号令在工信部网站公布 | 办法页见上；附件 PDF https://www.miit.gov.cn/cms_files/filemanager/1226211233/attach/20238/e3a97cec523441028cc51de62886101c.pdf | 官方 PDF **2** 页（规则 + 分省号段表）。讲解种子约 **4** 条（**估计** / estimated chunking, like Part 97）。附件 1 为申请表，不作教学种子。Annex 1 is an application form and is not a teaching seed. |
| 《中华人民共和国无线电管理条例》（国务院、中央军委令第 672 号） | 2016-11-11 修订公布，2016-12-01 施行 | https://www.gov.cn/zhengce/zhengceku/2016-11/25/content_5137687.htm ；公报 https://www.gov.cn/gongbao/content/2016/content_5148745.htm | 官方文本编至 **第八十五条**（**85** 条）。教学只用办法或题库所依据的业余相关条款，约 **20** 条种子（**估计**，非 85 条全收）。The official 2016 text runs through Article 85. Teaching seeds use amateur-relevant official provisions only (~20, **estimated**). |
| 《中华人民共和国无线电频率划分规定》（工信部令第 62 号） | 2023-05-23 公布，2023-07-01 施行 | 公报 https://www.gov.cn/gongbao/2023/issue_10646/202308/content_6898890.html ；工信部 https://www.miit.gov.cn/jgsj/wgj/bmgz/art/2024/art_9f1a1845eebf4cc0ac2cbb32532bf0fc.html | 令文本身 **4** 条（官方文本清点）+ 全国频率划分表。业余业务行数须在建种子时从官方附表清点；规划暂按约 **40** 条种子（**估计**）。The order itself has 4 articles (counted). Amateur-service rows will be counted from the official table at seed-build time; planning uses ~40 seeds (**estimated**). |
| 《使用自制、改装、拼装的无线电发射设备申请设置、使用业余无线电台》 | CRAC 页标明 2022-02-22 | https://www.crac.org.cn/?p=1239 | 约 **2** 条种子（**估计** / estimated）。属配套官方说明，金标准仍须能对上第 67 号令第七条等正式条文。Guidance page; gold must still track the official Order 67 text. |

通知页上仍挂有 2025-07-25 的较早题库压缩包（https://www.crac.org.cn/userfiles/file/20250728/20250728134212_6441.zip）。本题条数以题库页当前提供的 **2025-08-09** A/B/C / 总题库为准。
The notice page still links an earlier 2025-07-25 zip. Counts above are from the **2025-08-09** files currently offered on the pool page.

**许可 License：** CRAC 题库受工信部委托向社会公布，**未声明公有领域或 CC 许可**。只在 box 上作种子，官方题干/选项原文不入库公开文档、不在公共页面转载；扩大或对外发布前须再确认。第 67 号令、条例、频率划分规定为正式公布的法规，可引用；公开转载前核对照要求。
The CRAC pool is officially published for download under MIIT authorization; **no public-domain or CC license was found**. Use as on-box seeds only; do not republish official stems or choices. The ministerial and State Council instruments may be cited; recheck republication rules before any public release.

**规模 Size（建议 / recommended）：**

| 来源 Source | 条数 Items | 依据 Basis |
| --- | ---: | --- |
| CRAC 总题库不重复题 Unique official pool items | **1,375** | 官方 PDF 清点 / counted |
| 第 67 号令正文 Order 67 articles | **58** | 官方正文清点 / counted |
| 呼号附件、考核标准、条例中与业余相关的条款、频率表业余行、自制设备说明 Related official rules (chunked) | 约 **~32** | **估计**，建种子时按官方文本再清点 / **estimated**; recount from official text at seed-build |
| **开卷合计 Open-book total** | 约 **~1,465** | 1,375 已清点 + 约 90 条法规种子 / 1,375 counted + ~90 regulation seeds |
| 闭卷抽检 Closed-book holdout | **80**（建议，与 §13 相同 / suggested, same as §13） | 规划规模，非来源清点 / planned size, not a source count |
| **拟跑判定合计 Judged records** | 约 **~1,545** | 开卷 + 闭卷 / open + closed |

**流水线 Pipeline（与 §13 相同 / same as §13）：**
1. 从官方 A/B/C / 总题库 PDF 解析题干、选项与官方答案作金标准；每题记录所属类别（A/B/C 可重叠）。Parse official stems, choices, and keys; tag class membership (a question may belong to more than one class).
2. 法规种子只引用官方正文（第 67 号令、呼号附件、条例相关条、频率划分表业余行等），不让模型自编条款号。Regulation seeds use official text only; the model must not invent article numbers.
3. `deepseek-flash` 在非思考、非高峰下写讲解（开卷提示含金标准）；`deepseek-v4-pro` 只输出逐步 `pass|fail`+原因；`score_record` / `compute_script_verdict` 结合 Python 重算给出总分。密钥只读 `DEEPSEEK_API_KEY`，禁止打印或写入文件。
4. 抽 80 条闭卷（不给金标准）抽检真实正确率，侧重 C 类与法规。Hold out 80 closed-book items, weighted to class C and regulations.
5. **法规判定（新规则 / the new regulation rule）：** 仅措辞或形式与官方金标准不同，不是失败。与官方正文的真实矛盾必须自动检查并判失败：数字、年龄、功率、频率/频段、may vs must-not（允许 vs 禁止），以及伪造的条款号。无法区分「仅措辞不同」与「真实矛盾」时标 `unsure`，不得标为通过。非法规题仍要求金标准匹配。
   Wording-only differences are not a fail. Real contradictions (numbers, ages, power, frequencies/bands, permitted vs prohibited) and fabricated article numbers fail. If the distinction cannot be made, mark unsure rather than pass. Non-regulation items still require gold_match.
6. 官方题库 PDF/ZIP 与法规源文件留在 `data/raw/`（已 gitignore，与 NCVEC PDF 相同）。写出 JSONL + 双语对照表。Official pool PDFs/zips and regulation dumps stay gitignored under `data/raw/`, like the NCVEC PDFs.

**费用估算 Cost estimate（非高峰、非思考 / off-peak, non-thinking；汇率 7.15 CNY/USD）：**
标定来自已完成的 FCC+Part 97 跑批：`data/verified/fcc_part97/cost.json` 的 token 估算 **¥8.3718**（按缓存未命中非高峰标价），钱包实扣 **¥4.88**（58.31→53.43；约 32% 输入为缓存命中），共 1,601 条已判定记录（1,521 开卷 + 80 闭卷）。单条（一次生成 + 一次逐步评判）钱包约 **¥0.00305**，缓存未命中 token 估算约 **¥0.00523**。下表按建议规模约 **1,545** 条判定，并假设中文题长度与 §13 相近。
Calibrated from the finished FCC+Part 97 run: token estimate **¥8.3718** in `cost.json` (cache-miss off-peak list prices) and actual wallet debit **¥4.88** (58.31→53.43; ~32% of input tokens were cache hits) over 1,601 judged records (1,521 open + 80 closed). Per gen+judge pair: about **¥0.00305** on the wallet and **¥0.00523** at cache-miss token rates. The table uses the recommended ~1,545 judged records and assumes Chinese items are similar in length to §13.

| 方案 Case | 假设 Assumption | USD | CNY |
| --- | --- | ---: | ---: |
| 偏低 Low（缓存命中与 §13 相近，长度相近 same cache-hit rate and length as §13） | 1,545 × ¥0.00305 | ~$0.66 | **~¥4.7** |
| 基准 Mid（推荐 recommended；中文多选/法规略长，留 20% 余量 +20% slack） | 1,545 × ¥0.00305 × 1.20 | ~$0.79 | **~¥5.7** |
| 偏高 High（按 cost.json 未命中标价，再加 25% 更长或重试 cache-miss rates +25%） | 1,545 × ¥0.00523 × 1.25 | ~$1.41 | **~¥10.1** |
| 基准 +10% 重试 Mid + 10% retries | Mid × 1.10 | ~$0.87 | **~¥6.2** |

若不去重、把 A+B+C 三类文件整份各跑一遍（3,108 题 + 法规 + 闭卷），费用大约再乘约 2.1，不建议。
Running the three class files without dedup (~3,108 exam items) would about double the cost and is not recommended.

**建议 Suggested ask：** 批准后在非高峰窗口跑，硬顶 **¥12**，工作预算按 **约 ¥7** 掌握（覆盖基准与轻度重试，仍低于偏高情形）。预留下限建议仍为 ¥0.5。在此之前不要调用 API。
**Suggested ask:** After approval, run off-peak with a hard cap of **¥12** and a working budget of **about ¥7** (covers mid plus light retries, and is still below the high case). Keep a ¥0.5 reserve. Do not call the API before that approval.

## 15. 留出测试集（LoRA 评测）/ Held-out evaluation set (for LoRA)

**目的 Purpose：** 语料是从官方考试题库生成的。如果拿「模型没见过的题」做评测，却把同一题或其改写放进了训练集，结果不能算数。代码评审在第 7 轮要求：训练前先把留出测试题定下来、固定随机种子写进仓库，而且这些题和它们的改写都不能出现在训练语料里。
The corpus is generated from official exam pools. An evaluation on “unseen” items is invalid if those items, or rewrites of them, were in the training set. The round-7 review requires a fixed held-out set, with a committed random seed, before LoRA training.

**固定方案 Fixed split（`holdout_v1`，2026-11-20 America/New_York）：**

| 题库 Pool | 全库 n | 留出 Holdout | 分层 Stratum |
| --- | ---: | ---: | --- |
| NCVEC Technician 2026–2030 | 409 | **41**（10.0%） | subelement（T1A, T1B, …） |
| NCVEC General 2023–2027 | 423 | **42**（9.9%） | subelement（G1A, …） |
| NCVEC Extra 2024–2028 | 599 | **60**（10.0%） | subelement（E1A, …） |
| CRAC《2025 年版》总题库不重复题 | 1,375 | **138**（10.0%） | 官方两级小节（如 4.4） |
| **合计 Total** | **2,806** | **281** | |

- 随机种子 / random seed：`20261120`（写在 `data/eval/holdout_v1.json`）。
- 每库约 10%，按层做最大余数法（Hamilton）分配，层内用上述种子洗牌后取前 n 条。同一方案重跑必须得到同一份名单。
  About 10% per pool; largest-remainder allocation across strata; shuffle inside each stratum with the seed above. Rebuilding must reproduce the committed id list.
- 名单：`data/eval/holdout_v1.json`（canonical id 与 `source_id`）。CRAC 只存题号与小节号，官方题干/选项不入库（`data/eval/crac2025_pool_ids.json`）。
  The id list is `data/eval/holdout_v1.json`. CRAC official stems and choices are not stored; only ids and section numbers (`data/eval/crac2025_pool_ids.json`).
- CRAC 的规范 id 是 `cn-crac-MC1-0172` 这种形式。检查时会大小写不敏感地匹配，并去掉 `-para`、`-pN`、`*-flash-open` 这类后缀；嵌套字段（如 `meta.seed_id`）和列表（如 `parent_ids`）也会查。另有题干规范化后的精确匹配和 8-gram 重合检查。
  Canonical CRAC ids are `cn-crac-<source_id>`. The checker is case-insensitive, strips suffixes such as `-para`, `-pN`, and `*-flash-open`, and walks nested / list lineage fields (`meta.seed_id`, `parent_ids`). It also compares normalised stems (exact and 8-gram overlap).

**训练语料规则 Training-corpus rule：** 训练用的 JSONL 只放在 `data/train/`。**只导出开卷且 `verified is True` 的记录。** `closed.jsonl` 的 80 条是闭卷评测集，不得进入训练。留出题及其生成记录（含改写）不得出现在该目录。`data/verified/` 仍保存完整判定结果（含留出题和闭卷），供复盘，不直接拿去训练。
Training JSONL files live only under `data/train/`. **Export open-book records with `verified is True` only.** The 80 closed-book rows are an eval set and must not be trained on. Holdout items and records generated from them must not appear in `data/train/`. `data/verified/` keeps the full judged corpus for review.

当前 FCC + Part 97 开卷已核验 1,503 条；去掉 141 条来自留出题的已核验记录后，可训练 **1,362** 条（考试 1,273 + 法规 89）。不是去留出题之前的 1,503。
Verified open-book FCC + Part 97 records: 1,503. After dropping 141 holdout-derived verified rows, **1,362** remain for training (1,273 exam + 89 regulation)—not the pre-holdout 1,503.

从开卷语料导出并检查。没有训练文件或 0 条记录时，`check` 返回非 0（开训前闸门，空集不算通过）：
Filter the open-book file, then run `check`. With no training files or 0 records, `check` exits non-zero (a vacuous pass is not allowed):

```
python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl
python scripts/holdout.py check
```

CRAC 官方题干只在 gitignore 的 `data/raw/` 里：有该文件就做内容查重，没有则提示「CRAC 内容查重未运行」。
CRAC official stems live only in gitignored `data/raw/`: the content check runs when that file is present, and otherwise warns that the CRAC content check did not run.

测试：`tests/test_holdout.py` 核对名单可复现、每库约 10%、导出 1,362 条，以及闭卷 / 未核验 / 空目录 / 改写 id / 嵌套来源 / 同题干新 id / 小写 id 都会被拒。
Tests in `tests/test_holdout.py` check reproducibility, the 10% sizes, the 1,362-row export, and that closed, unverified, empty, rewrite-id, nested-lineage, same-stem, and lowercase-id records are rejected.

## 16. 第一次 LoRA 试训 / First LoRA trial

**目的 Purpose：** 在已固定的 281 题留出集上，用开卷已核验、且不包含留出题的训练语料（1,362 条，见 §15）微调 Qwen3 8B，比较基座与 adapter 的正确率。本仓库只提交训练与评测脚本，不提交权重。
Fine-tune Qwen3 8B on the 1,362 filtered open-book records from §15 and compare base vs adapter on the fixed 281-item holdout. Scripts only, no weights.

**训练设置 Training setup：** Qwen3-8B，bf16，LoRA r=16、α=16，目标模块 q/k/v/o/gate/up/down，序列长度 2048，**不打包**（没有 flash-attention 时 TRL 打包会让样本互相看到），`num_train_epochs` 默认 2（上限 3），`enable_thinking=false`。AutoDL：`/root/miniconda3/bin/python3`、torch 2.8.0+cu128、数据盘 `/root/autodl-tmp`。版本固定在 `requirements-lora.txt`（unsloth 2025.10.1、transformers 4.56.2、trl 0.22.2、peft 0.17.1、datasets 4.1.1、**torchao 0.13.0**；更新的 torchao 会在 torch 2.8 上让 unsloth 导入失败）。
Qwen3-8B, bf16, LoRA r=16/α=16 on q/k/v/o/gate/up/down, seq 2048, **no packing** (TRL packing without flash-attention cross-contaminates examples), 2 epochs by default (max 3), thinking off. Versions pinned in `requirements-lora.txt` (including torchao 0.13.0; a newer torchao breaks the unsloth import on torch 2.8).

### 16.1 训练和评测共用同一格式 / One prompt format for training and eval（`scripts/lora_format.py`）

- 用户消息：题干 + `A.`–`D.` 选项 + 一行要求“第一行写 `Answer: X`”。考试类训练记录用改写后的题干和种子里的官方选项（官方顺序，因为解释里写的是官方字母），答案字母取自种子的 `Correct choice: X.` 行，且只在 `verdicts.gold_match` 为真时使用。法规类记录没有选项，用开放式模板，不参与字母评测。
  User turn: stem + lettered choices + "reply `Answer: X` first". Exam records use the rewritten stem with the seed's official choices; the letter is the seed's `Correct choice` line, used only when `gold_match` is true. Regulation records use an open template.
- 助手消息以 `Answer: X` 开头，空一行后是解释。Assistant turn: `Answer: X`, blank line, explanation.
- 评测解析 `extract_letters`（第 11 轮修订）：只认大写 A–D。① 第一个非空行开头是 `Answer: X`（或 `答案：X`）就以它为准，后面解释里提到的别的字母一律不看；② 否则取全文**第一个**明确标记（`answer is X`、`答案是 X`），如果后面的标记给出不同字母，算歧义；③ 再看整条只有字母、或结尾单独的字母。`A or B`、`A/B`、`B 或 C` 算歧义。多选可以连写（`AC`）或用逗号、`and`、`和` 连接（`Answer: B and C` → BC）。冠词 `a`、`A dipole`、`C-class` 都不算。解析失败和歧义都算错，并按题库报告失败数。
  Strict parsing (round 11): uppercase A–D only. (1) A leading `Answer: X` on the first non-empty line wins, whatever the explanation says later; (2) otherwise the **first** explicit marker, and a later marker with different letters makes the reply ambiguous; (3) then a letters-only reply or a trailing bare letter. "A or B" is ambiguous. Multi-answer may use commas or "and". Unparseable/ambiguous = wrong, counted per pool.
- 7 道 NCVEC 题的 `gold_answer` 丢了字母，金标准一律从 `Correct choice:` 行取。
- 训练加载时还会对“题干 + 官方选项”的完整提示再跑一次留出集内容查重；有 5 条因为和留出题共用干扰项被剔除，实际训练 1,357 条（1,268 道选择题 + 89 条法规）。
  At load time the full formatted prompt is re-checked against holdout content; 5 records sharing distractor text with holdout items are dropped (1,357 train examples).

**训练文件不入库 / Training exports are not committed：** `data/train/*.jsonl` 已加入 `.gitignore`（`data/train/README.md` 仍入库）。在新的工作树或 GPU 实例上先重新生成，再跑检查：
`data/train/*.jsonl` is gitignored (the README stays tracked). Regenerate it in a fresh checkout or on the GPU instance, then check:

```
python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl
python scripts/holdout.py check   # 1,362 条、0 问题 / 1,362 rows, 0 issues
```

导出是确定性的（同样输入逐字节相同），所以不入库不影响复现。The export is deterministic, so not committing it does not affect reproducibility.

### 16.2 闸门 / Guards（`scripts/lora_guards.py`）

1. **路径**：只读 `data/train/*.jsonl`；其他路径、闭卷、holdout/eval 文件一律退出。Only `data/train/`.
2. **留出集检查**：先跑 `holdout.py check`，失败即中止，不加载模型。`holdout.py check` must pass first.
3. **开机时间**：必须带时区（如 `2026-11-21T11:00:00+08:00`）或用 epoch 秒；**不带时区直接拒绝**（AutoDL 控制台是北京时间），**晚于当前时间也拒绝**。Naive or future start times are rejected.
4. **费用**：¥6.8/小时墙钟计费。`--cap-cny` 只能 ≤ ¥60，`--rate` 只能 ≥ 6.8，`--max-hours` ≤ cap/rate（≈ 8.8 小时），`--margin-cny` ≥ ¥1.7。进程内保护在花费 + ¥3.4 余量达到上限时保存并关机。Cap ≤ ¥60, rate ≥ ¥6.8/h, max-hours ≤ cap/rate.
5. **步数**：调度只由 `num_train_epochs` 决定，`SFTConfig.max_steps=-1`。硬上限 = 2 × 预期步数（按真实数据集行数 / 批大小 / 梯度累积算：1,357 条、batch 8、累积 2 → 每 epoch 85 步，2 epoch 170 步，上限 340）。训练器计划步数超过上限就拒绝开训。Step cap = 2 × expected steps from the real dataset; the trainer refuses to start if its plan exceeds it.
6. **整段兜底**：模型下载、加载、训练器初始化、训练都在 try/finally 里；退出（正常或崩溃）时有模型就保存 adapter，`--poweroff-on-exit`（`auto` 在 AutoDL 上等于 yes）决定是否关机。Whole run in try/finally; power-off on exit (auto = on AutoDL).
7. **独立看门狗** `scripts/lora_watchdog.py`：独立进程、独立会话，按绝对时间（开机时间 + (¥60 − ¥1.7)/¥6.8 小时）关机，不依赖训练进程；下载卡住、训练卡住、评测、Python 崩溃都管得到。Independent watchdog powers off at an absolute deadline regardless of the trainer.

### 16.3 整个 GPU 会话 / The whole GPU session（`scripts/lora_pipeline.py`）

```
# 在 AutoDL 上（开机后立刻）/ on AutoDL, right after boot
cd /root/autodl-tmp/HamLLM
/root/miniconda3/bin/python3 -m pip install -r requirements-lora.txt
python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl
START="$(date +%s)"   # 或控制台开机时间，带 +08:00 / or the console time with +08:00

# 本地模型目录 / local model directory
# 把 ModelScope（或其它镜像）下好的 Qwen3-8B 放到仓库根目录的 Qwen/Qwen3-8B/
# （该目录已 gitignore，千万不要 git add）。在仓库根目录运行时，
# from_pretrained("Qwen/Qwen3-8B") 会先用这个本地目录，不会去 Hugging Face 下载。
# Place the downloaded weights at Qwen/Qwen3-8B/ in the repo root (gitignored).
# from_pretrained("Qwen/Qwen3-8B") then hits the local dir first.
export HF_HUB_OFFLINE=1   # 找不到本地目录就立刻报错，不会偷偷去 HF 重下 / fail immediately if the local dir is missing

python scripts/lora_pipeline.py --start-time "$START" --dry-run   # 只校验、打印步骤
# 第一次先在 GPU 上试跑两步（走 Unsloth），不评测、不关机，随后再正式开训。
# First GPU session: two-step Unsloth smoke, no eval, no power-off, then the real run.
# 不要只把 --smoke-steps 加在“记得跑 pipeline”这句话上就算完：lora_pipeline.py 现在认这个参数，
# 会传给 lora_train.py；以前 pipeline 不认，加上会直接报参数错误。
python scripts/lora_pipeline.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B
python scripts/lora_pipeline.py --start-time "$START" --model Qwen/Qwen3-8B
```

也可以只用训练脚本试跑 / or smoke with the trainer alone:

```
python scripts/lora_train.py --start-time "$START" --dry-run --model Qwen/Qwen3-8B
python scripts/lora_train.py --start-time "$START" --smoke-steps 2 --model Qwen/Qwen3-8B
# GPU 上 --smoke-steps 默认不关机（auto 视为 no），方便接着正式开训；只有显式
# --poweroff-on-exit yes 才会关机。CPU 上仍须加 --cpu（同时改用 PEFT、禁止关机）。
# On GPU, --smoke-steps does not power off unless --poweroff-on-exit yes is given.
```

顺序：校验开机时间和预算 → 启动看门狗 → `holdout.py check` → 训练 → 评测（基座 + adapter）→ 无论成功失败都关机（`--no-poweroff-at-end` 可关闭这一步）。`--smoke-steps` 试跑会跳过评测、结束时不关机。每一步是子进程，任何一步失败都会走到最后的关机（试跑除外）。
Order: validate → arm watchdog → holdout check → train → eval → power off in `finally`. A `--smoke-steps` run skips eval and does not power off.

### 16.4 无卡模式关机实测 / No-GPU-mode shutdown dry-run（开 GPU 之前必须做 / required before any GPU session）

1. AutoDL 控制台把实例切到**无卡模式**开机，ssh 登录。Boot the instance in 无卡模式 and ssh in.
2. `bash scripts/autodl_shutdown_check.sh`（默认 2 分钟后执行 `shutdown -h now`；`MINUTES=1`、`POWEROFF_CMD=...` 可改）。看门狗是后台独立进程，可以退出 ssh。
3. 在控制台确认：到点后几分钟内实例状态变为“已关机”，费用明细在那之后不再扣费。Confirm the console shows 已关机 and billing stops.
4. 把结果（时间、命令、是否停止计费）记在这里。如果没有停止计费，**不要开 GPU**，换一个能停止计费的命令设到 `LORA_POWEROFF_CMD` 后重测。If billing does not stop, do not start the GPU; set `LORA_POWEROFF_CMD` and repeat.

### 16.5 评测 Eval（`scripts/lora_eval.py`）

- `run`：同一进程里先用基座、再加载 adapter，对同一批 281 道题、同一个提示词、同一套 `DECODING`（贪心，`do_sample=False`，`max_new_tokens=128`，`enable_thinking=false`）生成并打分；`DECODING` 真的传给 `generate`。GPU 上每批之间检查费用保护，超了就保存已有预测并关机。
  `run` generates for base and adapter in one process with identical prompts and `DECODING` (actually passed to `generate`); the cost guard is checked between batches.
- 选项顺序：按固定种子 20261120 重新排列并重映射金标准。CRAC 官方选项里正确答案 121/138 题排在 A，所以每个题库内单选题的正确字母在 A–D 间轮换，多选题随机打乱。报告每个题库的“全选 A”基线和“最常见字母”基线。
  Choices are re-laid out with seed 20261120 and gold remapped (CRAC has gold = A in 121/138 officially); single-answer golds rotate over A–D per pool. Always-A and best-constant baselines are reported per pool.
- **分别报告四个题库**（Technician 41、General 42、Extra 60、CRAC 138）的基座与 adapter 准确率和解析失败数；总分只能附加。输出注明：**CRAC 是中文题库，本次训练语料只有英文**。
- 缺数据直接报错、退出码 2，不出分：CRAC 原始文件缺失、种子缺失、某题库题数不等于预期、题目没有金标准或选项、预测 id 和留出名单不一致（`score` 两个预测文件都必须给）。
  Missing data is fatal (exit 2): missing CRAC raw / seed, wrong pool count, no gold, prediction ids ≠ holdout ids.

### 16.6 测试 Tests

- `tests/test_lora_guards.py`：时区/未来时间、预算上限、步数上限与 `max_steps=-1`、TRL 参数名兼容、回调继承 `TrainerCallback`、崩溃和正常结束都关机、看门狗真实子进程到点执行、pipeline 失败也关机。
- `tests/test_lora_format.py`：字母解析正反例（含评审和测试工程师给的句子）、训练/评测同一格式、打乱后金标准重映射、7 道 NCVEC 金标准、1,362 条全部能格式化。
- `tests/test_lora_eval.py`：缺数据报错、id 不一致报错、分库报告、解析失败计数、基线、`DECODING` 传进 `generate`。
- `tests/test_lora_smoke.py`（slow）：在 CPU 上用 `trl-internal-testing/tiny-Qwen3ForCausalLM` 走真实 `lora_train.py --cpu`（PEFT 代替 Unsloth）跑 2 步，再用 `lora_eval.py run --cpu` 在每个题库 2 道题上做真实生成。没有 ML 依赖时跳过；设 `HAMLLM_ML_PYTHON` 指向装了 `requirements-lora.txt`（CPU 版 torch，不含 unsloth）的 Python 即可运行。已在 transformers 4.56.2 / trl 0.22.2 和 transformers 5.16.1 / trl 0.24.0 两套环境跑通。
  CPU smoke of the real train/eval path with a tiny random Qwen3; passes on both TRL 0.22.2 and 0.24.0 stacks.

```
.venv/bin/python -m pytest -q
HAMLLM_ML_PYTHON=/path/to/ml-venv/bin/python .venv/bin/python -m pytest tests/test_lora_smoke.py -q
```

**范围外 Out of scope：** CPT、DPO、多卡、发布权重。本次脚本不自动上传 adapter。
CPT, DPO, multi-GPU, and publishing weights are out of scope.
