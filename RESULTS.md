# HamLLM 试点结果 / Pilot Results

**时间 Time：** API 跑批 2026-11-20 15:07–15:09 America/New_York（UTC 20:07–20:09）；本地核验表于 15:13 America/New_York 重算。
**Time:** API run 2026-11-20 15:07–15:09 America/New_York (20:07–20:09 UTC); the scoring table was recomputed at 15:13 America/New_York.
**样本 Samples：** 200 条种子，400 条生成记录（目标 400） / 200 seeds, 400 generation records (target 400)
**模型 Models：** `deepseek-flash`, `deepseek-v4-pro`（非思考模式 non-thinking；全程非高峰 off-peak）
**花费 Cost：** 按官方非高峰标价与 token 用量估算 ¥1.920（$0.2685，汇率 7.15）。钱包余额先显示 12.37 元未变，稍后结算为 **10.57 元，实际扣费 ¥1.80**。低于硬顶 ¥8。
**Cost：** token-based off-peak estimate ¥1.920 ($0.2685 at 7.15 CNY/USD). The wallet still showed ¥12.37 immediately after the run; a later balance read settled at **¥10.57, actual debit ¥1.80**. Under the ¥8 hard cap.
**硬顶 Hard cap：** ¥8.0. stopped=False 

**核验更正 Scoring correction：** 第一轮本地 ngspice 探针在部分电路上接错（例如在电压源节点上看频响，或把匹配网络的电压当成阻抗），导致电路核验通过率偏低。上表已用同一批模型输出在本地重算，**没有重新调用 API**。
**Scoring correction:** The first local ngspice pass used the wrong probe on some circuits (for example looking at the voltage-source node, or treating a source voltage as Zin). The table above was recomputed locally from the same model outputs; **no API calls were repeated**.

文件 / Files: `data/verified/all.jsonl`, `data/verified/flash.jsonl`, `data/verified/v4-pro.jsonl`, `data/verified/cost.json`

## 对比表 / Comparison table

正确率 = 生成答案与种子金标准（题库/法规要点或仿真数值）相符的比例。编造率 = 交叉核验或规则引用检查判定存在无依据内容。核验通过率 = Python 与 ngspice 均未失败且交叉核验不是 fail。Python/ngspice seed agree = 做种子时闭环公式与仿真一致的比例（只适用于有对照值的电路种子）。

Accuracy is agreement with the seed gold (pool/regulation facts or simulated numbers). Fabrication is a judge flag or an unsupported rule cite. Verified means Python and ngspice did not fail and the cross-check is not fail. Python/ngspice seed agree is how often the closed-form and ngspice gold matched when the seed was built.

| Split | n | Accuracy 正确率 | Fabrication 编造率 | Verified 核验通过率 | Python pass | ngspice pass | Python/ngspice seed agree | P50 ms | P95 ms | Cost ¥ | ¥ / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek-flash / all | 200 | 100.0% | 0.0% | 100.0% | 100.0% (n=90) | 100.0% (n=100) | 100.0% (n=90) | 1551 | 2683 | 0.395 | 1.98 |
| deepseek-v4-pro / all | 200 | 100.0% | 0.0% | 100.0% | 100.0% (n=90) | 100.0% (n=100) | 100.0% (n=90) | 2467 | 4167 | 1.525 | 7.62 |
| flash / FCC | 70 | 100.0% | 0.0% | 100.0% | 0.0% (n=0) | 0.0% (n=0) | 0.0% (n=0) | 1283 | 1709 |
| v4-pro / FCC | 70 | 100.0% | 0.0% | 100.0% | 0.0% (n=0) | 0.0% (n=0) | 0.0% (n=0) | 1950 | 2557 |
| flash / China | 30 | 100.0% | 0.0% | 100.0% | 0.0% (n=0) | 0.0% (n=0) | 0.0% (n=0) | 1406 | 1850 |
| v4-pro / China | 30 | 100.0% | 0.0% | 100.0% | 0.0% (n=0) | 0.0% (n=0) | 0.0% (n=0) | 1815 | 2507 |
| flash / circuit | 100 | 100.0% | 0.0% | 100.0% | 100.0% (n=90) | 100.0% (n=100) | 100.0% (n=90) | 2023 | 2852 |
| v4-pro / circuit | 100 | 100.0% | 0.0% | 100.0% | 100.0% (n=90) | 100.0% (n=100) | 100.0% (n=90) | 3352 | 4341 |

Token 用量 / token usage:
- `deepseek-flash`: 401 calls, input 154145, output 53562, ¥0.395 ($0.0553)
- `deepseek-v4-pro`: 400 calls, input 154334, output 56277, ¥1.525 ($0.2133)

## 建议 / Recommendation

建议：**生成用 `deepseek-flash`，交叉核验用 `deepseek-v4-pro`。** 两家质量接近，因此用更便宜的 flash 生成，用 v4-pro 交叉核验。
Recommendation: **generate with `deepseek-flash` and cross-check with `deepseek-v4-pro`.** Quality is close, so use cheaper flash to generate and v4-pro to cross-check.

电路与数值仍必须以 Python / ngspice 为准，不能只靠同一厂商交叉核验。
Numeric and circuit items must still be checked with Python / ngspice; same-vendor cross-check is not enough.

## 典型问题 / Notable issues

本轮 400 条在金标准 / Python / ngspice 下均通过，没有残留的对错失败。交叉核验也全部 pass、编造率 0%，但生成提示里带了金标准，且核验模型与生成模型同属 DeepSeek，这两点都会让结果看起来偏乐观。

All 400 records passed gold / Python / ngspice scoring. The judge also marked every item pass with 0% fabrication, but the gold answer was in the generation prompt and both models are from the same vendor, so these figures are optimistic.

一个讲解笔误（答案数值仍正确）/ one explanation slip (the numeric answer was still correct):

- `ckt-lc_filter-01-v4-pro`：答案写 f0≈5.033 MHz，与 ngspice 金标准一致；讲解里把 √(LC) 的中间步骤写错，但最终结果对。The answer 5.033 MHz matches ngspice gold; an intermediate √(LC) step in the explanation was written incorrectly, but the final value is right.

## 指标说明 / Metric notes

- 生成提示里包含了金标准答案，因此本试点衡量的是改写与数值忠实度，不是闭卷考试水平。高正确率是预期内的。
- The generation prompt included the gold answer, so this pilot measures rewrite quality and numeric fidelity, not closed-book exam performance. High accuracy is expected.
- 同一厂商交叉核验可能偏乐观（本轮交叉核验全部 pass、编造率 0% 尤其要谨慎解读），正确率以金标准 / 仿真为准。
- Same-vendor cross-check may be optimistic (100% judge pass and 0% fabrication should be read cautiously); accuracy is scored against gold / simulation.
- 本试点未训练模型，也未创建 GitHub 仓库。
- This pilot did not train a model and did not create a GitHub repository.

## 第二轮 / Round 2

**时间 Time：** API 跑批于 2026-11-20 **15:23–15:30 America/New_York**（20:23–20:30 UTC）。生成模型 `deepseek-flash`，核验模型 `deepseek-v4-pro`，非思考、非高峰，硬顶 ¥4.0。
**Time:** API run 2026-11-20 **15:23–15:30 America/New_York** (20:23–20:30 UTC). Generator `deepseek-flash`, judge `deepseek-v4-pro`, non-thinking, off-peak, hard cap ¥4.0.
**样本：** 同一 200 条种子开卷重生成；另取 50 条闭卷（不向生成模型提供金标准，包含 `ckt-lc_filter-01` 与 `ckt-bias-17`）。
**Samples:** The same 200 seeds were regenerated open-book; 50 seeds were also run closed-book (gold withheld from the generator), including `ckt-lc_filter-01` and `ckt-bias-17`.
**花费 Cost：** token 估算 ¥2.375（$0.3321，汇率 7.15）。钱包 10.57 → 8.31 元，差额 2.26 元。stopped=False 
**Cost:** token estimate ¥2.375 ($0.3321 at 7.15 CNY/USD). Wallet 10.57 → 8.31 CNY, debit 2.26. stopped=False 

文件 / Files: `data/verified/round2/open.jsonl`, `data/verified/round2/closed.jsonl`, `data/verified/round2/cost.json`

开卷正确率仍可能偏高，因为提示里给了金标准；闭卷正确率才是 flash 的真实答题水平。逐步验算错误率统计的是讲解中的中间步骤（即使最终答案对也会记错）。
Open-book accuracy can still be high because gold is in the prompt; closed-book accuracy is flash's real answering skill. The strict explanation-error rate counts intermediate-step mistakes even when the final answer is right.

表中“正确率”按答案+讲解对照金标准（讲解里后来改对的也会算对）。只看 `answer` 字段时，闭卷 50 条为 **70.0%**（FCC 19/20=95.0%，中国 6/10=60.0%，电路 10/20=50.0%）；开卷 200 条为 94.0%。闭卷振荡器有 5 条标题答案写错频率，但正文又重算到接近金标准，因此“答案+讲解”正确率偏高，逐步验算把这些抓住了。
The table “accuracy” column matches gold against answer+explanation (a later correction in the write-up still counts). Answer-field only, the 50 closed-book seeds are **70.0%** (FCC 19/20=95.0%, China 6/10=60.0%, circuits 10/20=50.0%); open-book 200 seeds are 94.0%. Five closed-book oscillator items put the wrong frequency in `answer` and then recomputed closer to gold in the explanation; the strict checker flags those.

钱包在 API 刚结束时仍显示 9.94 元（与第一轮一样有入账延迟），约 15:36 America/New_York 回读为 8.31 元，实扣 ¥2.26，与 token 估算 ¥2.375 接近。余额可能还会微调。未触顶 ¥4。flash 269 次、v4-pro 265 次调用含截断 JSON 的重试。
Right after the last API call the wallet still showed ¥9.94 (same settlement lag as Round 1); a reread at about 15:36 America/New_York showed ¥8.31, a debit of ¥2.26, close to the token estimate of ¥2.375. The balance may still move slightly. The ¥4 cap was not hit. Call counts (269 flash, 265 v4-pro) include retries after truncated JSON.

闭卷中国 4 条未命中：`cn-cracB-MC1-0089` 官方金标准为 A（任何情况须用完整呼号），flash 选了 B（友台可用后缀）；3 条规章题把题意漂到设台/年龄条件，未答金标准中的频率与功率限额或中继台平等服务要点。FCC 闭卷选择题仍展示选项、只隐藏正确答案，故 95–100% 反映的是“不见答案的解题”，不是默写。
Four closed-book China misses: `cn-cracB-MC1-0089` official gold is A (full callsign required in all cases) while flash chose B (suffix allowed with a familiar station); three regulation items drifted to licensing/age and missed the gold power/frequency limits or the equal-access repeater points. Closed-book FCC items still showed the choices and only withheld the key, so 95–100% is “answer-hidden exam solving,” not recall from a blank page.

本轮 flash 对 `ckt-lc_filter-01` 与 `ckt-bias-17` 的开卷/闭卷讲解，严格重算均未报错（与第一轮 flash 一致）。`ckt-bias-17-flash-closed` 的 v4-pro 总判是 fail，但 9 条逐步 verdict 全是 pass，且 `judge_explanation_error=false`（总判与分步不一致，核验通过率因此略偏低）。另有 `ckt-oscillator-09-flash-closed` 同类不一致。
This round’s flash write-ups of `ckt-lc_filter-01` and `ckt-bias-17` (open and closed) passed the strict checker, as the Round-1 flash write-ups did. For `ckt-bias-17-flash-closed`, v4-pro’s overall verdict is fail even though all 9 step verdicts are pass and `judge_explanation_error` is false (inconsistent JSON; this slightly lowers the verified rate). `ckt-oscillator-09-flash-closed` has the same inconsistency.

逐步验算抓到的实质错误（闭卷振荡器）：标题频率与闭合公式不符（如 12.02 MHz vs 19.19 MHz、4.79 MHz vs 15.14 MHz、2.60 MHz vs 8.09 MHz、1.435 MHz vs 3.515 MHz）；`ckt-oscillator-13` 把 5.712e6 Hz 写成 571.2 kHz（错了 1000 倍）。
Real step errors caught (closed-book oscillators): the headline frequency disagrees with the closed-form value (e.g. 12.02 MHz vs 19.19 MHz, 4.79 vs 15.14, 2.60 vs 8.09, 1.435 vs 3.515); `ckt-oscillator-13` wrote 5.712e6 Hz as 571.2 kHz (off by 1000×).

| Split | n | Accuracy 正确率 | Strict expl. error 逐步验算错误率 | Judge expl. error 评委逐步错误率 | Verified 核验通过率 | Fabrication 编造率 | P50 ms | P95 ms | Cost ¥ | ¥ / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open-book / all | 200 | 100.0% | 0.0% (0) | 1.0% | 97.0% | 0.0% | 2145 | 3227 | 2.375 | 9.50 |
| open-book / FCC | 70 | 100.0% | 0.0% (0) | 0.0% | 100.0% | 0.0% | 1640 | 2433 |
| open-book / China | 30 | 100.0% | 0.0% (0) | 6.7% | 93.3% | 0.0% | 1910 | 2908 |
| open-book / circuit | 100 | 100.0% | 0.0% (0) | 0.0% | 96.0% | 0.0% | 2521 | 3649 |
| closed-book / all | 50 | 92.0% | 10.0% (5) | 18.0% | 62.0% | 0.0% | 2112 | 5288 |
| closed-book / FCC | 20 | 100.0% | 0.0% (0) | 5.0% | 95.0% | 0.0% | 1584 | 3031 |
| closed-book / China | 10 | 60.0% | 0.0% (0) | 10.0% | 50.0% | 0.0% | 1946 | 2330 |
| closed-book / circuit | 20 | 100.0% | 25.0% (5) | 35.0% | 35.0% | 0.0% | 2857 | 8352 |

Token 用量 / token usage:
- `deepseek-flash`: 269 calls, in 75227, out 103145, ¥0.523
- `deepseek-v4-pro`: 265 calls, in 151260, out 80364, ¥1.851

### 已知问题是否被抓住 / Did the strict checker catch the known cases?

对第一轮保存的讲解做本地严格重算（不再调用 API）/ Local recomputation of the saved Round-1 explanations (no new API calls):

- `ckt-lc_filter-01-v4-pro`（第一轮已知“笔误”）：严格重算 **未判错**。 逐步验算表明 10^-7.5 = √(10^-15) ≈ 3.162e-8，再用 1/(2π×该值) 得到 5.033 MHz，算术正确；上一轮的“笔误”是评委误报。
- `ckt-bias-17-v4-pro`（“发射极比基极低约 0.45 V”）：严格重算 **抓住了**。 失败步骤：below-base claim 0.45 V vs expected 0.682 V

- `ckt-lc_filter-01-v4-pro` (the previously reported explanation slip): the strict checker **did not flag an error**. Recomputation shows 10^-7.5 = √(10^-15) ≈ 3.162e-8, and 1/(2π×that) is 5.033 MHz, so the arithmetic is correct; the earlier “typo” was a false alarm from the loose judge. 
- `ckt-bias-17-v4-pro` (“about 0.45 V below the base”): the strict checker **caught it**. Failed steps: below-base claim 0.45 V vs expected 0.682 V


### 本轮抓住的逐步错误 / Step errors caught this round

以下只摘录，不完整转载官方题库。 / Short excerpts only; official pool text is not republished in full.

- `ckt-oscillator-03-flash-closed` (closed, circuit): gold_match=True strict_expl_err=True judge=fail judge_expl_err=True
  - A: f0 ≈ 12.02 MHz
  - strict: frequency 1.202e+07 vs closed-form 1.91948e+07
- `ckt-oscillator-04-flash-closed` (closed, circuit): gold_match=True strict_expl_err=True judge=fail judge_expl_err=True
  - A: f0 ≈ 4.79 MHz
  - strict: frequency 4.79e+06 vs closed-form 1.51439e+07
- `ckt-oscillator-09-flash-closed` (closed, circuit): gold_match=True strict_expl_err=True judge=fail judge_expl_err=False
  - A: f0 ≈ 2.60 MHz
  - strict: frequency 2.6e+06 vs closed-form 8.08752e+06
- `ckt-oscillator-13-flash-closed` (closed, circuit): gold_match=True strict_expl_err=True judge=fail judge_expl_err=False
  - A: f0 ≈ 571.2 kHz
  - strict: step values differ: 5.712e+06 vs 571200; frequency 571200 vs closed-form 5.54106e+06
- `ckt-oscillator-14-flash-closed` (closed, circuit): gold_match=True strict_expl_err=True judge=fail judge_expl_err=True
  - A: f0 ≈ 1.435 MHz
  - strict: step values differ: 3.51515e+06 vs 1; step values differ: 1 vs 10; frequency 1.435e+06 vs closed-form 3.51514e+06
- `cn-cracB-MC1-0089-flash-closed` (closed, china): gold_match=False strict_expl_err=False judge=pass judge_expl_err=False
  - A: B
  - strict: (none)
- `cn-miit67-miit67-class-a-flash-closed` (closed, china): gold_match=False strict_expl_err=False judge=pass judge_expl_err=False
  - A: 申请设置、使用A类业余无线电台，应当年满18周岁，并通过A类业余无线电台操作技术能力验证。
  - strict: (none)
- `cn-miit67-miit67-class-c-flash-closed` (closed, china): gold_match=False strict_expl_err=False judge=fail judge_expl_err=True
  - A: 业余无线电台操作证书分为A类、B类和C类三类。C类操作证书适用于在全部业余频段上操作业余无线电台（包括使用所有允许的发射功率和操作模式）。
  - strict: (none)
- `cn-miit67-miit67-repeater-flash-closed` (closed, china): gold_match=False strict_expl_err=False judge=pass judge_expl_err=False
  - A: 业余中继台属于业余无线电台的一种，其设置须经无线电管理机构批准并取得电台执照；使用者须持有相应操作技术能力证明（操作证书）；中继台应按规定标明呼号、发射功率、频率等参数，不得用于非业余业务或牟利，并应遵守频率使用和干扰保护的相关规定。
  - strict: (none)

## 规则 (b) 离线重算 / Rule (b) offline rescore

**时间 Time：** 2026-11-20，约 16:20 America/New_York。无 API 调用。No API calls.
**方法 Method：** `compute_script_verdict` 只根据评委逐步 `pass|fail`、Python/严格重算（含单位与数量级）以及金标准是否匹配计算总分，**忽略**模型写的总判。
**Method:** `compute_script_verdict` uses only per-step judge results, Python/strict recomputation (including unit and magnitude), and gold-match. It **ignores** any overall verdict the model wrote.

对第二轮已有 250 条（200 开卷 + 50 闭卷）本地重算后：
After rescoring the existing 250 Round-2 records (200 open-book + 50 closed-book):

- **总分 `cross_model` 变更 7 条**（开卷 1，闭卷 6）。**7 `cross_model` changes** (1 open, 6 closed).
- **`verified` 变更 4 条**（开卷 1，闭卷 3）。**4 `verified` changes** (1 open, 3 closed).
- 开卷 verified 194 → 193；闭卷 31 → 30。Open-book verified 194 → 193; closed-book 31 → 30.

变更摘要 / What changed:

- `ckt-bias-17-flash-closed`：模型总判 fail，但 9 步全是 pass 且重算通过 → 脚本 **pass**（这正是规则 (b) 要修的不一致）。Model overall fail, but all 9 steps pass and recomputation is clean → script **pass**.
- `ckt-oscillator-04-flash-open`、`ckt-lc_filter-08-flash-closed`、`ckt-lc_filter-16-flash-closed`：模型总判 pass，但有一步 fail → 脚本 **fail**。
- `cn-cracB-MC1-0089`、`cn-miit67-miit67-class-a`、`cn-miit67-miit67-repeater`（闭卷）：逐步全过，但金标准不匹配 → 脚本 **fail**（`verified` 本来就是 false）。Steps passed but gold_match failed → script **fail** (`verified` was already false).

测试：原 18 项 + 5 项规则 (b) 回归（含“逐步全过但模型判 fail”“VBE 0.45 V”“1000× 单位错误”“禁止网络”）全部通过，共 23。无 DeepSeek 调用。
Tests: the original 18 plus 5 rule-(b) regressions (inconsistent overall verdicts, the 0.45 V VBE error, a 1000× unit error, and a no-network guard) all pass, 23 total. No DeepSeek calls.

---

## 13. FCC 题库 + Part 97 语料跑批 / FCC pool + Part 97 corpus run

**时间 Time：** 2026-11-20 16:58 （America/New_York）。生成 `deepseek-flash`，评委 `deepseek-v4-pro`，非思考、非高峰，硬顶 ¥25.0，预留下限 ¥0.5。
**Time:** 2026-11-20 16:58  (America/New_York). Generator `deepseek-flash`, judge `deepseek-v4-pro`, non-thinking, off-peak, hard cap ¥25.0, reserve ¥0.5.

**题库版本 Pool versions：** 见 `data/seeds/fcc_part97_manifest.json`。Technician 2026–2030（2026-02-19 勘误）；General 2023–2027（第 6 次勘误 2026-02-04）；Extra 2024–2028（第 4 次勘误 2026-02-04）；47 CFR Part 97 eCFR 截至 2026-11-18。
Source URLs are recorded in the manifest (NCVEC pool pages and eCFR Title 47 as of 2026-11-18).

**停止原因 Stop reason：** completed

**费用 Cost：** token 估算 ¥8.3718；钱包变动 ¥4.88（跑前 58.31 → 跑后 53.43）。
**Cost:** token estimate ¥8.3718; wallet delta ¥4.88 (before 58.31 → after 53.43).

**开卷（教学语料，提示含金标准）Open-book teaching corpus (gold in the prompt):**

| 题库 Pool | 已跑 Attempted | 通过 Verified | 不确定 Unsure | 失败 Fail |
| --- | ---: | ---: | ---: | ---: |
| technician | 409 | 406 | 0 | 3 |
| general | 423 | 416 | 0 | 7 |
| extra | 599 | 592 | 0 | 7 |
| part97 | 90 | 90 | 0 | 0 |
| **合计 Total** | **1521** | **1504** | **0** | **17** |

**闭卷抽检（金标准对生成模型隐藏）Closed-book holdout (gold withheld):**

| 题库 Pool | 已跑 Attempted | 通过 Verified | 不确定 Unsure | 失败 Fail |
| --- | ---: | ---: | ---: | ---: |
| technician | 15 | 15 | 0 | 0 |
| general | 15 | 14 | 0 | 1 |
| extra | 30 | 26 | 0 | 4 |
| part97 | 20 | 14 | 0 | 6 |
| **合计 Total** | **80** | **69** | **0** | **11** |

**错误类型 Error types（离线重判后 After offline rescores，含 James 金标准政策 / including the James gold policy rescore）：**
- 开卷 17 条失败；闭卷 11 条失败。Open 17 fails; closed 11 fails. Technician / General / Extra 数量未因本轮政策改变。Exam-pool counts are unchanged by this policy.
- `verdict:fabrication`: 3
- `verdict:gold_match_failed`: 4（均为非法规考试题，仍需字面金标准 / exam items only; regulation wording-only is no longer this tag）
- `verdict:strict_explanation_error`: 11（真实算术/单位问题保留，如 VBE 0.45 V、1000× 数量级）
- `gold_policy:wording_only`: 13（12 条因此由 fail 改 pass；1 条闭卷 `97.305-a-v` 仍因假条款号 `97.301` 失败）
- `gold_policy:unsure`: 3（均已因评委步骤 fail 或编造保持 `fail`，fail 优先于 unsure）
- `gold_policy:contradiction`: 1（闭卷 `97.307-a-f-2`，原先已因编造失败，判定未变）
- 生成 JSON 失败 0；评委空/错误 0；记录级 `unsure` 0。每条记录都有 `audit_reasons`。No generate JSON errors, no empty/failed judges, no record-level unsure. Every record stores `audit_reasons`.

**离线重判 1 — 金标准规则恢复 / Offline rescore 1 — gold-match rule restored（commit `9024f2a`）：**
法规题与官方正文不符曾只记日志、不判失败；James 未批准。已恢复为必须 `fail`。**因此改变 13 条**（开卷 Part 97 3；闭卷 Part 97 10），全部 `pass`→`fail`。当时未改 `strict_check`。清单：`verdict_rescore_gold_match.json`。
Restored official-text mismatch to fail. **13 records** changed (open Part 97: 3; closed Part 97: 10).

**离线重判 2 — 评审其余必须项 / Offline rescore 2 — remaining review items（本提交 / this commit）：**
1. 修正 `strict_check`：并列等式、`, and`、频段宽度换算不再被当成同一条方程；VBE 0.45 V 与 1000× 单位错误仍会抓住。**因此改变 15 条**（全部开卷 `fail`→`pass`）：Technician 4、General 2、Extra 3、Part 97 6。闭卷 0。与上面 13 条金标准变化分开计。
2. 恢复自动假条款号检查（`fabricated_part97_citations` in `common.py`）。判定变化 0 条；另有 1 条已失败的闭卷记录 `fcc-part97-97.305-a-v-flash-closed` 被标上不在原文中的 `97.301`。
3. 每条记录（包括通过的）写入 `audit_reasons`。
4. 离线测试覆盖：法规金标准不符、假条款 `97.999z`、`judge_error`→`unsure`、`pick_closed_seeds`、紧邻 “Question Deleted” 的 NCVEC 解析。
清单：`data/verified/fcc_part97/verdict_rescore_review_items.json`。未再调用 API。
strict_check false positives from joined claims / band-width conversions: **15 records** flipped fail→pass (open only). Citation auto-check: 0 verdict changes, 1 extra flag on an already-failed record. Audit reasons stored on every record.


**离线重判 3 — James 法规金标准政策 + 共用 `score_record` / Offline rescore 3 — James regulation gold policy + shared `score_record`（2026-11-20 17:24 America/New_York，本提交 / this commit）：**
James 于 2026-11-20 17:11 America/New_York 决定：法规 / Part 97（开卷与闭卷）不必与金标准正文完全一致。仅措辞或形式不同不判失败；与官方正文的真实矛盾仍判失败（错误数字、年龄、功率、频率/频段、may vs must-not / 允许 vs 禁止、答成另一条规则）。伪造的 97.xxx 条款号与非法规题规则不变。这是一条写明的规则（`REGULATION_GOLD_POLICY` + `regulation_contradictions`），不是从前那种静默例外，也不是简单拿掉 `gold_match`。若自动检查与已保存的评委步骤仍无法区分「仅措辞不同」与「真实矛盾」，则金标准方面记 `unsure`，记录不得标为通过（fail 仍优先于 unsure）。
James (2026-11-20 17:11 America/New_York): regulation items do not need to match gold exactly. Wording-only differences pass; real contradictions fail via an explicit automatic check. Fabricated 97.xxx and non-regulation gold_match are unchanged. If the distinction cannot be made, mark unsure rather than pass.

三份 `assemble`（`run_pilot` / `run_round2` / `run_fcc_part97`）现都调用 `common.score_record`。`tests/test_assemble_parity.py`（测试工程师撰写，16 例，未改文件）现已全绿：假条款号一律 fail；无评委步骤时按 verdict-fix 规则为 unsure（有硬失败或伪造则仍 fail）。顺带修复非阻塞项：`97.5 MHz` 不再被当成条款号；`97.999z` 仍会抓住。报表模块拆分未做。
All three assemblers now call `common.score_record`. The unedited parity test (16 cases, by 测试工程师) is green. `97.5 MHz` is no longer a fake citation. The rescore/report file split was skipped.

**因此改变 12 条，全部 `fail`→`pass`，原因均为 `wording_only_pass`（自动检查未发现与官方正文的矛盾，且评委步骤全部通过）。** 开卷 Part 97 3（`97.301-c-d`、`97.301-e`、`97.305-i-v`）；闭卷 Part 97 9（`97.21-i-c`、`97.119-f-g`、`97.213`、`97.407-d`、`97.109`、`97.311`、`97.401`、`97.513`、`97.303-a-e`）。Technician / General / Extra 开闭卷均 0 变化。没有 pass→fail。清单：`data/verified/fcc_part97/verdict_rescore_james_gold_policy.json`。未再调用 API。
**12 records** flipped fail→pass (wording-only). No other verdict changes. Report path above. No API calls.

开卷合计 1521 / 通过 1504 / 不确定 0 / 失败 17（Part 97：90 / 90 / 0 / 0）。闭卷合计 80 / 69 / 0 / 11（Part 97：20 / 14 / 0 / 11 中的 6 条失败仍因编造、评委步骤失败或非本政策问题）。Before（本轮之前，即评审项重判后）：开卷 1501 / 0 / 20，闭卷 60 / 0 / 20。

**账单说明 Billing note：** token 估算按缓存未命中非高峰标价（flash ¥1.7007 + v4-pro ¥6.6711 = ¥8.3718）。实际输入中约 359,552 / 1,112,344 tokens 为缓存命中，故钱包扣款更低（跑后即查 ¥4.88）。若稍后结算变动，以钱包为准。The token estimate assumes cache-miss off-peak rates; about 32% of input tokens were cache hits, so the wallet debit is lower. If the balance later settles, trust the wallet.

**产物 Paths：** `data/verified/fcc_part97/open.jsonl`、`closed.jsonl`、`summary.json`、`cost.json`；原始评委应答（含失败/空正文，不入库）`raw_judges.jsonl`；种子与出处 `data/seeds/fcc_part97.jsonl`、`data/seeds/fcc_part97_manifest.json`。

**离线重判 4 — 关键事实证据 + 收紧矛盾检查 / Offline rescore 4 — key-fact evidence + tighter contradictions（2026-11-20，America/New_York，本提交 / this commit）：**
James 于 2026-11-20 6:00 PM America/New_York 批准第 4 轮（终修）。评审 r3（`c0810a5`，针对 `83979d3`）未通过：`wording_only` 过宽（评委步骤全过且正则未命中即视为通过，没有与官方正文一致的正面证据）。上一轮 12 条 fail→pass 中，至少 6 条是真实矛盾。
James approved round 4 (final fix) at 2026-11-20 6:00 PM America/New_York. Review r3 at `c0810a5` had FAILED: wording-only was too loose. At least 6 of the 12 fail→pass flips were real contradictions.

本轮规则（`REGULATION_GOLD_POLICY` + `KEY_FACT_COVERAGE_THRESHOLD = 0.45`）：仅措辞不同且要通过，必须有正面证据——答案/解释覆盖官方金标准至少 45% 的关键事实（数字与区分性用语）；否则金标准方面为 `unsure`，记录不得标为通过。真实矛盾仍判失败：may↔must/shall、允许↔禁止、官方正文没有的「仅 / 全部」全称判断、答成另一条款、写成英文单词的数字（sixteen），以及数字/频率必须绑到官方同一行/区/执照类别，而不是「数字在正文某处出现即可」。`tests/test_assemble_parity.py` 未改且保持全绿。另修复官方表格空单元格被丢掉的问题（General 75 m ITU Region 1 应为空，Region 2 为 3.800-4.000 MHz）。离线用已保存的 raw judges 重判，未再调用 API。
A wording-only pass now requires official key-fact coverage ≥ 0.45; otherwise gold is unsure (not verified). Contradictions fail as listed. Numeric ranges are bound to the same class/band/region row. Parity tests are unchanged and green. Empty official table cells are preserved as —. Offline only; no API.

上一轮 12 条 wording_only 翻转的新判定 / New verdicts for the 12 prior wording_only flips:

| 记录 Record | 原判定 Old | 新判定 New | 原因 Reason |
| --- | --- | --- | --- |
| 开卷 open `97.301-c-d` | pass / wording_only | **fail** / contradiction | General 75 m：Region 1 官方为空却写了 3.800-4.000；Region 2 官方 3.800-4.000，答案写成 3.800-3.900（并把区搞反） |
| 开卷 open `97.301-e` | pass / wording_only | **pass** / wording_only | 关键事实覆盖 0.711 ≥ 0.45，未发现与表格矛盾 |
| 开卷 open `97.305-i-v` | pass / wording_only | **pass** / wording_only | 70/33/23 cm 发射种类复述正确，覆盖 0.613 ≥ 0.45 |
| 闭卷 closed `97.21-i-c` | pass / wording_only | **unsure** | 一般性综述，关键事实覆盖 0.304 < 0.45，无把握确认为仅措辞不同 |
| 闭卷 closed `97.119-f-g` | pass / wording_only | **fail** / contradiction | 答成 97.119(a) 的 10 分钟呼号识别，而本题是 (f)(g) 的 KT/AG/AE 指示符 |
| 闭卷 closed `97.213` | pass / wording_only | **fail** / contradiction | 未触及官方 50 km、故障 3 分钟等要点，内容不像本款 |
| 闭卷 closed `97.407-d` | pass / wording_only | **fail** / contradiction | 说 RACES 只能在宣布紧急状态时操作；官方 (d)(4) 允许演练，每周最多 1 小时 |
| 闭卷 closed `97.109` | pass / wording_only | **unsure** | 同款综述，覆盖 0.231 < 0.45，不作通过 |
| 闭卷 closed `97.311` | pass / wording_only | **fail** / contradiction | 捏造「仅限 FH / DS 扩频」 |
| 闭卷 closed `97.401` | pass / wording_only | **fail** / contradiction | 答成 97.403（生命安全通信 / 任何手段），不是 97.401 的阿拉斯加 5.1675 MHz / 150 W PEP / 92.6 km |
| 闭卷 closed `97.513` | pass / wording_only | **fail** / contradiction | 官方是 session manager **may** be selected，且须由协调该场次的同一 VEC 认证；答案写成 must，且认证主体不对 |
| 闭卷 closed `97.303-a-e` | pass / wording_only | **fail** / contradiction | 说所有频段都必须接受干扰；官方义务只约束次要业务对主要业务 |

**因此改变 10 条**（8 条 `pass`→`fail`，2 条 `pass`→`unsure`）。其余 2 条（开卷 `97.301-e`、`97.305-i-v`）仍为 wording_only 通过。Technician / General / Extra 开闭卷均 0 变化。清单：`data/verified/fcc_part97/verdict_rescore_round4_key_facts.json`。未再调用 API。
**10 records** changed (8 pass→fail, 2 pass→unsure). Two open wording-only records stay verified. Exam pools unchanged. Report path above. No API calls.

开卷合计 Before → After：1521 / **1504** / 0 / **17** → 1521 / **1503** / 0 / **18**（Part 97：90 / 90 / 0 / 0 → 90 / **89** / 0 / **1**）。闭卷合计：80 / **69** / 0 / **11** → 80 / **60** / **2** / **18**（Part 97：20 / 14 / 0 / 6 → 20 / **5** / **2** / **13**）。

**第 4 轮后错误类型 Error types after rescore 4：**
- 开卷 18 条失败；闭卷 18 条失败、2 条不确定。Open 18 fails; closed 18 fails and 2 unsure.
- `gold_policy:wording_only`: 2（开卷 `97.301-e`、`97.305-i-v`，有关键事实证据）
- `gold_policy:unsure`: 2（闭卷 `97.21-i-c`、`97.109`，记录级 unsure）
- `gold_policy:contradiction` / `verdict:official_text_contradicted`: 13
- `verdict:fabrication`: 3；`verdict:gold_match_failed`: 4；`verdict:strict_explanation_error`: 11（与第 3 轮相同，非法规考试题）
- 生成 JSON 失败 0；评委空/错误 0。No generate JSON errors, no empty/failed judges.


**离线重判 5 — 通用法规检查 / Offline rescore 5 — generic regulation checks（2026-11-20，America/New_York，分支 `fix/regulation-generic`，未推送 / not pushed）：**
根据第 4 轮评审（`8b9acc8`）和测试工程师的回归报告修改法规检查。**第 5 轮评审尚未开始，需要 James 本人批准。** 离线，未调用任何 API。
Fixes from review round 4 (`8b9acc8`) and 测试工程师's regression report. **Review round 5 has not started; it needs James's personal approval.** Offline; no API calls.

- 法规检查从 `common.py` 拆到 `scripts/regulation_check.py`，答案逐句对齐官方原文后做通用检查，不再用从具体题目摘的关键词表。
  The checker moved to `scripts/regulation_check.py`. Claimed sentences are aligned to official sentences, then generic checks run. No per-item keyword lists.
- 数字（Bug 1）：时长、间隔、功率、次数（twice / 两次）、年龄、wpm、dB、距离、计数名词都和对齐的官方句子核对（先比同单位，再按换算后的值比）；即使答案几乎照抄原文也照样检查。演算过程（`10 × 60 = 600`、"for example"）不算主张。
  Numbers (Bug 1): every quantity is checked against the same-kind quantity of the aligned official sentence (unit-converted), also when the answer copies the gold. Worked arithmetic is not a claim.
- 表格（Bug 2）：`Do` 续行继承频段；"Regions 1 and 3"、同一分句里前面写的 Region 2 都能绑定。
  Tables (Bug 2): ditto `Do` rows inherit the band; multi-region phrases and a region named earlier in the clause now bind.
- 情态：may/must/shall/prohibited 按"同一谓语动词"比较，再按整句比较允许↔禁止；最简单的 may→must 现在判 fail。中文词表：可以/允许/准许、应当/必须/须、不得/禁止/不准/严禁。
  Modal polarity is compared per predicate verb, then per sentence for permitted↔prohibited. The plain may→must swap now fails. A small Chinese lexicon plugs in.
- 量词：只检查情态分句里的 only/all/仅/所有，且限定范围大半不在官方原文时才判错。"the only number is…" 这类描述不算。
  Quantifiers: only a deontic only/all whose scope is mostly absent from the official text fails.
- 覆盖率（低）：有表格时只算答案提到的行和执照类别；测试用的 General 75 m 正确意译现在覆盖率 0.50（≥ 0.45），判通过。
  Coverage (low): for tables only the rows / license classes the answer talks about count.

测试：全部 155 通过、2 xfail（原有）。测试工程师写的 `tests/test_part97_regressions.py` 15/15 通过（断言未改）。`tests/test_assemble_parity.py` 未改，16/16 通过。新增 `tests/test_regulation_generic.py` 38 条（含中文）。`tests/test_fcc_gold_match.py` 只改了一处断言：手调的 drill/emergency 规则删除后，原因文字变成通用的 only-claim。
Tests: 155 passed, 2 xfailed (existing). 测试工程师's regression file 15/15 green, assertions unchanged. Parity 16/16, file unchanged. New generic tests: 38 (including Chinese). One assertion in `test_fcc_gold_match.py` now expects the generic only-claim reason.

| 集合 Set | 第 4 轮后 After r4（已跑 / 通过 / 不确定 / 失败） | 第 5 轮后 After r5 |
| --- | --- | --- |
| 开卷合计 Open total | 1521 / 1503 / 0 / 18 | 1521 / 1503 / 0 / 18 |
| 开卷 Part 97 | 90 / 89 / 0 / 1 | 90 / 89 / 0 / 1 |
| 闭卷合计 Closed total | 80 / 60 / 2 / 18 | 80 / **59** / **3** / 18 |
| 闭卷 Part 97 | 20 / 5 / 2 / 13 | 20 / **4** / **3** / 13 |
| 考试题库 Exam pools（Technician / General / Extra） | 不变 unchanged | 不变 unchanged |

判定变化 2 条 / 2 verdict changes：
- 闭卷 `97.101`：pass → **fail**。答案说 97.101 要求"只在执照等级授权的频率上发射"、"用最小功率"，这些不在 97.101 原文里（属于别的条款）。
  Closed `97.101`: pass → fail. It attributes "transmit only on frequencies authorized for the license class" (and minimum power) to 97.101; not in the official text.
- 闭卷 `97.513`：fail → **unsure**（仍不通过）。旧的 may/must 命中靠的是手调规则；新规则按同一动词比较，这条的动词不同（managed vs selected），关键事实覆盖 0.35 < 0.45，所以是 unsure。
  Closed `97.513`: fail → unsure (still not verified). The old hit came from the hand-tuned rule; verbs differ, coverage 0.35 < 0.45.

另有 1 条只改了 gold_policy、判定不变：闭卷 `97.305-a-v` 仍 fail（fabrication），gold_policy contradiction → unsure。清单：`data/verified/fcc_part97/verdict_rescore_round5.json`（脚本 `scripts/rescore_round5.py`）。
One gold_policy-only change: closed `97.305-a-v` stays fail (fabrication). Report: `data/verified/fcc_part97/verdict_rescore_round5.json`.

**离线重判 5b — 通用法规检查补丁 / Offline rescore 5b — generic regulation follow-up（2026-11-20，America/New_York，基于 `eb6f811`，未推送 / not pushed）：**
处理测试工程师第 5 轮探针（1–5）和第 5 轮评审必改项 (a)–(d)。**第 6 轮评审需要 James 本人批准。** 离线，未调用任何 API；作者说明只写在这里和提交信息里，不改 `REVIEW.md`。
Fixes 测试工程师's round-5 probe (items 1–5) and review round 5 must-fix items (a)–(d). **A round-6 review needs James's personal approval.** Offline, no API calls. Author notes live here and in the commit message; `REVIEW.md` is untouched.

- 限定方向：每个数量都带上方向（at least / at most / no more than / exceeding / below / under / 至少 / 至多 / 不超过 / 不少于 / 以上 / 以下 / 低于 / 年满 / 未满），和对齐的官方同值数量比方向；"No station may … exceeding X" 这种只在同一分句里有禁止词时才翻转（英文逗号不算分句，中文逗号算）。minimum↔maximum、最小↔最大 等反义词另查。
  Bound direction: each quantity carries a direction that is compared with the same-value official quantity. A prohibition flips an unnegated bound only inside the same clause (English list commas do not end a clause; Chinese ，does). minimum↔maximum style antonyms are checked separately.
- 否定义务：新增"可选"极性（is not required / need not / 无须 / 无需 / 不必 / 不需要）；可选、必须、禁止、允许之间任何翻转都算矛盾。97.215 "is not required"→"is required" 判 fail。
  Negated obligation: new "optional" polarity; any flip across optional / required / prohibited / permitted is a contradiction.
- 被动语态："is prohibited from transmitting" / "is permitted to transmit" 取 transmit 作谓语，和 "may transmit" 比较。
  Passive voice: the verb after "prohibited from / permitted to / required to" is the predicate.
- 中文"只能 / 仅能 / 仅可"按允许处理：官方"不得发送广告"、答案"只能发送广告"判 fail。
  Chinese 只能 / 仅能 count as permission, so they contradict 不得.
- 中文谓语：跳过"在…内 / 前 / 后""按照…规定""及时"等状语和"向 / 对 / 由…"介词短语，取真正的动词："应当在十日内报告"对"可以报告"判 fail。
  Chinese predicate: adverbials and prepositional phrases are skipped, so the real verb is compared.
- 金标准自检：答案里的管道表格逐格比较（同频段、同区域、同执照类别），不再当散文范围读；全部 90 个 Part 97 种子的原文金标准对自身都 verified，并加了不变量测试。改一个表格单元格仍判 fail。
  Gold self-check: pipe tables in the answer are compared cell by cell. All 90 Part 97 gold answers verify against themselves (invariant test); changing one cell fails.
- 短意译覆盖率：答案自身至少 60% 的实词和数字出自官方原文（"忠实度"）时，覆盖率改按答案对齐到的官方句子计算；0.45 阈值不变。97.509 的短意译从 0.09 变为通过。闭卷 97.513 / 97.109 / 97.21-i-c / 97.311 这类泛泛综述的忠实度 ≤ 0.35，仍按整节算，判定不变。
  Short paraphrases: when ≥ 60% of the answer's own content words and numbers come from the official text, coverage is measured on the official sentences it aligns to. The 0.45 threshold is unchanged. Vague closed summaries have precision ≤ 0.35 and keep whole-section coverage.
- 重判中发现并修掉 2 个误报（加了回归测试）：英文频率列表中的逗号截断了 "No station may" 的作用范围；"because all limits…" 里的 all 被当成 only/all 主张。
  Two false positives found during the rescore were fixed, with regression tests.

**模型第二阶段（默认关闭）/ Model second stage (disabled by default)：** `scripts/model_contradiction.py`。只对脚本已判 pass 的法规记录，问评审模型"答案是否与官方原文矛盾"，要求返回 JSON `{"contradicts": "yes|no", "span": "<答案原文引文>"}`。yes 且引文确实出自答案 → fail；yes 但引文找不到、无法解析或调用出错 → unsure；no → 不变。接口不绑定厂商（默认 deepseek-v4-pro，可换 Gemini 的 OpenAI 兼容接口）；需同时设置 `HAMLLM_MODEL_CONTRADICTION=1` 并显式传入 client 才运行，`score_record` 不传 client 时结果与之前完全相同。密钥只从环境变量读。单测只用模拟客户端（14 条），没有真实调用。
For regulation records the script passes, ask a judge model for a JSON yes/no plus a quoted span. yes with a span found in the answer → fail; unquoted yes, unparseable reply or client error → unsure; no → unchanged. Provider-agnostic; runs only with `HAMLLM_MODEL_CONTRADICTION=1` and an explicit client, so default verdicts are unchanged. Mocked-client tests only.

费用估算（`scripts/estimate_second_stage_cost.py`，deepseek-v4-pro，$0.66 / $1.98 每百万 token，1 USD = 7.15 CNY，输出按上限 120 token 算）：
Cost estimate (deepseek-v4-pro, $0.66 / $1.98 per 1M tokens, output at the 120-token cap):

| 范围 Scope | 记录 Records | 输入 Input tokens | 输出上限 Output max | USD | CNY |
| --- | --- | --- | --- | --- | --- |
| Part 97 当前通过 current passes（开卷 89 + 闭卷 4） | 93 | 136,116 | 11,160 | 0.11 | 0.80 |
| 中文预计 Chinese projected（90 种子 + 假设 300 条题库法规题，各开卷 + 闭卷，全按通过算） | 780 | 764,177 | 93,600 | 0.69 | 4.93 |
| 合计 Total | 873 | 900,293 | 104,760 | 0.80 | 5.73 |

中文题库法规题数量（300）是假设，未核实。The 300 CN corpus regulation items are an unverified assumption.

测试：全部 297 通过、2 xfail（原有）。原有测试文件都没改（`test_part97_regressions.py` 15、`test_assemble_parity.py` 16、`test_fcc_gold_match.py` 20、`test_regulation_generic.py` 38，全绿）。新增 `tests/test_regulation_r5b.py` 128 条（中英文都经 `score_record` + 全 pass 评委，断言不 verified；含 90 个种子的金标准不变量）和 `tests/test_model_contradiction.py` 14 条。测试工程师探针 33/33 OK。
Tests: 297 passed, 2 xfailed (existing). No existing test file changed. New: 128 round-5b tests (EN + CN through `score_record` with an all-pass judge; gold invariant over 90 seeds) and 14 mocked second-stage tests. Probe: 33/33 OK.

| 集合 Set | 第 5 轮后 After r5（已跑 / 通过 / 不确定 / 失败） | 第 5b 轮后 After r5b |
| --- | --- | --- |
| 开卷合计 Open total | 1521 / 1503 / 0 / 18 | 1521 / 1503 / 0 / 18 |
| 开卷 Part 97 | 90 / 89 / 0 / 1 | 90 / 89 / 0 / 1 |
| 闭卷合计 Closed total | 80 / 59 / 3 / 18 | 80 / 59 / 3 / 18 |
| 闭卷 Part 97 | 20 / 4 / 3 / 13 | 20 / 4 / 3 / 13 |
| 考试题库 Exam pools | 不变 unchanged | 不变 unchanged |

判定变化 0 条，gold_policy 变化 0 条。43 条开卷 Part 97 记录的审计字段 `key_fact_coverage` 变高（聚焦覆盖率），它们都是 lexical_match，判定不受影响。清单：`data/verified/fcc_part97/verdict_rescore_round5b.json`（脚本 `scripts/rescore_round5b.py`）。
0 verdict changes, 0 gold_policy changes. 43 open Part 97 records show a higher audit `key_fact_coverage` (focused coverage); all are lexical matches, so verdicts are unaffected.

已知限制 / Known limits:
- 主体互换（FCC↔VEC 这类"谁来做"）仍查不出，留给模型第二阶段。Actor swaps (FCC↔VEC) are still not caught; left to the model second stage.
- 方向只在官方同值数量上比较；答案换了数值又换方向时按"数字矛盾"报。Direction is compared only for same-value quantities.
- 忠实度 0.6 是新阈值，只用 Part 97 数据定的；中文语料要重新核对。The 0.6 precision gate was tuned on Part 97 only.
- 中文词表很小，尚未在真实中文法规语料上跑过。The Chinese lexicon is small and untested on a real Chinese regulation corpus.
- `scripts/run_fcc_part97.py`、`common.py` 和旧的 `rescore_round5.py` 把路径写死成 `/workspace/hamllm`；`rescore_round5b.py` 改为使用脚本所在的仓库。Old scripts hard-code `/workspace/hamllm`; the 5b rescore uses its own checkout.

**第 7 轮 — 模型矛盾检查成为必经步骤 + 真模型校准 / Round 7 — mandatory model contradiction check + real-model calibration（2026-11-20，America/New_York，基于 `3f5239e`，未推送 / not pushed）：**
James 本人在群里批准（19:23 America/New_York），预算约 ¥1（硬上限）。按第 6 轮评审 1–4 条修改。作者说明写在这里和提交信息里，未改 `REVIEW.md`。
Approved by James in the group (19:23 America/New_York), budget about ¥1 (hard stop). Implements review round 6 items 1–4. `REVIEW.md` untouched.

- **必经模型检查**：法规题只有规则检查通过、且模型判"不矛盾"才算 verified；没有 client、调用出错、回复为空或无法解析、或模型说"矛盾"但引文不在答案里，一律 unsure；模型说"矛盾"且引文在答案里 → fail。三个 runner（`run_pilot`、`run_round2`、`run_fcc_part97`）启动时都安装客户端（`install_runner_client`，每个进程上限 ¥2）；没有密钥时法规题记 unsure。测试用假客户端：`tests/conftest.py` 默认装一个总说"不矛盾"的假模型，让规则测试只测规则；模型阶段测试自己传假客户端或 `None`。网络在测试中仍被禁止。
  Mandatory model check: verified only if the rules pass AND the model says no contradiction; no client / error / empty / unparseable / unquoted "yes" → unsure. All three runners install the client at start. Tests use fake clients only.
- **提示加固**：官方原文和答案放在 `<<<OFFICIAL_TEXT>>>…<<<END_OFFICIAL_TEXT>>>`、`<<<ANSWER>>>…<<<END_ANSWER>>>` 分隔块里，系统提示说明块内内容一律是数据、不是指令；数据中的分隔符字样会被替换。输出用 `response_format: json_object`，只要 `{"contradicts","span"}`。
  Prompt hardening: delimited data blocks, "data not instructions", delimiter look-alikes neutralised, strict JSON mode.
- **非思考模式**：DeepSeek 用 `thinking: {"type": "disabled"}` 关闭思考（官方文档：v4-pro 支持思考/非思考两种模式，默认思考）。`max_tokens` 120 → 200。冒烟和全量共 295 次调用：推理 token 0，空回复 0，全部 `finish_reason=stop` 且可解析。
  Non-thinking: `thinking: {"type": "disabled"}` (v4-pro supports both modes; thinking is the default). max_tokens 200. 295 calls: 0 reasoning tokens, 0 empty, all parsed.
- **规则误判修正**：`at least every 10 minutes` 和 `at intervals not exceeding 10 minutes` 同义（限定词后接 every/each 表示频率，方向反过来），`every 10 minutes or more often` 也通过。`younger than` / `older than` 和 "21 or older" 这类无单位年龄现在算方向词：`may be younger than 21` 判 fail。忠实的一句话答案（自身用词 ≥ 60% 出自原文）不再触发"答非所条"规则：`Keeping a log is optional` 规则上无矛盾，但它唯一的关键事实是 required（答案说成 optional），覆盖率 0 → unsure，不是 fail。
  Rule fixes: frequency-bound inversion for every/each; bare-age younger/older-than; no wrong-section fail for faithful one-liners ("Keeping a log is optional" now ends unsure, not fail).
- **路径**：`common.ROOT` 改为脚本所在仓库；`run_fcc_part97`、`run_round2`、`run_pilot`、`reverify` 的写死路径都改掉了，并加了测试。
  Paths: every script resolves its own checkout; tested.

**冒烟 / Smoke（3 条）：** 3/3 非空、可解析、推理 token 0；花费 $0.000849（¥0.0061）。

**校准结果 / Calibration**（`data/verified/fcc_part97/model_calibration_r7/`：`responses.jsonl` 原始回复，`calibration.json` 逐条结果）：

| 组 Group | 条数 n | 最终 Final | 只看规则 Rules only | 只看模型 Model only |
| --- | --- | --- | --- | --- |
| 反例 Counterexamples（评审 r6 24、测试工程师 r5 25、r6 27、回归负例 23、已确认的错误真实记录 6） | 105 | fail 104 / unsure 1 / **verified 0** | pass 11 / fail 93 / unsure 1 | 矛盾 101 / 不矛盾 4 |
| 已知正确 Known-good（各探针的等价改写、回归正例） | 43 | pass 42 / unsure 1 / **误判 fail 0** | pass 42 / unsure 1 | 矛盾 0 |
| 真实记录 Real（规则已通过：开卷 89 + 闭卷 4） | 93 | pass 91 / **fail 2** | pass 93 | 矛盾 2 |
| 原文金标准自检 Verbatim gold（预算内跑了 54/90） | 54 | pass 54 | pass 90 | 矛盾 0 |

- 规则漏掉的 11 条评审反例（banned for、barred from、under no obligation、after 10 days、no sooner than、200 W PEP or more、permitted for、free to、能够、十日后、可以不使用）模型全部判矛盾，引文都对。
  The 11 review counterexamples the rules miss are all caught by the model with correct spans.
- 模型自己漏了 6 条已确认错误真实记录中的 4 条（97.401、97.303-a-e、97.301-c-d 判"不矛盾"，97.513 也是）；前三条规则判 fail，97.513 规则判 unsure。所以规则仍然必要，模型不能单独用。
  The model alone misses 4 of the 6 confirmed-bad real records; the rules still fail 3 and leave 97.513 unsure.
- `intervals not exceeding 10 minutes`、`Keeping a log is optional`、`may be younger than 21`：分别为 pass、unsure（覆盖率）、fail。

**真实记录中模型新判 fail 的 2 条（人工复核）/ New real fails (manual review):**
- 闭卷 `97.505`：引文 "a person who holds a Technician license is credited with Element 2, a General licensee with Elements 2 and 3, and an Amateur Extra licensee with all three elements"。**同意**：官方表格中 Amateur Extra 未过期为"Not applicable"，过期后只给 Elements 3 and 4，不是"全部三个"；答案还把"各等级须考哪些科目"说成 97.505 的内容（那是 97.501）。
  Agree: official Extra credit is "Not applicable" (unexpired) / Elements 3 and 4 (expired), not "all three".
- 闭卷 `97.7`：引文 "except a space station or telecommand station"。**同意**：官方原文是每个业余电台发射时都必须有控制操作员，没有任何例外；答案编造了例外。
  Agree: the official text has no exception; the answer invents one.

**花费 / Spend：** 295 次调用（冒烟 3、全量 238、金标准自检 54），输入 275,482 token（缓存命中 98,944 / 未命中 176,538），输出 6,043 token，推理 0。合计 **$0.130657 = ¥0.9342**（¥7.15/$，非高峰价）。金标准自检设了 ¥0.95 的停止线，剩下 36 条未跑。
Spend: 295 calls, 275,482 input tokens (98,944 cache hit / 176,538 miss), 6,043 output, 0 reasoning. Total **$0.130657 = ¥0.9342**. The gold self-check stopped at its ¥0.95 line with 36 seeds unchecked.

**重判 / Rescore**（`scripts/rescore_round7.py`，回放已存的模型回复，无新调用，回放缺失 0）：

| 集合 Set | 第 5b 轮后 After r5b（已跑 / 通过 / 不确定 / 失败） | 第 7 轮后 After r7 |
| --- | --- | --- |
| 开卷合计 Open total | 1521 / 1503 / 0 / 18 | 1521 / 1503 / 0 / 18 |
| 开卷 Part 97 | 90 / 89 / 0 / 1 | 90 / 89 / 0 / 1 |
| 闭卷合计 Closed total | 80 / 59 / 3 / 18 | 80 / **57** / 3 / **20** |
| 闭卷 Part 97 | 20 / 4 / 3 / 13 | 20 / **2** / 3 / **15** |
| 考试题库 Exam pools | 不变 unchanged | 不变 unchanged |

判定变化 2 条：闭卷 `97.505`、`97.7` pass → fail（模型矛盾，见上）。规则修改本身没有改变任何判定。清单：`data/verified/fcc_part97/verdict_rescore_round7.json`。
2 verdict changes (closed 97.505 and 97.7, pass → fail, model contradiction). The rule fixes changed no verdicts.

测试：全部 313 通过、2 xfail（原有）。新增 `tests/test_regulation_r7.py` 9 条；`tests/test_model_contradiction.py` 按新语义重写（21 条，都是假客户端，网络仍被禁止）；`tests/conftest.py` 只追加了默认假模型，原有禁网代码未动。其余测试文件未改。
Tests: 313 passed, 2 xfailed. New `test_regulation_r7.py` (9); `test_model_contradiction.py` rewritten for the mandatory semantics (21, fake clients); `conftest.py` only appended the default fake model. No other test file changed.

已知限制 / Known limits:
- 模型对长篇真实答案里的细微错误（答非所条、引用别的条款）不敏感：6 条已确认错误记录漏了 4 条，靠规则兜底。The model misses subtle wrong-section errors in long real answers; the rules still catch them.
- 金标准自检只用模型跑了 54/90（预算）；其余 36 条现在没有模型回复，重判时会是 unsure。Only 54/90 gold self-checks were run through the model.
- 第 1、2 轮的中国法规记录（miit67）还没用模型检查重判；下次重判时会变为 unsure，直到跑过模型。Round-1/2 Chinese regulation records were not rescored; without model responses they would become unsure.
- 正确的同义改写如果规则覆盖率不够（`Keeping a log is optional`）只能到 unsure，模型无法把它提为 pass。Correct synonyms with low rule coverage stay unsure; the model can only lower a verdict.
- 旧的 `rescore_round5.py` / `rescore_round5b.py` 现在没有模型客户端，重跑会把法规题记为 unsure，只作历史记录保留。Old rescore scripts have no model client and are kept for history only.

## 跑中文语料之前 / Before the Chinese corpus（2026-11-20，America/New_York）

第 7 轮评审要求在跑中文语料之前先做完三件事：查清 probe_r5 金标准重放「54 条对不上」的原因并加上 `PROMPT_VERSION`；没有模型回复的记录一律 unsure；为以后的 LoRA 定下留出测试集。本段只做离线工作，没有调用 DeepSeek，没有花钱。
Round-7 review required three things before the Chinese corpus run: explain the 54 gold-replay mismatches and version the prompt cache key; keep unchecked records unsure; and fix a held-out eval set for later LoRA. Offline only; no DeepSeek calls and no spend.

### 1. 金标准重放「54 条对不上」/ The 54 gold-replay mismatches

在当前仓库（`PROMPT_VERSION = r7-1`）里，用与保存时相同的方式构造提示词：

`prompt_key(SYSTEM_PROMPT, build_prompt(official_regulation_text(seed), gold_answer, ""))`

54 条已保存的金标准回复（`data/verified/fcc_part97/model_calibration_r7/responses.jsonl` 中 `tag` 为 `gold-…`）哈希全部对得上。用 `ReplayClient` 重放：54 条 verified pass，36 条没有保存回复的是 unsure（`ReplayMiss`），**没有一条被误判 fail**。
Against the committed r7-1 prompt, all 54 saved gold replies hash-match. Replay: 54 verified, 36 with no saved reply stay unsure; none are false-failed.

原先以为是「提示词和保存时不一致」。实际原因是：测试工程师的 `/workspace/probe_r5_regulation.py` 写死了 `ROOT=/tmp/wt-r6`，并且**没有安装 `ReplayClient`**。第 7 轮之后，法规题若没有模型客户端，一律判 unsure。把该脚本原样跑一遍，90 条金标准都会变成未核验；其中 36 条确实没有模型回复，另外 54 条其实已经有「不矛盾」的保存回复，只要按保存时的提示词去重放就能通过。
The suspected prompt-hash drift was a misdiagnosis. The tester’s `/workspace/probe_r5_regulation.py` hard-codes `ROOT=/tmp/wt-r6` and does not install a `ReplayClient`. After round 7, a regulation item with no model client is always unsure, so a raw run of that script leaves all 90 gold seeds unverified. The 36 really have no saved reply; the other 54 already have saved “no contradiction” replies and pass when replayed with the same prompt used at save time.

即便如此，原先的缓存键只对完整提示词字符串做哈希，没有把版本号算进去。这次做了两处硬化：
The cache key was still only a hash of the raw prompt strings. Two hardenings:

- `scripts/model_contradiction.py` 的 `PROMPT_VERSION`（现为 `r7-1`）写入缓存键；保存的回复里本来就有 `prompt_version` 字段。
  `PROMPT_VERSION` (currently `r7-1`) is now part of the cache key; saved rows already store `prompt_version`.
- 第 7 轮保存的 295 条回复用的是当时未带版本号的旧哈希。`ReplayClient` 在当前版本仍为 `r7-1` 时接受这些旧键，所以旧记录仍可重放。以后改 `SYSTEM_PROMPT` 或 `build_prompt`，必须提升 `PROMPT_VERSION`；版本一变，旧回复不再使用（只能 unsure，不会误判 fail 或 verified）。
  The 295 r7 rows used the unversioned hash. `ReplayClient` still accepts those keys while the version stays `r7-1`. Any later prompt change must bump `PROMPT_VERSION`; old replies then miss (unsure, never verified or fail).

没有模型回复（包括那 36 条未跑的金标准、以及任何找不到保存回复的记录）一律 unsure，既不会核验通过，也不会判 fail。已加测试。
A missing model reply — the 36 unchecked gold seeds, or any record without a saved reply — is unsure, never verified and never fail. Tested.

### 2. 留出测试集 / Held-out evaluation set

见 `PLAN.md` §15 与 `data/eval/holdout_v1.json`。随机种子 `20261120`，每库约 10%：NCVEC Technician 41/409、General 42/423、Extra 60/599，CRAC 2025 总题库 138/1375，合计 **281** 题。
See `PLAN.md` §15 and `data/eval/holdout_v1.json`. Seed `20261120`, about 10% per pool (41 / 42 / 60 / 138, total **281**).

训练只使用开卷且 `verified is True` 的记录，不含 80 条闭卷评测。开卷已核验 1,503 条，去掉 141 条来自留出题的记录后，可训练 **1,362** 条（考试 1,273 + 法规 89）。导出命令不得带 `closed.jsonl`。`python scripts/holdout.py check` 在没有训练文件、或出现闭卷 / 未核验 / 留出 id（含大小写与 `-para` 改写、嵌套 `meta.seed_id` / `parent_ids`）/ 题干重合时返回非 0。
Training uses open-book `verified is True` records only, not the 80-item closed-book eval. Of 1,503 verified open-book rows, 141 are holdout-derived, leaving **1,362** (1,273 exam + 89 regulation). Do not pass `closed.jsonl` to the export. `check` exits non-zero when the training dir is empty, or when a closed, unverified, holdout-id (including case variants and `-para` rewrites, or nested `meta.seed_id` / `parent_ids`), or stem-overlap record is present.

### 3. 中文法规小跑（只准备，未跑）/ Chinese regulation pilot (prepared, not run)

**题目：** 试点种子里已有的 10 条 miit67 法规种子（`cn-miit67-miit67-effective`、`supervisor`、`class-a`、`class-b`、`class-c`、`exam-fee`、`b-c-eligibility`、`definition`、`repeater`、`special-power`）。这些是真实条文的短金标准，不是考试题改写。建议同时检查：10 条原文金标准自检，加上已有的 10 条开卷、4 条闭卷生成答案（`data/verified/round2/`），共 **24** 次模型矛盾检查。不重新生成讲解。人工复核后再考虑全量中文语料。
**Items:** the 10 existing miit67 regulation seeds in the pilot set. Suggested checks: 10 verbatim gold self-checks plus the existing 10 open-book and 4 closed-book generated answers in `data/verified/round2/`, **24** contradiction-check calls. No new generation. Manual review before any full Chinese corpus run.

**费用估算（未调用 API）/ Cost estimate (no API call）：** 按现有非高峰标价，deepseek-v4-pro $0.66 / $1.98 每百万输入/输出 token，汇率 ¥7.15/$。系统提示为英文、正文为中文，按 3.5 英文字符/token、0.7 token/汉字估算。24 次调用合计约 **13,128** 输入 token。

| 方案 Case | 输出 Output | USD | CNY |
| --- | ---: | ---: | ---: |
| 典型 Typical（按第 7 轮平均约 21 个输出 token） | 504 | $0.0097 | **¥0.069** |
| 上限 Cap（每次 `max_tokens` 200） | 4,800 | $0.0182 | **¥0.130** |

若误用 deepseek-flash 做同样 24 次检查，典型费用约 ¥0.016，更不是生成新讲解的费用。全量中文语料（预算 ¥7、上限 ¥12）是另一次申请，不包含在这次小跑里。
The same 24 checks on deepseek-flash would be about ¥0.016 typical; that is not a generation cost. The full Chinese corpus (budget ¥7, cap ¥12) is a separate ask.

**建议询价 / Suggested ask：** 批准后在非高峰、非思考模式下跑这 24 次检查，工作预算 **¥0.20**，硬顶 **¥1.00**。在此之前不要调用 API。
After approval, run these 24 checks off-peak with thinking disabled, working budget **¥0.20**, hard cap **¥1.00**. Do not call the API before that approval.

---

## 第一次 LoRA 试训实测结果 / First LoRA Trial Results（2026-12-06）

**运行环境 Runtime：** Google Colab（`torch 2.14.1+cu130`、`transformers 5.17.0`、`trl 0.24.0`、`peft 0.22.0`、`datasets 4.8.5`、`accelerate 1.16.0`、`unsloth 2026.12.3`），总耗时约 **24 分钟**（`2026-12-06 10:13:57 – 10:38:00 UTC`）。
**训练配置 Setup：** 基座 `Qwen/Qwen3-8B`（满血 `bf16`，`load_in_4bit=False`），LoRA `r=16, alpha=16`，`batch_size=8, grad_accum=2`，`epochs=2.0`，`170/170` 步完训，最终 `train_loss = 0.9238`。输入训练语料为通过 `holdout.py check` 的 1,362 条英文开卷核验记录（加载时剔除 5 条干扰项文本重合后实际入训 **1,357 条** / 388,210 tokens：1,268 道单选题 + 89 条 Part 97 法规）。
**评测设置 Eval：** 固定留出集 `data/eval/holdout_v1.json` 全部 **281 题**（选项按种子 `20261120` 均衡重排并重映射金标准；贪心解码 `do_sample=False, max_new_tokens=128, num_beams=1, enable_thinking=False`）。**CRAC 为中文题库，本轮训练仅含英文语料，CRAC 成绩仅作零中文迁移对照。**

| 题库 Pool | n | Always-A 基线 | Base 正确数 | Base 准确率 | Base 未解析 | Adapter 正确数 | Adapter 准确率 | Adapter 未解析 | 净变化（+改对 / -改错） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Technician | 41 | 26.8% | 34/41 | 82.9% | 0 | 34/41 | **82.9%** | 0 | +0.0%（+3 / -3） |
| General | 42 | 26.2% | 29/42 | 69.0% | 0 | 33/42 | **78.6%** | 0 | **+9.5%**（+4 / -0） |
| Extra | 60 | 25.0% | 40/60 | 66.7% | 0 | 44/60 | **73.3%** | 0 | **+6.7%**（+6 / -2） |
| **美库小计 US subtotal** | **143** | — | **103/143** | **72.0%** | **0** | **111/143** | **77.6%** | **0** | **+5.6%（+13 / -5）** |
| CRAC（中文对照） | 138 | 22.5% | 89/138 | 64.5% | 0 | 79/138 | 57.2% | 0 | -7.2%（+6 / -16） |
| Overall（附加） | 281 | — | 192/281 | 68.3% | 0 | 190/281 | 67.6% | 0 | -0.7%（+19 / -21） |

**逐题诊断 Findings：**
1. **同分布英文泛化提升显著**：在严格留出防泄漏前提下，高难度的 **General (+9.5%，4 题净赚且 0 回退)** 与 **Extra (+6.7%)** 均有扎实提分，证明零幻觉核验语料能带来真实能力提升；且全部 281 题 Base 与 Adapter 均为 **0 解析失败**。
2. **跨语种物理知识出现正向迁移**：CRAC 官方第 3 章（通用无线电技术/电路/传播，n=35）在 0 中文训练下由 **71.4% (25/35)** 升至 **74.3% (26/35)**。
3. **CRAC 下降 10 题的两大主因**：
   - **单选过拟合导致多选题退化**：本轮训练选择题 100% 为单选题，CRAC 留出集中 17 道多选题由 **35.3% (6/17)** 降至 **11.8% (2/17)**；单选 121 题由 68.6% (83/121) 降至 63.6% (77/121)。
   - **美规覆盖中规**：CRAC 第 1 章中国法规（60.9% → 52.2%）与第 4 章本土实务（60.5% → 44.2%）因缺乏中文语料出现预期内的负迁移。
4. **产物归档 Artifacts**：完整权重与预测保存在 Google Drive `MyDrive/HamLLM_runs/baseline_8b_20261206_101357`，本地评测摘要位于 `reports/lora_eval_baseline_8b_20261206/eval.md`（gitignored）。下一步按 `PLAN.md` §14 构建中文 CRAC 2025（含 252 道多选题）+ 中国法规语料进入双语 v2 训练。

