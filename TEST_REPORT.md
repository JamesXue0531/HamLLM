# HamLLM 测试报告 / Test Report

- 被测提交 / Commit under test: `081b60c`（本地 main / local main）
- 测试人 / Tester: 测试工程师
- 日期 / Date: 2026-11-20
- 运行方式 / How to run: `uv run --no-project --with pytest --with httpx python -m pytest -q`（全程离线，conftest 禁网 / fully offline, network blocked by conftest）

## 结论 / Verdict

> 最新 / Latest（2026-11-20, `273775c`）：法规判定第 7 轮测试通过，详见文末。Regulation-verdict round 7 passed; see the end of this file.

**不通过 / FAIL**：原有 23 条全部通过；新增边界用例 26 条，其中 13 条失败，都是同一个根因。
**FAIL**: All 23 existing tests pass. Of the 26 new edge-case tests, 13 fail, and they all share one root cause.

| 文件 / File | 通过 / Pass | 失败 / Fail |
|---|---|---|
| test_pilot.py, test_strict_check.py, test_verdict.py（原有 / existing） | 23 | 0 |
| test_edge_cases.py（新增 / new） | 13 | 14 |

## Bug 1（严重 / High）：没有逐步核验结果时，判定为"通过" / A record with no per-step judge results is marked verified

`scripts/common.py` `compute_script_verdict`：没有可解析的步骤时（`n == 0`），`steps_state = "na"`，最后 `verdict = "pass"`。
In `scripts/common.py` `compute_script_verdict`, when no step can be parsed (`n == 0`), `steps_state = "na"` and the function ends with `verdict = "pass"`.

`run_round2.py` 第 713–760 行：核验调用失败时（API 报错、超时、重试后仍拿不到 JSON），`judges` 里没有这条记录，`assemble(..., judges.get(rid) -> None, ...)`。只要数值重算通过，这条记录就会被标成 `verified: true`，可它其实从来没有被 v4-pro 核验过。
`run_round2.py` lines 713–760: when the judge call fails (API error, timeout, or still no JSON after retries), the record is missing from `judges`, so `assemble` gets `judges.get(rid) -> None`. As long as the numeric recompute passes, the record is marked `verified: true` even though v4-pro never checked it.

复现 / Repro:
```python
from common import compute_script_verdict
compute_script_verdict(None)["verified"]            # True，应为 False / should be False
compute_script_verdict({"steps": []})["verified"]   # True
compute_script_verdict({"steps": [{"step": "a"}]})["verified"]  # True（步骤缺少 verdict / step has no verdict）
```
另外，输出被 max_tokens 截断后，经 `_repair_truncated_json` 修复会得到只有 `verdict: pass`、没有步骤的对象，结果同样判"通过"。
Also, output cut off by max_tokens and repaired by `_repair_truncated_json` becomes an object with `verdict: pass` and no steps, and it is likewise marked as passed.

现有数据影响 / Impact on existing data: round2 的 open/closed 里 `steps_state == "na"` 的记录是 0 条，所以第二轮的结果不受影响。但 `logs/round2.log` 里记了 10 次核验报错。下一轮要跑约 1,544 条，修复前跑一定会有记录被误判为"通过"。
Round 2's open/closed files contain 0 records with `steps_state == "na"`, so round-2 results are unaffected. However, `logs/round2.log` records 10 judge errors, and the next run covers about 1,544 items, so running it before the fix will mark some records as passed when they should not be.

建议（由开发修改，测试不改业务代码）/ Suggested fix (for the developer; testers don't change business code): treat `n == 0` as `unsure` or `fail` (`verified = False`), and record the judge failure reason in `reasons`.

## Bug 2（严重 / High）：编造标记不再导致失败 / Fabrication flag no longer fails the record

与代码评审第 1 轮第 3 条一致。`test_fabricated_part97_citation_fails`：评委给出 `fabrication: true` 而每一步都是 pass 时，记录仍是 `verified: true`。
Same as code review round 1, item 3. In `test_fabricated_part97_citation_fails`, when the judge returns `fabrication: true` but every step passes, the record is still `verified: true`.

## 已通过的边界用例 / Passing edge cases
- 步骤 verdict 大小写和空格（" PASS "）/ case and whitespace in step verdicts (" PASS ")
- 未知 verdict 归为 unsure / unknown verdicts become unsure
- 多个 pass 中有一个 fail 就判 fail，fail 优先于 unsure / a single fail among passes fails the record, and fail outranks unsure
- 重算失败时，即使每一步都是 pass 也判 fail / a recompute failure fails the record even if every step passes
- 模型自己写的总体 pass 救不回失败的步骤 / the model's own overall pass cannot rescue a failed step
- 空字符串、拒答文本、502 HTML 解析时会抛 ValueError / empty strings, refusal text, and 502 HTML all raise ValueError
- 带代码块和尾逗号的 JSON 能正确解析 / JSON with code fences and trailing commas parses correctly

## 其他发现（低）/ Other findings (Low)
- `.venv` 是在 `/workspace/hamgpt` 下建的，目录改名后 `.venv/bin/pytest` 的 shebang 失效，按 README 的 `pytest -q` 跑不起来。建议重建 venv，或者在 README 里写上 uv 的运行方式。
- `.venv` was created under `/workspace/hamgpt`, so after the directory rename the shebang in `.venv/bin/pytest` is broken and the README's `pytest -q` fails. Recreate the venv, or document the uv command in the README.

---

## 修复后复测 / Retest after the fix

- 日期 / Date: 2026-11-20，约 16:40 America/New_York
- 分支 / Branch: `fix/verdict-from-steps`（未跑语料 API / no corpus API run）
- 结果 / Result: **`pytest -q` 50 passed**（原有 23 + `test_edge_cases.py` 全部通过 / all edge-case tests green）
- `.venv` 已在 `/workspace/hamllm` 重建，`requirements.txt` 已加入仓库；`.venv/bin/pytest` shebang 指向本目录。The venv was recreated under `/workspace/hamllm` and `requirements.txt` was added; the pytest shebang now points here.
- 判定修复 / Verdict fix: 无可用逐步结果 → `unsure` 且 `verified=False`；缺 `verdict` 的步骤视为 `unsure`；`fabrication=True` 强制 `fail`。No usable steps → `unsure` and not verified; a missing step verdict is unsure; fabrication forces fail.

---

# 第 2 轮 / Round 2 — `a6ebdfc`（`fix/verdict-from-steps`）

- 运行方式 / How to run: `.venv/bin/python -m pytest -q`（venv 已修好 / venv fixed; offline）
- 结果 / Result: **通过 / PASS**：57 passed, 2 xfailed, 0 failed

| 项目 / Item | 状态 / Status |
|---|---|
| Bug 1：没有逐步结果时判"通过" / no per-step results marked verified | 已修复 / Fixed（None, {}, [], 缺少 verdict / missing verdict, 被截断 / truncated, 非 list / non-list → unsure） |
| Bug 2：编造标记不再导致失败 / fabrication flag no longer fails | 已修复 / Fixed（评委标记和自动检测到的假 Part 97 条款都判 fail / both the judge flag and an auto-detected fake Part 97 citation now fail） |
| 原有 23 条 / Existing 23 tests | 全部通过 / All pass |
| 测试断言没有被改弱 / Test assertions not weakened | 已确认 / Confirmed（只改了导入路径 / only import paths changed） |

第 2 轮新增 9 条 / 9 new tests in round 2: non-dict judge (compute), run_pilot None judge, auto-detected fake `97.999z` citation, unsure-only steps, numeric step verdict. All pass.

## 遗留（低，不阻塞）/ Open (Low, non-blocking)
- `run_round2.assemble` / `run_pilot.assemble_record` 收到非 dict 的 judge（list、str）时会抛 `AttributeError`。目前走不到这条路径，因为 `extract_json_lenient` 只返回 dict 或抛错。测试里已标成 xfail，以后修。
- `run_round2.assemble` / `run_pilot.assemble_record` raise `AttributeError` when the judge is not a dict (list or str). The path is unreachable today because `extract_json_lenient` only returns a dict or raises. It is marked xfail in the tests, to fix later.

---

# 判定统一 / Shared verdict — `83979d3`

- 新增 `tests/test_assemble_parity.py`（测试工程师）：三个 assemble 函数在 7 种评委输入下结果一致，假条款 `47 CFR 97.999z` 三处都判 fail。修复前在 `d9ea944` 上失败 2 条（`run_round2` 把假条款判成核验通过）；改用共用的 `common.score_record` 后 16/16 通过。
- Added `tests/test_assemble_parity.py`: the three assemble functions agree under 7 judge variants, and a fake `47 CFR 97.999z` citation fails in all three. It failed 2 tests on `d9ea944` (`run_round2` verified the fake citation); with the shared `common.score_record` it is 16/16.

# FCC Part 97 法规判定 / Part 97 regulation verdicts — 第 3 到 7 轮 / rounds 3–7

James 的规则（2026-11-20）：只差措辞可以过；数字、年龄、功率、频段、区域、执照等级、可以/必须与原文矛盾，或编造条款号，必须判 fail；判断不了就判 unsure。
James's rule (2026-11-20): a wording-only difference may pass; a contradiction of numbers, ages, power, bands, region, license class or may/must, or an invented section number, must fail; if unclear, unsure.

| 轮次 / Round | 提交 / Commit | 测试结论 / Test verdict | 要点 / Key findings |
|---|---|---|---|
| 3 | James 措辞规则重打分 / wording-rule rescore (12 flips) | 不通过 / FAIL | 12 条翻成 pass 里有 6 条是真矛盾（97.401、97.513、97.303(a)-(e)、97.311、97.407(d)、97.301(c)(d)）。6 of the 12 flips were real contradictions. |
| 4 | `4d9b781` | 不通过 / FAIL | 6 条都改判 fail，但照抄原文只改一个数字仍判 pass（Bug 1），40 m Region 2 正确答案被误判 fail（Bug 2）。`tests/test_part97_regressions.py`：15 条中 9 过 6 败。All 6 now fail, but near-verbatim gold with one number changed still passed (Bug 1) and a correct 40 m Region 2 answer failed (Bug 2); regressions 9/15. |
| 5 | `dd68bd0` | 不通过 / FAIL | 回归 15/15，155 passed。新探测发现：上下限方向词（at least/at most、minimum/maximum、exceeding/below、至少/至多）、否定义务（is not required、无须）、中文"只能"都没查；3 条频段表条款的标准答案自己评自己判 fail（`8b9acc8` 就有）。Regressions 15/15; new probes: limit-direction words, negated obligations and Chinese 只能 unchecked; the verbatim gold of 3 band-table sections failed against itself (pre-existing). Script: `/workspace/probe_r5_regulation.py`. |
| 6 | `ae1ada8` | 不通过 / FAIL | 297 passed；我的 33 + 43 条探测里只有 2 条不符（"younger than 21" 漏判、"Keeping a log is optional" 误判）。但代码评审 34 条新说法里有 11 条说反了仍判 pass，所以测试结论也改成不通过。297 passed; my probes mostly passed, but 11 of the reviewer's 34 unseen wordings still verified, so testing also failed. Script: `/workspace/probe_r6_regulation.py`. |
| 7 | `73e0a54` + `273775c` | **通过 / PASS** | 法规题必须过模型矛盾检查（deepseek-v4-pro 非思考模式，提示词 r7-1）：规则和模型都判 pass 才核验通过，没配模型、出错或读不懂都判 unsure。Regulation records must pass both the rules and the model contradiction check; no client, an error or an unreadable reply gives unsure. |

## 第 7 轮复测 / Round 7 retest

- 测试 / Tests: 共用目录 313 passed, 2 xfailed；干净 checkout（`273775c`）309 passed, 4 skipped, 2 xfailed, 0 failed（`data/raw` 被 gitignore，NCVEC 原始文件不在时跳过）。Shared tree 313 passed, 2 xfailed; clean checkout 309 passed, 4 skipped (gitignored raw NCVEC files), 2 xfailed, 0 failed.
- 校准重放 / Calibration replay: 用保存的 295 条模型回复离线重放全部 331 条用例，与 `model_calibration_r7/calibration.json` 逐条一致，0 处差异，没有调 API。Offline replay of all 331 items from the 295 saved replies matched `calibration.json` row for row (0 diffs); no API calls.
  - 反例 105 条：104 fail、1 unsure，**0 条核验通过**。Counterexamples: 104 fail, 1 unsure, **0 verified**.
  - 正确等价写法 43 条：42 pass、1 unsure（"Keeping a log is optional"，覆盖率 0），**0 误判 fail**。Correct paraphrases: 42 pass, 1 unsure, **0 false fails**.
  - 规则已判 pass 的真实记录 93 条：91 pass，模型新判 2 条 fail，已对照原文复核为真错：闭卷 97.7（原文没有"空间电台或遥控电台除外"这个例外）、闭卷 97.505（执照换算元素说错）。Real records the rules passed: 91 pass, 2 newly failed and confirmed against the official text (97.7 invents an exception; 97.505 misstates element credit).
  - 模型单独会漏 4 条已知真错（97.401、97.303、97.301(c)(d)、97.513），其中 3 条规则判 fail、97.513 规则判 unsure，所以规则和模型两步都要保留。The model alone misses 4 known errors; the rules catch 3 and mark 97.513 unsure, so both stages stay.
- 提示词注入 / Prompt injection: 答案里的 `<<<` / `>>>` 会被替换，跳不出数据块。`<<<` / `>>>` in an answer are neutralised, so it cannot close the data block.
- 打分变化 / Score change: 闭卷 59/80 → 57/80，闭卷 Part 97 4/20 → 2/20；开卷和三个考试题库不变。Closed 59/80 → 57/80, closed Part 97 4/20 → 2/20; open and exam pools unchanged.
- 校准费用 / Calibration cost: ¥0.93（295 次调用 / calls）。

## 遗留（跑中文语料前要做）/ Open before the Chinese corpus run
- 36 条 Part 97 标准答案还没过模型，现在判 unsure（不会判 fail）。36 gold answers are not yet model-checked and score unsure.
- 中文法规还没用真模型校准；中文词表只在构造的例子上测过。先小跑约 10 条、人工复核（花钱要 James 批）。Chinese regulations are not yet calibrated with the real model; run about 10 items and review by hand first (spend needs James's approval).
- 技术专家报告的"54 条重放对不上"我这边没复现（我的重放 0 差异），需要查清；以后改提示词要升 `PROMPT_VERSION`。The reported 54 replay mismatches did not reproduce here (0 diffs); to be explained, and `PROMPT_VERSION` must be bumped on any prompt change.
- 低 / Low: 规则不认识的正确同义说法会停在 unsure（模型只能把结果往下打）；执行方说反（如 FCC 和 VEC 对调）只靠模型查。Correct synonyms the rules don't know stay unsure; swapped actors (FCC vs VEC) rely on the model only.
- 低 / Low: 非 dict 的评委输入仍是 xfail（见第 2 轮）。Non-dict judge input is still xfail (see round 2).
