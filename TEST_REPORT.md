# HamLLM 测试报告 / Test Report

- 被测提交 / Commit under test: `081b60c`（本地 main / local main）
- 测试人 / Tester: 测试工程师
- 日期 / Date: 2026-11-20
- 运行方式 / How to run: `uv run --no-project --with pytest --with httpx python -m pytest -q`（全程离线，conftest 禁网 / fully offline, network blocked by conftest）

## 结论 / Verdict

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
