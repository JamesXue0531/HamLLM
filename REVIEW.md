# 代码评审 / Code Review

## 第 1 轮 / Round 1 — `749183a..081b60c`（2026-11-20，America/New_York）

**结论 Verdict：退回 / Changes requested**（需每项 ≥8 / every score must be ≥8）

| 项目 Criterion | 分数 Score |
|---|---|
| 正确性 Correctness | 5 |
| 边界与错误处理 Edge cases & error handling | 4 |
| 安全 Security | 9 |
| 可读性与命名 Readability & naming | 7 |
| 测试覆盖 Test coverage | 6 |
| 性能 Performance | 9 |

测试 23/23 通过；仓库内未发现真实密钥，.env 和 logs 已被 .gitignore 排除。
Tests 23/23 pass; no real keys in the tree; .env and logs are gitignored.

### 必须修改 / Must fix

1. **`scripts/common.py:434-435` 没有步骤时判为通过。** `n == 0` 时 `steps_state="na"`，最终 `verdict="pass"`。评委返回 `None`、JSON 解析失败、被截断、或 `steps` 不是列表时，记录都会被判定为已核验。已复现：`compute_script_verdict(None)`、`compute_script_verdict({"steps":"garbage"})` 都返回 `pass`。没有可用的步骤应判为 `unsure`（或 `fail`），`verified=False`。
   **No steps means pass.** With `n == 0`, `steps_state="na"` and the verdict is `pass`. A `None` judge, unparsable or truncated JSON, or a non-list `steps` all count as verified. Reproduced: `compute_script_verdict(None)` and `compute_script_verdict({"steps":"garbage"})` both return `pass`. No usable steps must give `unsure` (or `fail`) with `verified=False`.

2. **`scripts/common.py:423-424` 缺少 `verdict` 的步骤被跳过。** 缺字段应当计为 `unsure`，而不是忽略；否则只要评委漏写 verdict，就会落到第 1 条的"na → pass"。
   **Steps missing `verdict` are silently skipped.** Treat them as `unsure`, not ignored; otherwise they fall into the na → pass hole above.

3. **`scripts/run_pilot.py:547-558`、`scripts/run_round2.py:493-498` 编造（fabrication）不再导致失败。** 以前模型总判里包含"不能编造"，这次删掉总判后，`fab=True`（包括脚本自己查出的 Part 97 引用不在原文里）没有进入 `recompute_fail`，编造的条款只要步骤都过就会被判为通过。这是回归。请把 `fab` 加进失败条件并写进原因。
   **Fabrication no longer fails a record.** The removed overall verdict used to cover fabrication. Now `fab=True` (including the script's own check for Part 97 citations missing from the source) never reaches `recompute_fail`, so a fabricated rule citation passes if the steps pass. This is a regression; add `fab` to the fail condition and to the reasons.

4. **测试缺口 / Missing tests（`tests/test_verdict.py`）。** 为以上三点各加一条离线回归：`judge=None`、`steps` 为空或不是列表、步骤缺 `verdict`、`fabrication=True` 且步骤全过，都必须 `verified=False`。
   Add offline regressions for each point above: `judge=None`, empty or non-list `steps`, a step without `verdict`, and `fabrication=True` with all steps passing must all give `verified=False`.

### 建议修改 / Should fix

5. **`scripts/run_pilot.py:558` 与 `scripts/run_round2.py:498` 的 `recompute_fail` 和 reasons 逻辑重复。** 抽成 `common.py` 里的一个函数，免得两边以后改得不一致。
   The `recompute_fail` / reasons logic is duplicated; move it into one helper in `common.py` so the two scripts can't drift.

6. **`scripts/reverify.py:35` 一行嵌套三元表达式太难读。** 拆成几行；而且既然总判已被忽略，这里不必再还原模型总判。
   The nested one-line ternary is hard to read; split it, and since the overall verdict is ignored it needn't be reconstructed here.

7. **`tests/*.py:3,10` 写死了 `/workspace/hamllm/scripts`。** 用 `Path(__file__).resolve().parents[1] / "scripts"`，换目录或推到 GitHub 后 CI 才能跑。
   Hardcoded `/workspace/hamllm/scripts`; use `Path(__file__).resolve().parents[1] / "scripts"` so tests run after a move or in CI.

修完 1-4 后请重新提交，我做第 2 轮（共 3 轮）。
Fix 1-4 and resubmit for Round 2 (of 3).

## 第 2 轮 / Round 2 — `081b60c..a6ebdfc`（2026-11-20，America/New_York）

**结论 Verdict：通过 / Approved**

| 项目 Criterion | 分数 Score |
|---|---|
| 正确性 Correctness | 9 |
| 边界与错误处理 Edge cases & error handling | 9 |
| 安全 Security | 9 |
| 可读性与命名 Readability & naming | 8 |
| 测试覆盖 Test coverage | 9 |
| 性能 Performance | 9 |

第 1 轮的 1-4 条和 6、7 条都已修好。我独立复核：`None`、非字典、`steps` 不是列表、步骤缺 verdict 都判 `unsure`，标了编造判 `fail`，全部 `verified=False`；测试 50/50 通过。
Items 1-4, 6 and 7 from Round 1 are fixed. Independently checked: `None`, a non-dict, non-list `steps`, and a step missing its verdict all give `unsure`; fabrication gives `fail`; all have `verified=False`. Tests 50/50 pass.

### 不阻塞的建议 / Non-blocking

- 第 5 条（`run_pilot.py` 与 `run_round2.py` 里重复的 `recompute_fail` 逻辑）还在，建议下一个 PR 抽到 `common.py`。
  Item 5 (duplicated `recompute_fail` logic) remains; move it into `common.py` in a follow-up PR.
- `scripts/common.py` 的 `ignored` 字典里重复了三次 `isinstance(judge, dict)`，可以先算一次 `j = judge if isinstance(judge, dict) else {}`。
  `ignored` repeats `isinstance(judge, dict)` three times; compute `j` once.
- `requirements.txt` 没有锁版本，建议写上版本号，方便复现。
  Pin versions in `requirements.txt` for reproducibility.
