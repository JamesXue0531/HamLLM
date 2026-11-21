# Training exports / 训练导出

LoRA 训练用的语料只放在这个目录（`*.jsonl`）。
Training corpus files live only here (`*.jsonl`).

只导出**开卷**且 `verified` 为 `True` 的记录。`data/verified/fcc_part97/closed.jsonl` 里的 80 条是闭卷评测集，不得进入训练。
Export **open-book** records with `verified is True` only. The 80 rows in `data/verified/fcc_part97/closed.jsonl` are the closed-book eval set and must not be used for training.

`data/eval/holdout_v1.json` 里的留出题，以及由这些题生成的记录（含改写、大小写不同的 id、题干重合），都不得出现在这里。
Items in `data/eval/holdout_v1.json`, and records generated from them (including rewrites, case-variant ids, and matching stems), must not appear here.

导出文件不入库（`data/train/*.jsonl` 在 `.gitignore` 里），每次在新环境重新生成。Export files are not committed (`data/train/*.jsonl` is gitignored); regenerate them in each new checkout.

从已判定的开卷语料里导出时请过滤，并跑检查（没有训练文件时检查会失败，这是故意的）：

```
python scripts/holdout.py filter \
  --from data/verified/fcc_part97/open.jsonl \
  --to data/train/fcc_part97_v1.jsonl
python scripts/holdout.py check
```

当前 FCC + Part 97 开卷已核验 1,503 条，去掉 141 条来自留出题的记录后，可训练 **1,362** 条（考试 1,273 + 法规 89）。
There are 1,503 verified open-book FCC + Part 97 records; after dropping 141 holdout-derived rows, **1,362** remain for training (1,273 exam + 89 regulation).

`data/verified/` 里仍是完整判定结果（含留出题和闭卷），供复盘用，不直接拿去训练。
`data/verified/` stays the full judged corpus (including holdout and closed-book items) for review; do not train on it directly.
