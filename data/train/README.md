# Training exports / 训练导出

LoRA 训练用的语料只放在这个目录（`*.jsonl`）。
Training corpus files live only here (`*.jsonl`).

`data/eval/holdout_v1.json` 里的留出题，以及由这些题生成的记录，都不得出现在这里。
Items in `data/eval/holdout_v1.json`, and records generated from them, must not appear here.

从已判定语料里导出时请过滤：

```
python scripts/holdout.py filter \
  --from data/verified/fcc_part97/open.jsonl \
  --from data/verified/fcc_part97/closed.jsonl \
  --to data/train/fcc_part97_v1.jsonl
python scripts/holdout.py check
```

`data/verified/` 里仍是完整判定结果（含留出题），供复盘用，不直接拿去训练。
`data/verified/` stays the full judged corpus (including holdout items) for review; do not train on it directly.
