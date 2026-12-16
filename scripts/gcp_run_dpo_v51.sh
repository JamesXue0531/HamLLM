#!/usr/bin/env bash
# HamLLM v5.1 Redline DPO refinement + 24-scenario practical bench (batch_size=12) + 281-item holdout eval
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/.venv_qwen4/bin/activate"

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
INIT_ADAPTER="${INIT_ADAPTER:-/home/hamllm/HamLLM/data/train_runs/qwen4_35b_attn_shared_r16_reason-first_20261213_095359/adapter}"
DPO_DATA="${DPO_DATA:-/home/hamllm/HamLLM/data/verified/dpo_redlines_v1/dpo_pairs.jsonl}"
BASE_PREDS="${BASE_PREDS:-/home/hamllm/HamLLM/reports/eval_qwen4_35b_attn_shared_r16_reason-first_20261212_091746/base_preds.json}"
GCS_BUCKET="${GCS_BUCKET:-gs://hamllm-train-qwen4}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

EPOCHS="${EPOCHS:-3.0}"
LR="${LR:-8e-6}"
BETA="${BETA:-0.1}"
RPO_ALPHA="${RPO_ALPHA:-0.1}"

TS="$(date -u +%Y%m%d_%H%M%S)"
RUN_TAG="qwen4_35b_v51_dpo_${TS}"
RUN_DIR="$REPO_DIR/data/train_runs/$RUN_TAG"
EVAL_DIR="$REPO_DIR/reports/eval_$RUN_TAG"
LOG_FILE="$RUN_DIR/run.log"
STATUS_FILE="$RUN_DIR/run_status.json"
mkdir -p "$RUN_DIR" "$EVAL_DIR"

sync_gcs() {
  local dest="${GCS_BUCKET%/}/runs/${RUN_TAG}"
  echo "[gcs] Syncing $RUN_DIR & $EVAL_DIR -> $dest" | tee -a "$LOG_FILE"
  gcloud storage rsync -r "$RUN_DIR" "$dest/train_run" --exclude='.*checkpoint-.*' --exclude='.*optimizer\.pt$' 2>&1 | tee -a "$LOG_FILE" || true
  gcloud storage rsync -r "$EVAL_DIR" "$dest/eval_report" 2>&1 | tee -a "$LOG_FILE" || true
}

write_status() {
  cat > "$STATUS_FILE" <<EOF
{
  "run_tag": "${RUN_TAG}",
  "model": "${MODEL}",
  "init_adapter": "${INIT_ADAPTER}",
  "stage": "$1",
  "ok": $2,
  "epochs": ${EPOCHS},
  "lr": "${LR}",
  "beta": ${BETA},
  "rpo_alpha": ${RPO_ALPHA},
  "updated_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
}

on_exit() {
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "!!! DPO run failed with exit code $rc !!!" | tee -a "$LOG_FILE"
    write_status "failed_rc_${rc}" false
  else
    write_status "completed" true
  fi
  sync_gcs
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "AUTO_SHUTDOWN=1: shutting down in 15s..." | tee -a "$LOG_FILE"
    sleep 15
    sudo shutdown -h now || true
  fi
}
trap on_exit EXIT

echo "=== HamLLM v5.1 Redline DPO Run: $RUN_TAG ===" | tee -a "$LOG_FILE"
write_status "train-dpo" false
python scripts/qwen4_stage_runner.py train-dpo \
  --model "$MODEL" \
  --init-adapter "$INIT_ADAPTER" \
  --data "$DPO_DATA" \
  --out-dir "$RUN_DIR/trainer" \
  --adapter-out "$RUN_DIR/adapter" \
  --summary-out "$RUN_DIR/dpo_summary.json" \
  --batch-size 2 \
  --grad-accum 4 \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --beta "$BETA" \
  --rpo-alpha "$RPO_ALPHA" \
  --max-seq 1536 2>&1 | tee -a "$LOG_FILE"
sync_gcs

echo "=== [Stage 2] 24 题双语实战红线靶场评测 (batch_size=12 并行) ===" | tee -a "$LOG_FILE"
write_status "eval-practical" false
python scripts/qwen4_stage_runner.py eval-practical \
  --model "$MODEL" \
  --adapter "$RUN_DIR/adapter" \
  --out-dir "$EVAL_DIR" \
  --batch-size 12 \
  --max-seq 2048 \
  --max-new-tokens 512 2>&1 | tee -a "$LOG_FILE"
sync_gcs

echo "=== [Stage 3] 281 题四库对比评测 (Base vs v5.1 DPO Adapter) ===" | tee -a "$LOG_FILE"
write_status "eval-adapter" false
cp "$BASE_PREDS" "$EVAL_DIR/base_preds.json"
python scripts/qwen4_stage_runner.py eval-adapter \
  --model "$MODEL" \
  --adapter "$RUN_DIR/adapter" \
  --base-preds "$EVAL_DIR/base_preds.json" \
  --out-dir "$EVAL_DIR" \
  --batch-size 16 \
  --max-seq 2048 \
  --prompt-format reason-first 2>&1 | tee -a "$LOG_FILE"
sync_gcs

echo "=== v5.1 DPO 全部完成！报告见 $EVAL_DIR/practical_eval.md & $EVAL_DIR/eval.md ===" | tee -a "$LOG_FILE"
