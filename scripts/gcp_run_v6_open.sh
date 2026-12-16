#!/usr/bin/env bash
# HamLLM v6 (100% Open-License / Commercial-Safe DeepSeek SFT) -> v6.1 Redline DPO
# End-to-end GCP H100 runner:
#   Stage 1: prepare-data (8,802 open-license bilingual examples, 0 PySDR NC, 0 holdout leaks)
#   Stage 2: v6 QLoRA SFT (Qwen4-35B-A3B, attn_shared r=16, lr=2e-5, 1 epoch, response-only loss)
#   Stage 3: v6 SFT eval (24-scenario practical bench + 281-item exam holdout) -> sync GCS
#   Stage 4: v6.1 Redline DPO (109 pairs, init=v6 SFT adapter, lr=8e-6, 3 epochs)
#   Stage 5: v6.1 DPO eval (24-scenario practical bench + 281-item exam holdout) -> sync GCS
#   Exit:    AUTO_SHUTDOWN=1 shuts down the H100 VM automatically after syncing to GCS.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/.venv_qwen4/bin/activate"

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
GCS_BUCKET="${GCS_BUCKET:-gs://hamllm-train-qwen4}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

# 100% open-license / commercial-safe clean datasets
DS_DIR="${DS_DIR:-$REPO_DIR/data/verified/deepseek_open_v1}"
HAM_SE_JSONL="${HAM_SE_JSONL:-$DS_DIR/ham_se_deepseek_clean.jsonl}"
PRACTICAL_MANUALS_JSONL="${PRACTICAL_MANUALS_JSONL:-$DS_DIR/practical_manuals_deepseek_clean.jsonl}"
RF_CPT_JSONL="${RF_CPT_JSONL:-$DS_DIR/rf_cpt_deepseek_clean.jsonl}"
ANTENNA_ENG_JSONL="${ANTENNA_ENG_JSONL:-$REPO_DIR/data/verified/antenna_eng_v1/antenna_eng_bilingual.jsonl}"
DPO_DATA="${DPO_DATA:-$REPO_DIR/data/verified/dpo_redlines_v1/dpo_pairs.jsonl}"
BASE_PREDS="${BASE_PREDS:-$REPO_DIR/reports/eval_qwen4_35b_attn_shared_r16_reason-first_20261212_091746/base_preds.json}"

# SFT hyperparameters (matching proven v5 recipe)
LORA_SCOPE="${LORA_SCOPE:-attn_shared}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"
SFT_LR="${SFT_LR:-2e-5}"
SFT_EPOCHS="${SFT_EPOCHS:-1.0}"
SFT_BS="${SFT_BS:-4}"
SFT_GA="${SFT_GA:-4}"
MAX_SEQ="${MAX_SEQ:-2048}"

# DPO hyperparameters (matching proven v5.1 recipe)
DPO_LR="${DPO_LR:-8e-6}"
DPO_EPOCHS="${DPO_EPOCHS:-3.0}"
DPO_BETA="${DPO_BETA:-0.1}"
DPO_RPO_ALPHA="${DPO_RPO_ALPHA:-0.1}"

TS="$(date -u +%Y%m%d_%H%M%S)"
SFT_TAG="qwen4_35b_v6_open_sft_${TS}"
DPO_TAG="qwen4_35b_v61_open_dpo_${TS}"

SFT_RUN_DIR="$REPO_DIR/data/train_runs/$SFT_TAG"
SFT_EVAL_DIR="$REPO_DIR/reports/eval_$SFT_TAG"
DPO_RUN_DIR="$REPO_DIR/data/train_runs/$DPO_TAG"
DPO_EVAL_DIR="$REPO_DIR/reports/eval_$DPO_TAG"

DATA_JSONL="$SFT_RUN_DIR/sft_messages.jsonl"
LOG_FILE="$SFT_RUN_DIR/pipeline.log"
STATUS_FILE="$SFT_RUN_DIR/pipeline_status.json"

mkdir -p "$SFT_RUN_DIR" "$SFT_EVAL_DIR" "$DPO_RUN_DIR" "$DPO_EVAL_DIR"

# Verify all required inputs exist before spending GPU time
for req in "$HAM_SE_JSONL" "$PRACTICAL_MANUALS_JSONL" "$RF_CPT_JSONL" "$ANTENNA_ENG_JSONL" "$DPO_DATA"; do
  if [ ! -f "$req" ]; then
    echo "ERROR: Required dataset missing: $req" | tee -a "$LOG_FILE" >&2
    exit 1
  fi
done

sync_run_gcs() {
  local tag="$1"
  local rdir="$2"
  local edir="$3"
  if [ -n "$GCS_BUCKET" ]; then
    local dest="${GCS_BUCKET%/}/runs/${tag}"
    echo "[gcs] Syncing $tag -> $dest" | tee -a "$LOG_FILE"
    gcloud storage rsync -r "$rdir" "$dest/train_run" --exclude='.*checkpoint-.*' --exclude='.*optimizer\.pt$' 2>&1 | tee -a "$LOG_FILE" || true
    gcloud storage rsync -r "$edir" "$dest/eval_report" 2>&1 | tee -a "$LOG_FILE" || true
  fi
}

write_status() {
  local stage="$1"
  local ok="$2"
  cat > "$STATUS_FILE" <<EOF
{
  "sft_tag": "${SFT_TAG}",
  "dpo_tag": "${DPO_TAG}",
  "model": "${MODEL}",
  "license_profile": "100pct_open_commercial_safe_deepseek_v6",
  "stage": "${stage}",
  "ok": ${ok},
  "updated_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
}

on_exit() {
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "!!! v6 pipeline failed with exit code $rc !!!" | tee -a "$LOG_FILE"
    write_status "failed_rc_${rc}" false
  else
    write_status "completed" true
  fi
  sync_run_gcs "$SFT_TAG" "$SFT_RUN_DIR" "$SFT_EVAL_DIR"
  sync_run_gcs "$DPO_TAG" "$DPO_RUN_DIR" "$DPO_EVAL_DIR"
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "AUTO_SHUTDOWN=1: shutting down VM in 15s..." | tee -a "$LOG_FILE"
    sleep 15
    sudo shutdown -h now || true
  fi
}
trap on_exit EXIT

echo "=== HamLLM v6 Open-License Pipeline: SFT=$SFT_TAG | DPO=$DPO_TAG ===" | tee -a "$LOG_FILE"

echo "=== [Stage 1/5] Preparing 100% Open-License SFT Dataset ===" | tee -a "$LOG_FILE"
write_status "prepare-data" false
python scripts/qwen4_stage_runner.py prepare-data \
  --out "$DATA_JSONL" \
  --prompt-format reason-first \
  --clean-explanations \
  --v2-open-only \
  --zh-upsample 1.0 \
  --multi-upsample 1.0 \
  --ham-se-jsonl "$HAM_SE_JSONL" \
  --practical-manuals-jsonl "$PRACTICAL_MANUALS_JSONL" \
  --rf-cpt-jsonl "$RF_CPT_JSONL" \
  --extra-messages-jsonl "$ANTENNA_ENG_JSONL" 2>&1 | tee -a "$LOG_FILE"

# Reuse cached base_preds.json if present; otherwise evaluate Base once
if [ -f "$BASE_PREDS" ]; then
  echo "=== Reusing cached Base predictions: $BASE_PREDS ===" | tee -a "$LOG_FILE"
  cp "$BASE_PREDS" "$SFT_EVAL_DIR/base_preds.json"
else
  echo "=== Base predictions not found; running eval-base once ===" | tee -a "$LOG_FILE"
  write_status "eval-base" false
  python scripts/qwen4_stage_runner.py eval-base \
    --model "$MODEL" \
    --out-dir "$SFT_EVAL_DIR" \
    --batch-size 16 \
    --max-seq "$MAX_SEQ" \
    --prompt-format reason-first 2>&1 | tee -a "$LOG_FILE"
  BASE_PREDS="$SFT_EVAL_DIR/base_preds.json"
fi

echo "=== [Stage 2/5] Training v6 Open-License QLoRA SFT (Qwen4-35B-A3B) ===" | tee -a "$LOG_FILE"
write_status "v6-train-sft" false
python scripts/qwen4_stage_runner.py train-sft \
  --model "$MODEL" \
  --data "$DATA_JSONL" \
  --out-dir "$SFT_RUN_DIR/trainer" \
  --adapter-out "$SFT_RUN_DIR/adapter" \
  --summary-out "$SFT_RUN_DIR/sft_summary.json" \
  --lora-scope "$LORA_SCOPE" \
  --lora-r "$LORA_R" \
  --lora-alpha "$LORA_ALPHA" \
  --batch-size "$SFT_BS" \
  --grad-accum "$SFT_GA" \
  --epochs "$SFT_EPOCHS" \
  --lr "$SFT_LR" \
  --max-seq "$MAX_SEQ" \
  --save-steps 0 \
  --response-only-loss 2>&1 | tee -a "$LOG_FILE"
sync_run_gcs "$SFT_TAG" "$SFT_RUN_DIR" "$SFT_EVAL_DIR"

echo "=== [Stage 3/5] Evaluating v6 SFT (24 Practical + 281 Exam Holdout) ===" | tee -a "$LOG_FILE"
write_status "v6-eval-sft" false
python scripts/qwen4_stage_runner.py eval-practical \
  --model "$MODEL" \
  --adapter "$SFT_RUN_DIR/adapter" \
  --out-dir "$SFT_EVAL_DIR" \
  --batch-size 12 \
  --max-seq "$MAX_SEQ" \
  --max-new-tokens 512 2>&1 | tee -a "$LOG_FILE"

python scripts/qwen4_stage_runner.py eval-adapter \
  --model "$MODEL" \
  --adapter "$SFT_RUN_DIR/adapter" \
  --base-preds "$SFT_EVAL_DIR/base_preds.json" \
  --out-dir "$SFT_EVAL_DIR" \
  --batch-size 16 \
  --max-seq "$MAX_SEQ" \
  --prompt-format reason-first 2>&1 | tee -a "$LOG_FILE"
sync_run_gcs "$SFT_TAG" "$SFT_RUN_DIR" "$SFT_EVAL_DIR"

echo "=== [Stage 4/5] Training v6.1 Redline DPO (init=v6 SFT Adapter) ===" | tee -a "$LOG_FILE"
write_status "v61-train-dpo" false
python scripts/qwen4_stage_runner.py train-dpo \
  --model "$MODEL" \
  --init-adapter "$SFT_RUN_DIR/adapter" \
  --data "$DPO_DATA" \
  --out-dir "$DPO_RUN_DIR/trainer" \
  --adapter-out "$DPO_RUN_DIR/adapter" \
  --summary-out "$DPO_RUN_DIR/dpo_summary.json" \
  --batch-size 2 \
  --grad-accum 4 \
  --epochs "$DPO_EPOCHS" \
  --lr "$DPO_LR" \
  --beta "$DPO_BETA" \
  --rpo-alpha "$DPO_RPO_ALPHA" \
  --max-seq 1536 2>&1 | tee -a "$LOG_FILE"
sync_run_gcs "$DPO_TAG" "$DPO_RUN_DIR" "$DPO_EVAL_DIR"

echo "=== [Stage 5/5] Evaluating v6.1 DPO (24 Practical + 281 Exam Holdout) ===" | tee -a "$LOG_FILE"
write_status "v61-eval-dpo" false
python scripts/qwen4_stage_runner.py eval-practical \
  --model "$MODEL" \
  --adapter "$DPO_RUN_DIR/adapter" \
  --out-dir "$DPO_EVAL_DIR" \
  --batch-size 12 \
  --max-seq "$MAX_SEQ" \
  --max-new-tokens 512 2>&1 | tee -a "$LOG_FILE"

cp "$BASE_PREDS" "$DPO_EVAL_DIR/base_preds.json"
python scripts/qwen4_stage_runner.py eval-adapter \
  --model "$MODEL" \
  --adapter "$DPO_RUN_DIR/adapter" \
  --base-preds "$DPO_EVAL_DIR/base_preds.json" \
  --out-dir "$DPO_EVAL_DIR" \
  --batch-size 16 \
  --max-seq "$MAX_SEQ" \
  --prompt-format reason-first 2>&1 | tee -a "$LOG_FILE"
sync_run_gcs "$DPO_TAG" "$DPO_RUN_DIR" "$DPO_EVAL_DIR"

echo "=== v6 SFT + v6.1 DPO 全部完成！===" | tee -a "$LOG_FILE"
echo "SFT eval: $SFT_EVAL_DIR/eval.md | $SFT_EVAL_DIR/practical_eval.md" | tee -a "$LOG_FILE"
echo "DPO eval: $DPO_EVAL_DIR/eval.md | $DPO_EVAL_DIR/practical_eval.md" | tee -a "$LOG_FILE"
