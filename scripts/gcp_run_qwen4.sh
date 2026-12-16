#!/usr/bin/env bash
# End-to-end GCP H100 runner for HamLLM on Qwen/Qwen4-35B-A3B.
#
# Examples (run inside `tmux new -s qwen4`):
#   GCS_BUCKET=gs://hamllm-qwen4-runs AUTO_SHUTDOWN=0 bash scripts/gcp_run_qwen4.sh --eval-only
#   GCS_BUCKET=gs://hamllm-qwen4-runs AUTO_SHUTDOWN=1 bash scripts/gcp_run_qwen4.sh
#   GCS_BUCKET=gs://hamllm-qwen4-runs NEETS_DIR=~/ready_for_train ZH_UPSAMPLE=1.5 AUTO_SHUTDOWN=1 bash scripts/gcp_run_qwen4.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# Activate venv if present
if [ -f "$REPO_DIR/.venv_qwen4/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$REPO_DIR/.venv_qwen4/bin/activate"
fi

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

EVAL_ONLY=0
SKIP_SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --eval-only) EVAL_ONLY=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
LORA_SCOPE="${LORA_SCOPE:-attn_shared}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EVAL_BATCH="${EVAL_BATCH:-16}"
EPOCHS="${EPOCHS:-1.0}"
LR="${LR:-2e-5}"
MAX_SEQ="${MAX_SEQ:-2048}"
PROMPT_FORMAT="${PROMPT_FORMAT:-reason-first}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-0}"
CLEAN_EXPLANATIONS="${CLEAN_EXPLANATIONS:-1}"
RESPONSE_ONLY_LOSS="${RESPONSE_ONLY_LOSS:-1}"
SAVE_STEPS="${SAVE_STEPS:-0}"
ZH_UPSAMPLE="${ZH_UPSAMPLE:-1.0}"
MULTI_UPSAMPLE="${MULTI_UPSAMPLE:-1.0}"
V2_OPEN_ONLY="${V2_OPEN_ONLY:-1}"
HAM_SE_JSONL="${HAM_SE_JSONL:-}"
HAM_SE_MAX="${HAM_SE_MAX:-0}"
PRACTICAL_MANUALS_JSONL="${PRACTICAL_MANUALS_JSONL:-}"
RF_CPT_JSONL="${RF_CPT_JSONL:-}"
RF_CPT_MAX="${RF_CPT_MAX:-0}"
ANTENNA_ENG_JSONL="${ANTENNA_ENG_JSONL:-}"
REUSE_BASE_PREDS="${REUSE_BASE_PREDS:-}"
RUN_PRACTICAL_EVAL="${RUN_PRACTICAL_EVAL:-1}"
NEETS_DIR="${NEETS_DIR:-}"
NEETS_MAX="${NEETS_MAX:-0}"
GCS_BUCKET="${GCS_BUCKET:-}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

TS="$(date -u +%Y%m%d_%H%M%S)"
RUN_TAG="qwen4_35b_${LORA_SCOPE}_r${LORA_R}_${PROMPT_FORMAT}_${TS}"
RUN_DIR="$REPO_DIR/data/train_runs/$RUN_TAG"
EVAL_DIR="$REPO_DIR/reports/eval_$RUN_TAG"
DATA_JSONL="$RUN_DIR/sft_messages.jsonl"
LOG_FILE="$RUN_DIR/run.log"
STATUS_FILE="$RUN_DIR/run_status.json"

mkdir -p "$RUN_DIR" "$EVAL_DIR"

sync_gcs() {
  if [ -n "$GCS_BUCKET" ]; then
    local dest="${GCS_BUCKET%/}/runs/${RUN_TAG}"
    echo "[gcs] Syncing $RUN_DIR & $EVAL_DIR -> $dest" | tee -a "$LOG_FILE"
    gcloud storage rsync -r "$RUN_DIR" "$dest/train_run" --exclude='.*checkpoint-.*' --exclude='.*optimizer\.pt$' 2>&1 | tee -a "$LOG_FILE" || true
    gcloud storage rsync -r "$EVAL_DIR" "$dest/eval_report" 2>&1 | tee -a "$LOG_FILE" || true
  fi
}

write_status() {
  local stage="$1"
  local ok="$2"
  cat > "$STATUS_FILE" <<EOF
{
  "run_tag": "${RUN_TAG}",
  "model": "${MODEL}",
  "stage": "${stage}",
  "ok": ${ok},
  "eval_only": ${EVAL_ONLY},
  "lora_r": ${LORA_R},
  "lora_alpha": ${LORA_ALPHA},
  "lr": "${LR}",
  "epochs": ${EPOCHS},
  "updated_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
}

on_exit() {
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "!!! Run failed with exit code $rc !!!" | tee -a "$LOG_FILE"
    write_status "failed_rc_${rc}" false
  else
    write_status "completed" true
  fi
  sync_gcs
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "AUTO_SHUTDOWN=1: 15 秒后自动关机停表..." | tee -a "$LOG_FILE"
    sleep 15
    sudo shutdown -h now || true
  fi
}
trap on_exit EXIT

echo "=== HamLLM GCP H100 Run: $RUN_TAG (model=$MODEL, eval_only=$EVAL_ONLY) ===" | tee -a "$LOG_FILE"
write_status "prepare-data" false

PREP_CMD=(
  python scripts/qwen4_stage_runner.py prepare-data
  --out "$DATA_JSONL"
  --zh-upsample "$ZH_UPSAMPLE"
  --multi-upsample "$MULTI_UPSAMPLE"
  --prompt-format "$PROMPT_FORMAT"
)
if [ "$CLEAN_EXPLANATIONS" = "1" ]; then
  PREP_CMD+=(--clean-explanations)
fi
if [ "$V2_OPEN_ONLY" = "1" ]; then
  PREP_CMD+=(--v2-open-only)
fi
if [ -n "$HAM_SE_JSONL" ]; then
  PREP_CMD+=(--ham-se-jsonl "$HAM_SE_JSONL" --ham-se-max "$HAM_SE_MAX")
fi
if [ -n "$PRACTICAL_MANUALS_JSONL" ]; then
  PREP_CMD+=(--practical-manuals-jsonl "$PRACTICAL_MANUALS_JSONL")
fi
if [ -n "$RF_CPT_JSONL" ]; then
  PREP_CMD+=(--rf-cpt-jsonl "$RF_CPT_JSONL" --rf-cpt-max "$RF_CPT_MAX")
fi
if [ -n "$ANTENNA_ENG_JSONL" ]; then
  PREP_CMD+=(--extra-messages-jsonl "$ANTENNA_ENG_JSONL")
fi
if [ -n "$NEETS_DIR" ]; then
  PREP_CMD+=(--neets-dir "$NEETS_DIR" --neets-max "$NEETS_MAX")
fi
"${PREP_CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

if [ -n "$REUSE_BASE_PREDS" ] && [ -f "$REUSE_BASE_PREDS" ]; then
  echo "=== [Stage 1] 复用已有零样本基线 $REUSE_BASE_PREDS (跳过重复评测) ===" | tee -a "$LOG_FILE"
  cp "$REUSE_BASE_PREDS" "$EVAL_DIR/base_preds.json"
else
  echo "=== [Stage 1] 281 题四库零样本基线评测 (Qwen4-35B-A3B Base / $PROMPT_FORMAT) ===" | tee -a "$LOG_FILE"
  write_status "eval-base" false
  python scripts/qwen4_stage_runner.py eval-base \
    --model "$MODEL" \
    --out-dir "$EVAL_DIR" \
    --batch-size "$EVAL_BATCH" \
    --max-seq "$MAX_SEQ" \
    --prompt-format "$PROMPT_FORMAT" \
    --max-new-tokens "$MAX_NEW_TOKENS" 2>&1 | tee -a "$LOG_FILE"
  sync_gcs
fi

if [ "$EVAL_ONLY" = "1" ]; then
  echo "=== --eval-only 模式完成，结果见 $EVAL_DIR/base_eval.md ===" | tee -a "$LOG_FILE"
  exit 0
fi

EXTRA_TRAIN_ARGS=()
if [ "$RESPONSE_ONLY_LOSS" = "1" ]; then
  EXTRA_TRAIN_ARGS+=(--response-only-loss)
fi

if [ "$SKIP_SMOKE" != "1" ]; then
  echo "=== [Stage 2] 2 步 QLoRA 冒烟验证（独立子进程）===" | tee -a "$LOG_FILE"
  write_status "smoke-sft" false
  python scripts/qwen4_stage_runner.py train-sft \
    --model "$MODEL" \
    --data "$DATA_JSONL" \
    --out-dir "$RUN_DIR/smoke_trainer" \
    --adapter-out "$RUN_DIR/smoke_adapter" \
    --summary-out "$RUN_DIR/smoke_summary.json" \
    --lora-scope "$LORA_SCOPE" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --epochs 1 \
    --lr "$LR" \
    --max-seq "$MAX_SEQ" \
    --smoke-steps 2 \
    "${EXTRA_TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
  rm -rf "$RUN_DIR/smoke_trainer" "$RUN_DIR/smoke_adapter"
fi

echo "=== [Stage 3] 正式 QLoRA SFT 训练 (Qwen4-35B-A3B) ===" | tee -a "$LOG_FILE"
write_status "train-sft" false
python scripts/qwen4_stage_runner.py train-sft \
  --model "$MODEL" \
  --data "$DATA_JSONL" \
  --out-dir "$RUN_DIR/trainer" \
  --adapter-out "$RUN_DIR/adapter" \
  --summary-out "$RUN_DIR/sft_summary.json" \
  --lora-scope "$LORA_SCOPE" \
  --lora-r "$LORA_R" \
  --lora-alpha "$LORA_ALPHA" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --max-seq "$MAX_SEQ" \
  --save-steps "$SAVE_STEPS" \
  "${EXTRA_TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
sync_gcs

echo "=== [Stage 4] 281 题四库对比评测 (Base vs QLoRA Adapter / $PROMPT_FORMAT) ===" | tee -a "$LOG_FILE"
write_status "eval-adapter" false
python scripts/qwen4_stage_runner.py eval-adapter \
  --model "$MODEL" \
  --adapter "$RUN_DIR/adapter" \
  --base-preds "$EVAL_DIR/base_preds.json" \
  --out-dir "$EVAL_DIR" \
  --batch-size "$EVAL_BATCH" \
  --max-seq "$MAX_SEQ" \
  --prompt-format "$PROMPT_FORMAT" \
  --max-new-tokens "$MAX_NEW_TOKENS" 2>&1 | tee -a "$LOG_FILE"
sync_gcs

if [ "$RUN_PRACTICAL_EVAL" = "1" ]; then
  echo "=== [Stage 5] 10 题双语真实火腿实战抽检 (Practical Elmer Spot-Check) ===" | tee -a "$LOG_FILE"
  write_status "eval-practical" false
  python scripts/qwen4_stage_runner.py eval-practical \
    --model "$MODEL" \
    --adapter "$RUN_DIR/adapter" \
    --out-dir "$EVAL_DIR" \
    --max-seq "$MAX_SEQ" 2>&1 | tee -a "$LOG_FILE"
fi

echo "=== 全部完成！评测报告：$EVAL_DIR/eval.md & $EVAL_DIR/practical_eval.md ===" | tee -a "$LOG_FILE"
