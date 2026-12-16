#!/usr/bin/env bash
# Setup environment on a GCP 1x H100 80GB VM (a3-highgpu-1g, us-central1) for HamLLM Qwen4-35B-A3B.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== [1/4] 硬件与磁盘检查 ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -h
df -h "$REPO_DIR"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
RAM_GB=$(free -g | awk '/^Mem:/{print $2}')
DISK_GB=$(df -BG "$REPO_DIR" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
echo "Detected: VRAM=${VRAM_MB} MiB | RAM=${RAM_GB} GiB | Free Disk=${DISK_GB} GiB"
if [ "${VRAM_MB}" -lt 70000 ]; then
  echo "WARNING: VRAM < 70 GiB; Qwen4-35B-A3B 建议在 80GB H100/A100 上运行。"
fi
if [ "${RAM_GB}" -lt 96 ]; then
  echo "WARNING: RAM < 96 GiB; Qwen4-35B-A3B 的 20.5B PLE 表放主机内存建议 >= 128 GiB RAM（a3-highgpu-1g 自带 234 GiB）。"
fi
if [ "${DISK_GB}" -lt 150 ]; then
  echo "WARNING: 可用磁盘 < 150 GiB; 请确保系统盘/数据盘足够存放 Qwen4-35B-A3B 权重缓存。"
fi

echo "=== [2/4] 使用 uv 创建 Python 3.12 独立虚拟环境 (.venv_qwen4) ==="
# Qwen4 (qwen4_moe) 需要 transformers>=5.26.0，而 transformers>=5.26 需要 Python>=3.11；
# 使用 uv 管理的独立 Python 3.12 自带 Python.h（供 Triton JIT 编译）并避免系统旧包/CUDA 冲突。
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

VENV_DIR="$REPO_DIR/.venv_qwen4"
if [ -d "$VENV_DIR" ]; then
  PY_MINOR=$("$VENV_DIR/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "0.0")
  if [ "$PY_MINOR" != "3.12" ]; then
    echo "Removing old venv (python $PY_MINOR != 3.12)..."
    rm -rf "$VENV_DIR"
  fi
fi
if [ ! -d "$VENV_DIR" ]; then
  uv venv --python 3.12 "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "=== [3/4] 安装 Day-0 Unsloth + Transformers>=5.26 + TRL + PEFT + bitsandbytes ==="
uv pip install --upgrade \
  unsloth unsloth_zoo \
  "trl>=0.22.0" \
  "peft>=0.17.0" \
  "datasets>=4.0.0" \
  "accelerate>=1.10.0" \
  bitsandbytes hf_xet pypdf httpx
# unsloth 2026.12.6 元数据暂将 transformers 锁在 <=5.18.0，而 Qwen4 (qwen4_moe) 需要 >=5.26.0
uv pip install --no-deps --upgrade "transformers>=5.26.0" "huggingface-hub>=2.0.0"

python -c "
import importlib.metadata as m, sys, sysconfig, os, torch
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
pkgs = ['torch', 'transformers', 'trl', 'peft', 'datasets', 'accelerate', 'bitsandbytes', 'unsloth']
print('Python:', sys.version.split()[0], '| Python.h:', os.path.isfile(os.path.join(sysconfig.get_path('include'), 'Python.h')))
print('Versions:', ' | '.join(f'{p}={m.version(p)}' for p in pkgs))
print('qwen4_moe supported:', 'qwen4_moe' in CONFIG_MAPPING)
print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0), '| bf16:', torch.cuda.is_bf16_supported())
assert 'qwen4_moe' in CONFIG_MAPPING, 'transformers still lacks qwen4_moe!'
"

echo "=== [4/4] 校验本地 v2.1 训练数据与防泄漏闸门 ==="
python scripts/prepare_crac_raw.py
if [ ! -f data/train/fcc_part97_v1.jsonl ] && [ -f data/verified/fcc_part97/open.jsonl ]; then
  python scripts/holdout.py filter --from data/verified/fcc_part97/open.jsonl --to data/train/fcc_part97_v1.jsonl
fi
if [ ! -f data/train/cn_corpus_v1.jsonl ] && [ -f data/verified/cn_corpus/open.jsonl ]; then
  python scripts/holdout.py filter --from data/verified/cn_corpus/open.jsonl --to data/train/cn_corpus_v1.jsonl
fi
if [ ! -f data/train/rf_prop_v1.jsonl ] && [ -f scripts/rf_prop_eval.py ]; then
  python scripts/rf_prop_eval.py export-train
fi
python scripts/holdout.py check

echo ""
echo "GCP H100 环境初始化完成！下一步可在 tmux 中运行："
echo "  GCS_BUCKET=gs://你的桶名 AUTO_SHUTDOWN=1 bash scripts/gcp_run_qwen4.sh --eval-only   # 先测 5 分钟零样本基线"
echo "  GCS_BUCKET=gs://你的桶名 AUTO_SHUTDOWN=1 bash scripts/gcp_run_qwen4.sh               # 跑完整基线 + QLoRA SFT + 对比评测"
