#!/bin/bash
# train.sh — MossFormer2_SS_16K Training (Single GPU - Khuyến nghị)
# Chạy sau khi đã chạy Cell 1-2-3 trong notebook

set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="${REPO_ROOT}/ClearerVoice-Studio/train/speech_separation"
CONFIG="${REPO_ROOT}/MossFormer2_SS_16K.yaml"

echo "=========================================="
echo "   MossFormer2_SS_16K Training (Single GPU)"
echo "=========================================="
echo "Config file   : ${CONFIG}"
echo "Train dir     : ${TRAIN_DIR}"
echo ""

# Kiểm tra
if [ ! -f "${CONFIG}" ]; then
    echo "❌ Không tìm thấy config: ${CONFIG}"
    echo "   → Hãy chạy Cell 1 → 2 → 3 trong notebook trước!"
    exit 1
fi

if [ ! -f "${TRAIN_DIR}/train.py" ]; then
    echo "❌ Không tìm thấy train.py — Chạy setup.sh trước"
    exit 1
fi

# Kiểm tra GPU
python -c '
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
' 

echo ""
echo "Bắt đầu training MossFormer2_SS_16K trên 1 GPU H100..."
echo "Log file: ${REPO_ROOT}/train.log"
echo ""

cd "${TRAIN_DIR}"

CKPT_DIR="${REPO_ROOT}/checkpoints/MossFormer2_SS_16K"
mkdir -p "${CKPT_DIR}"

CUDA_VISIBLE_DEVICES=0 python -W ignore train.py \
    --config "${CONFIG}" \
    --checkpoint_dir "${CKPT_DIR}" \
    --print_freq 10 \
    --checkpoint_save_freq 5000

echo ""
echo "Training finished or stopped."