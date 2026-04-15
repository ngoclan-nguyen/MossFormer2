#!/bin/bash
# setup.sh — Cài môi trường train MossFormer2 trên H100 CUDA 12.8
# Chạy 1 lần sau khi upload dataset xong: bash setup.sh

set -e

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
CVS_DIR="$WORK_DIR/ClearerVoice-Studio"
TRAIN_SS="$CVS_DIR/train/speech_separation"

echo "========================================"
echo " MossFormer2 Training Setup (H100 + CUDA 12.8)"
echo " WORK_DIR: $WORK_DIR"
echo "========================================"

# 1. System packages
echo "[1/4] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y -qq libsndfile1 build-essential git wget tmux htop unzip

# 2. Conda environment
echo "[2/4] Creating conda environment 'mossformer2'..."
conda create -n mossformer2 python=3.10 -y

# 3. PyTorch + packages
echo "[3/4] Installing PyTorch 2.4.1 + torchaudio (compatible với CUDA 12.8)..."
conda run -n mossformer2 pip install \
    torch==2.4.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu124 \
    --quiet

echo "Installing requirements + Jupyter..."
conda run -n mossformer2 pip install \
    -r "$WORK_DIR/requirements.txt" \
    jupyter ipykernel tensorboard \
    --quiet

# Verify
echo "Verifying installation..."
conda run -n mossformer2 python -c "
import torch
print(f'PyTorch : {torch.__version__}')
print(f'CUDA    : {torch.version.cuda}')
print(f'GPU     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\"}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
conda run -n mossformer2 python -m ipykernel install --user --name mossformer2 --display-name "mossformer2"

# 4. Sparse clone ClearerVoice-Studio
echo "[4/4] Sparse clone ClearerVoice-Studio..."
if [ ! -d "$TRAIN_SS" ]; then
    mkdir -p "$CVS_DIR"
    cd "$CVS_DIR"
    git init
    git remote add origin https://github.com/modelscope/ClearerVoice-Studio.git
    git sparse-checkout init --cone
    git sparse-checkout set train/speech_separation
    git pull origin main --depth=1
    cd "$WORK_DIR"
    echo "✓ Sparse clone xong"
else
    echo "✓ ClearerVoice-Studio đã tồn tại"
fi

echo ""
echo "✓ Setup hoàn tất!"
echo ""
echo "Tiếp theo (khi dataset đã giải nén xong):"
echo "  conda activate mossformer2"
echo "  jupyter lab"
echo ""
echo "Hoặc chạy train trực tiếp: bash train.sh"