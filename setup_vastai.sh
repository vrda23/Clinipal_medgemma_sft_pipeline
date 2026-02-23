#!/bin/bash
# =============================================================================
# Vast.ai Setup Script — Clinipal MedGemma SFT Training
# =============================================================================
#
# Sets up a Vast.ai instance for training:
#   1. Installs Python dependencies
#   2. Logs into HuggingFace (required for gated MedGemma model)
#   3. Downloads the training dataset from HuggingFace
#   4. Optionally installs Flash Attention 2
#
# Usage:
#   export HF_TOKEN=your_huggingface_token
#   chmod +x setup_vastai.sh
#   ./setup_vastai.sh
#
# Environment variables:
#   HF_TOKEN       - (Required) HuggingFace token for gated models
#   INSTALL_FA2    - Set to "1" to install Flash Attention 2
# =============================================================================

set -e

echo "=============================================="
echo "Clinipal MedGemma SFT Training Setup"
echo "=============================================="
echo ""

# Check for GPU
if ! nvidia-smi &> /dev/null; then
    echo "ERROR: No GPU detected!"
    exit 1
fi

echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo ""

# =============================================================================
# 1. Install Python Dependencies
# =============================================================================
echo ">>> Installing Python dependencies..."

pip install --upgrade pip

if ! python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo "Installing PyTorch with CUDA..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
fi

pip install -r requirements.txt

echo ">>> Dependencies installed successfully!"
echo ""

# =============================================================================
# 2. Install Flash Attention 2 (Optional)
# =============================================================================
if [ "${INSTALL_FA2}" = "1" ]; then
    echo ">>> Installing Flash Attention 2..."
    pip install flash-attn --no-build-isolation
    echo ">>> Flash Attention 2 installed!"
    echo ""
fi

# =============================================================================
# 3. Login to HuggingFace (Required for MedGemma)
# =============================================================================
if [ -n "${HF_TOKEN}" ]; then
    echo ">>> Logging into HuggingFace..."
    huggingface-cli login --token "${HF_TOKEN}"
    echo ">>> HuggingFace login successful!"
else
    echo "WARNING: HF_TOKEN not set. You will not be able to download MedGemma."
    echo "Set it with: export HF_TOKEN=your_token"
fi
echo ""

# =============================================================================
# 4. Download Training Dataset from HuggingFace
# =============================================================================
if [ ! -f "sft_dataset.jsonl" ]; then
    echo ">>> Downloading training dataset from HuggingFace..."
    python -c "
from datasets import load_dataset
import json

ds = load_dataset('Vrda/synthetic-medical-mistakes-dataset', split='train')
with open('sft_dataset.jsonl', 'w') as f:
    for item in ds:
        f.write(json.dumps(item) + '\n')
print(f'Saved {len(ds)} samples to sft_dataset.jsonl')
"
    echo ">>> Dataset downloaded!"
else
    echo ">>> sft_dataset.jsonl already exists, skipping download."
fi
echo ""

# =============================================================================
# 5. Pre-cache Model Tokenizer
# =============================================================================
echo ">>> Pre-downloading MedGemma tokenizer..."

python -c "
from transformers import AutoTokenizer, AutoConfig

model_name = 'google/medgemma-27b-it'
print(f'Downloading tokenizer from {model_name}...')
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
print('Tokenizer and config cached. Full model will be loaded during training.')
"

echo ">>> Model preparation complete!"
echo ""

# =============================================================================
# 6. Verify Setup
# =============================================================================
echo ">>> Verifying setup..."

python -c "
import torch
import transformers
import peft
import trl
import bitsandbytes

print('Package versions:')
print(f'  torch:          {torch.__version__}')
print(f'  transformers:   {transformers.__version__}')
print(f'  peft:           {peft.__version__}')
print(f'  trl:            {trl.__version__}')
print(f'  bitsandbytes:   {bitsandbytes.__version__}')
print()
print(f'CUDA available:   {torch.cuda.is_available()}')
print(f'CUDA version:     {torch.version.cuda}')
print(f'GPU:              {torch.cuda.get_device_name(0)}')
print(f'GPU memory:       {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "To start training:"
echo "  python train_sft.py --dataset sft_dataset.jsonl --output_dir ./outputs"
echo ""
echo "For all options:"
echo "  python train_sft.py --help"
echo ""
