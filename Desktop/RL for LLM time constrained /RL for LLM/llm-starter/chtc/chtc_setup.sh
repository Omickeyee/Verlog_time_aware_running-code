#!/bin/zsh
# CHTC Interactive Session Setup Script
# Run this script after logging in to CHTC to set up your environment

# Load environment variables from .env
if [ -f .env ]; then
    source .env
    echo "✓ Loaded environment from .env"
else
    echo "✗ Error: .env file not found"
    exit 1
fi

# Set user and home variables
export USER=sandbox
export LOGNAME=sandbox
export HOME=/tmp

# Set Python path to include current directory and Verlog
export PYTHONPATH=$(pwd):$(pwd)/Verlog:$PYTHONPATH

# Configure cache directories for HuggingFace and PyTorch
export TRANSFORMERS_CACHE=/tmp/models
export HF_DATASETS_CACHE=/tmp/datasets
export HF_MODULES_CACHE=/tmp/modules
export HF_METRICS_CACHE=/tmp/metrics
export HF_HOME=/tmp/hf_home
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache
export TORCH_COMPILE_CACHE=/tmp/torch_compile_cache
export XDG_CACHE_HOME=/tmp/xdg_cache
export XDG_CONFIG_HOME=/tmp/xdg_config

# CUDA and GPU settings
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NCCL_P2P_DISABLE=1
export OUTLINES_CACHE_DIR='/tmp/.outlines'
export RAY_TMPDIR=/tmp/ray_sandbox
export VLLM_USAGE_DISABLE=1

# Create all necessary cache directories
mkdir -p /tmp/{models,datasets,modules,metrics,hf_home,torch_cache,torch_compile_cache,xdg_cache,xdg_config,.outlines}

echo "✓ Environment setup complete!"
echo "✓ User: ${USER}"
echo "✓ Home: ${HOME}"
echo "✓ PYTHONPATH: ${PYTHONPATH}"
echo ""
echo "Next steps:"
echo "1. Run: bash submit_interactive.sh 1"
echo "2. Or continue with manual setup (see README.md)"
