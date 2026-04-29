# CHTC Interactive Job Setup Guide

This guide walks you through running an interactive job on CHTC (Center for High Throughput Computing) for training LLM models with Verlog.

## Prerequisites

- CHTC account with active credentials
- `.env` file configured with:
  - `CHTC_USER`: Your CHTC username
  - `WANDB_API_KEY`: Your Weights & Biases API key
  - `HF_TOKEN`: Your Hugging Face authentication token

## Quick Start (Recommended)

### Step 1: Login to CHTC
```bash
zsh login_chtc.sh
```

**⚠️ Important:** Use `zsh`, not `bash`. The script is written for zsh and will fail with bash.

### Step 2: Setup Environment
Once logged in to CHTC, run:
```bash
source chtc_setup.sh
```

This script will automatically:
- Load your `.env` variables
- Set up all required Python paths
- Configure GPU and CUDA settings
- Create necessary cache directories
- Install/verify dependencies

### Step 3: Submit Interactive Job
```bash
bash submit_interactive.sh 1
```

The `1` at the end specifies the number of GPUs. Change to `2`, `3`, etc. for more GPUs.

### Step 4: Generate Dataset & Train
Once in the interactive session, you'll see a prompt like:
```
I have no name!@gpulab2004:/tmp/llm-starter$
```

**Download code and extract:**
```bash
cd /tmp
cp /staging/okhade/llm-starter.tar.gz .
tar -xzf llm-starter.tar.gz
rm llm-starter.tar.gz
cd llm-starter
```

**Extract Verlog:**
```bash
cp /staging/okhade/Verlog.tar.gz .
tar -xzf Verlog.tar.gz
rm Verlog.tar.gz
```

**Install dependencies:**
```bash
python3 -m pip install --user gymnasium minigrid pandas torch numpy
pip install --break-system-packages gymnasium minigrid pandas
```

**Generate BabyAI dataset:**
```bash
mkdir -p data/babyai
python3 Verlog/examples/data_preprocess/babyai.py --local_save_dir data/babyai --num_samples 50000
```

**Run training:**
```bash
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
  data.train_files=data/babyai/train.parquet \
  data.val_files=data/babyai/test.parquet \
  data.train_batch_size=128 \
  data.max_prompt_length=256 \
  data.max_response_length=256 \
  ++data.truncate=True \
  +env.name="BabyAI-GoToRedBallGrey-v0" \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  ++actor_rollout_ref.actor.entropy_coeff=0.01 \
  ++actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.2 \
  actor_rollout_ref.rollout.dtype=float16 \
  +actor_rollout_ref.model.override_config.torch_dtype=float16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  critic.optim.lr=1e-5 \
  ++critic.grad_clip=1.0 \
  critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  +critic.model.override_config.torch_dtype=float16 \
  critic.ppo_micro_batch_size_per_gpu=4 \
  algorithm.kl_ctrl.kl_coef=0.05 \
  ++critic.cliprange_value=0.2 \
  trainer.logger=['console','wandb'] \
  trainer.val_before_train=False \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=100 \
  trainer.test_freq=20 \
  trainer.total_training_steps=200 \
  trainer.project_name="babyai_time_aware" \
  trainer.experiment_name="ppo_smart_budget_v1" \
  2>&1 | tee verl_demo.log
```

Training logs will be saved to `verl_demo.log`.

## Troubleshooting

### Error: "bad substitution" in login_chtc.sh
**Solution:** Use `zsh login_chtc.sh` instead of `bash login_chtc.sh`

### Error: "getpwuid(): uid not found"
**Solution:** Run `source chtc_setup.sh` to set USER and LOGNAME variables

### Error: "No module named 'gymnasium'"
**Solution:** Install packages with both methods:
```bash
python3 -m pip install --user gymnasium minigrid pandas
pip install --break-system-packages gymnasium minigrid pandas
```

### Error: "CUDA architecture flags"
**Solution:** Run `source chtc_setup.sh` to set TORCH_CUDA_ARCH_LIST

### Training is very slow or out of memory
**Solution:** Reduce batch size or GPU memory utilization:
```bash
# In training command, change:
actor_rollout_ref.rollout.gpu_memory_utilization=0.1  # was 0.2
data.train_batch_size=64  # was 128
```

## Files in This Directory

- `login_chtc.sh` - Login script (use with zsh)
- `submit.sh` - Submit non-interactive job
- `submit_interactive.sh` - Submit interactive job
- `chtc_setup.sh` - **NEW**: Auto-setup environment variables (recommended)
- `job.sh` - Actual training script executed by HTCondor
- `job.sub` - Non-interactive job submission file
- `job_i.sub` - Interactive job submission file
- `.env` - Configuration file (user credentials)
- `README.md` - This file

## Next Steps

After training completes:

1. **Check results:**
   ```bash
   ls -la results/interactive/
   cat verl_demo.log
   ```

2. **Download results:**
   From your local machine:
   ```bash
   scp -r okhade@ap2001.chtc.wisc.edu:/home/okhade/results ./
   ```

3. **Monitor on W&B:**
   Check your Weights & Biases project for real-time training metrics

## Resources

- CHTC Documentation: https://chtc.cs.wisc.edu/
- Verlog GitHub: https://github.com/verlai/verl
- Weights & Biases: https://wandb.ai/
- Hugging Face: https://huggingface.co/

## Support

For issues:
1. Check the troubleshooting section above
2. Review `verl_demo.log` for detailed error messages
3. Contact CHTC support: https://chtc.cs.wisc.edu/chtc-support
