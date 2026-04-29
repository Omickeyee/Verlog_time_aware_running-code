#!/bin/bash
source .env
pid=$1  # ranges from 0 to num_commands*num_jobs-1 
step=$2 # ranges from 0 to num_jobs-1
#cmd=`tr '*' ' ' <<< $3` # replace * with space
#echo $cmd

export HOME=$_CONDOR_SCRATCH_DIR
export TRANSFORMERS_CACHE=$_CONDOR_SCRATCH_DIR/models
export HF_DATASETS_CACHE=$_CONDOR_SCRATCH_DIR/datasets
export HF_MODULES_CACHE=$_CONDOR_SCRATCH_DIR/modules
export HF_METRICS_CACHE=$_CONDOR_SCRATCH_DIR/metrics
export HF_HOME=$_CONDOR_SCRATCH_DIR/hf_home

# HTCondor populates CUDA_VISIBLE_DEVICES with UUIDs which crashes vLLM integer casting.
export CUDA_VISIBLE_DEVICES=0
# Ray master node has 0 GPUs, so PyTorch auto-detect fails during JIT compilation. We compile a fat binary.
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0"
export TORCHINDUCTOR_CACHE_DIR=$_CONDOR_SCRATCH_DIR/torch_cache
export TORCH_COMPILE_CACHE=$_CONDOR_SCRATCH_DIR/torch_compile_cache
export XDG_CACHE_HOME=$_CONDOR_SCRATCH_DIR/xdg_cache
export XDG_CONFIG_HOME=$_CONDOR_SCRATCH_DIR/xdg_config
export _USAGE_STATS_JSON_PATH=$_CONDOR_SCRATCH_DIR/vllm_usage
export VLLM_USAGE_DISABLE=1

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NCCL_P2P_DISABLE=1
export OUTLINES_CACHE_DIR='/tmp/.outlines'
export USER=sandbox
export LOGNAME=sandbox
export RAY_TMPDIR=/tmp/ray_$USER

# fetch code from /staging/
CODENAME=llm-starter
echo "fetching code from /staging/${CHTC_USER}/${CODENAME}.tar.gz"

cp /staging/${CHTC_USER}/${CODENAME}.tar.gz .
tar -xzf ${CODENAME}.tar.gz
rm ${CODENAME}.tar.gz
cd ${CODENAME}

wandb login ${WANDB_API_KEY}
hf auth login --token ${HF_TOKEN}

echo "fetching Verlog codebase from /staging/${CHTC_USER}/Verlog.tar.gz"
cp /staging/${CHTC_USER}/Verlog.tar.gz .
tar -xzf Verlog.tar.gz
rm Verlog.tar.gz

# Ensure python looks in the current folder to find the file we just made
export PYTHONPATH=$(pwd):$(pwd)/Verlog:$PYTHONPATH
# Ensure all BabyAI dependencies are present
python3 -m pip install gymnasium minigrid pandas
python3 -m pip install -e Verlog

# You can pass a string containing a general python command to execute here
#$cmd

# generate BabyAI navigation dataset (scaled up to reach 200 steps)
# We use a temp directory in scratch to avoid disk quota issues
mkdir -p $HOME/data/babyai
python3 Verlog/examples/data_preprocess/babyai.py --local_save_dir $HOME/data/babyai --num_samples 50000

# Run BabyAI environment training (Professional Tuning Parameters)
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
  data.train_files=$HOME/data/babyai/train.parquet \
  data.val_files=$HOME/data/babyai/test.parquet \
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