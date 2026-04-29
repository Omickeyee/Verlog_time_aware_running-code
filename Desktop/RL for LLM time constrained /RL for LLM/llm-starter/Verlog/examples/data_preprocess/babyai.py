import argparse
import os
import uuid
import numpy as np
import pandas as pd
import gymnasium as gym
import minigrid
minigrid.register_minigrid_envs()
from verl.envs.environments.babyai_text import BabyAITextCleanLangWrapper
from verl.utils.hdfs_io import makedirs

def generate_babyai_prompts(num_samples=100):
    dataset = []
    
    broken_bonus_envs = {
        "BabyAI-PutNextS5N2Carrying-v0",
        "BabyAI-PutNextS6N3Carrying-v0",
        "BabyAI-PutNextS7N4Carrying-v0",
        "BabyAI-KeyInBox-v0",
    }
    
    all_env_ids = [eid for eid in gym.envs.registry if eid.startswith("BabyAI-") and eid not in broken_bonus_envs]
    
    # --- Bootstrapping Mode: Force the easiest environment ---
    env_ids = ["BabyAI-GoToRedBallGrey-v0"]
    # ---------------------------------------------------------
    
    for i in range(num_samples):
        eid = env_ids[0] # Use only the bootstrapping environment
        try:
            env = gym.make(eid)
            env = BabyAITextCleanLangWrapper(env)
            seed = i
            obs, info = env.reset(seed=seed)
            
            # The observation text is in obs['text']['long_term_context']
            obs_text = obs['text']['long_term_context']
            mission = obs['mission']
            
            # Estimate optimal steps (difficulty)
            # Standard BabyAI environments are grid-based. 
            # We can use a heuristic: GoToObj is easier than Boss etc.
            # Grid size is typically 7x7 or 18x18.
            optimal_steps = 10 # Default for GoToLocal
            if "GoToObj" in eid or "GoTo" in eid:
                optimal_steps = 15
            elif "Door" in eid or "Key" in eid:
                optimal_steps = 25
            elif "Boss" in eid:
                optimal_steps = 50
            
            data = {
                "data_source": "babyai",
                "prompt": [
                    {
                        "role": "system",
                        "content": "You are a navigation robot in a grid world. You must output exactly one action per turn. Output only the action word with no explanation.",
                    },
                    {
                        "role": "user", 
                        "content": f"""Mission: {mission}
{obs_text}

Valid actions: turn_left, turn_right, forward, open

Action:""",
                    }
                ],
                "ability": "navigation",
                "reward_model": {"style": "rule", "ground_truth": mission},
                "extra_info": {
                    "split": "train",
                    "index": i,
                    "env_id": eid,
                    "mission": mission,
                    "seed": seed,
                    "optimal_steps": optimal_steps,
                },
            }
            dataset.append(data)
            env.close()
        except Exception as e:
            print(f"Error generating sample {i}: {e}")
            continue
            
    return dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_save_dir", default="data/babyai")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()
    
    os.makedirs(args.local_save_dir, exist_ok=True)
    
    full_dataset = generate_babyai_prompts(num_samples=args.num_samples)
    
    # Split into train and test
    split_idx = int(len(full_dataset) * 0.8)
    train_data = full_dataset[:split_idx]
    test_data = full_dataset[split_idx:]
    
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)
    
    train_df.to_parquet(os.path.join(args.local_save_dir, "train.parquet"))
    test_df.to_parquet(os.path.join(args.local_save_dir, "test.parquet"))
    print(f"Generated {len(train_data)} train and {len(test_data)} test samples in {args.local_save_dir}")
