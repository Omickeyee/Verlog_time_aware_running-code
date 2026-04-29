import gymnasium as gym
from PIL import Image

POSSIBLE_ACTIONS = [
    "turn left",
    "turn to the left",
    "turn right",
    "turn to the right",
    "go forward",
    "move forward",
    "pick up",
    "pick it up",
    "drop",
    "toggle",
    "open",
    "turning left",
    "turning right",
    "moving forward",
    "picking up",
    "dropping",
    "toggling",
    "opening",
]

class BabyAILLMAgentsWrapper(gym.Wrapper):
    def __init__(self, env, vlm=False, **kwargs):
        super().__init__(env)
        self.env = env
        self.format_penalty = kwargs.get("format_penalty", 0.0)
        self.binary_reward = kwargs.get("binary_reward", False)
        # Time-aware penalties (now handled by global reward function)
        self.step_cost = kwargs.get("step_cost", 0.0)
        self.compute_cost_coef = kwargs.get("compute_cost_coef", 0.0)
        self._last_raw_len = 0  # set by extract_action(), read by step()
        
    def __getattr__(self, name):
        return getattr(self.env, name)
    
    def reset(self, **kwargs):
        self._episode_steps = 0
        self._total_tokens = 0
        self.last_obs = None
        return self.env.reset(**kwargs)
    
    def step(self, action, is_valid=True):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Track steps
        self._episode_steps += 1
        self._total_tokens += self._last_raw_len

        if not is_valid:
            reward = -self.format_penalty
        if self.binary_reward:
            reward = 1.0 if reward > 0 else 0.0

        # ── Fix 3: Terminal step-based efficiency reward ──────────────────
        if terminated or truncated:
            task_success = reward > 0  # BabyAI gives +1 only on success
            
            if task_success:
                # Budget = max_steps the env allows (GoToRedBallGrey = ~50 steps)
                # Efficiency based on steps, not characters
                max_steps = getattr(self.env, 'max_steps', 50)
                efficiency = max(0.0, 1.0 - self._episode_steps / max_steps)
                reward = 1.0 + 0.5 * efficiency  # correct + efficiency bonus
            else:
                reward = -1.0  # failed: flat penalty, no efficiency component
        else:
            reward = 0.0  # no intermediate reward — wait for terminal signal
        # ─────────────────────────────────────────────────────────────────────

        if self.last_obs is not None:
            is_loop = obs["text"]["long_term_context"] == self.last_obs
        else:
            is_loop = False
        self.last_obs = obs["text"]["long_term_context"]

        info["metrics"] = {
            "behavior/loop_rate": 1.0 if is_loop else 0.0,
            "behavior/raw_action_len": float(self._last_raw_len),
            "behavior/total_tokens": float(self._total_tokens),
            "behavior/episode_steps": float(self._episode_steps),
        }

        # Essential for NaiveRewardManager to find the environment reward
        info["reward_scores"] = {0: reward}

        return obs, reward * 1.0, terminated, truncated, info
    
    def extract_action(self, action):
        full_action = str(action)
        parsed = full_action.strip().lower()
        
        # Strip colon and whitespace after Action:
        if "action:" in parsed:
            parsed = parsed.split("action:")[-1].strip()
        elif "action" in parsed:
            parsed = parsed.split("action")[-1].strip()
        
        # Strip leading colon if present
        parsed = parsed.lstrip(":").strip()
        
        # Normalize underscores and spaces
        parsed = parsed.replace("_", " ")
        
        # Common aliases
        alias_map = {
            "turnleft": "turn left",
            "turnright": "turn right",
            "go right": "turn right",
            "go left": "turn left",
            "goforward": "go forward",
            "move forward": "go forward",
            "go forward": "go forward",
            "pickup": "pick up",
            "turn left": "turn left",
            "turn right": "turn right",
            "forward": "go forward", 
            "open": "open",
        }
        
        parsed = alias_map.get(parsed, parsed)
        
        # Take only first word/phrase if model output multiple lines
        parsed = parsed.split("\n")[0].strip()
        
        is_valid = parsed in self.language_action_space
        valid_action = parsed if is_valid else self.default_action
        
        # Store for token tracking
        self._last_raw_len = len(full_action)
        
        metrics = {
            "behavior/valid_action_ratio": 1.0 if is_valid else 0.0,
            "behavior/plan_length": sum(
                full_action.lower().count(a.lower()) for a in POSSIBLE_ACTIONS
            ),
            "behavior/backtrack_length": sum(
                full_action.lower().count(w.lower()) 
                for w in ["However", "but", "wait", "cannot"]
            ),
        }
        
        return full_action, valid_action, is_valid, metrics