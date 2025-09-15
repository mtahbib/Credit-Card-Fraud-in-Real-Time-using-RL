# src/rl_env.py
import gymnasium as gym
import numpy as np

class CreditFraudEnv(gym.Env):
    """
    Streaming triage environment for credit card fraud.
    Actions:
      0 = APPROVE, 1 = REVIEW (consumes budget), 2 = BLOCK
    Observation:
      [original features ... , xgb_score, budget_ratio]
    Reward (default):
      TP block: +5.0
      FP block: -2.0
      FN approve: -10.0
      TN approve: +0.2
      REVIEW: -0.2 (+3.0 extra if label==fraud)
      Over-budget review: -5.0
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        X,                  # pandas.DataFrame or np.ndarray (already scaled/derived)
        y,                  # pandas.Series or np.ndarray (0/1)
        xgb_scores,         # np.ndarray of float prob for class=1
        review_rate=0.05,   # budget as fraction of episode length
        episode_len=5000,
        seed=42,
        reward_cfg=None
    ):
        super().__init__()
        self.rng = np.random.default_rng(seed)

        # Convert inputs to numpy
        self.X = X.values.astype(np.float32) if hasattr(X, "values") else np.asarray(X, dtype=np.float32)
        self.y = y.values.astype(np.int64)   if hasattr(y, "values") else np.asarray(y, dtype=np.int64)
        self.scores = np.asarray(xgb_scores, dtype=np.float32)

        # Concatenate features with xgb_score
        self.s = np.c_[self.X, self.scores]  # shape: (n, d + 1)
        self.n, self.d = self.s.shape

        # Episode settings
        self.episode_len = int(min(max(1, episode_len), self.n))  # clamp to [1, n]
        self.review_rate = float(review_rate)

        # Rewards
        self.rc = reward_cfg or dict(
            tp_block=5.0,
            fp_block=-2.0,
            fn=-10.0,
            tn=0.2,
            review_cost=-0.2,
            review_catch=3.0,
            over_budget=-5.0,
        )

        # Spaces: observation adds 1 more for budget_ratio
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.d + 1,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(3)  # 0 approve, 1 review, 2 block

        # Internal state
        self.idx = None
        self.ptr = 0
        self.review_budget = 0

        # Initialize
        self.reset()

    def _obs(self):
        # budget remaining per remaining steps (rough ratio)
        remaining = max(1, self.episode_len - self.ptr)
        budget_ratio = np.array([self.review_budget / float(remaining)], dtype=np.float32)
        return np.concatenate([self.s[self.idx[self.ptr]], budget_ratio], axis=0).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # SAFE start: when episode_len == n, must start at 0
        if self.n <= self.episode_len:
            start = 0
        else:
            # inclusive upper bound: n - episode_len
            start = self.rng.integers(0, self.n - self.episode_len + 1)

        self.idx = np.arange(start, start + self.episode_len, dtype=np.int64)
        self.ptr = 0
        self.review_budget = int(round(self.review_rate * self.episode_len))
        return self._obs(), {}

    def step(self, action: int):
        i = self.idx[self.ptr]
        label = self.y[i]
        rew = 0.0

        if action == 2:  # BLOCK
            rew = self.rc["tp_block"] if label == 1 else self.rc["fp_block"]

        elif action == 0:  # APPROVE
            rew = self.rc["tn"] if label == 0 else self.rc["fn"]

        else:  # REVIEW
            if self.review_budget > 0:
                self.review_budget -= 1
                rew = self.rc["review_cost"] + (self.rc["review_catch"] if label == 1 else 0.0)
            else:
                rew = self.rc["over_budget"]

        self.ptr += 1
        done = self.ptr >= self.episode_len

        if done:
            # Return a zero obs when done per Gymnasium API guidance
            zero_obs = np.zeros(self.d + 1, dtype=np.float32)
            return zero_obs, float(rew), True, False, {}

        return self._obs(), float(rew), False, False, {}
