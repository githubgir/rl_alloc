"""Single-asset trading environment (paper Section 3.4).

Gymnasium-style. Continuous action a_vol in [-1, 1] interpreted as a position
adjustment (Eq. 3-4): negative = sell, positive = buy, magnitude scaled by 100
units. Reward is delegated to ``reward.compute_reward`` so the static vs.
breathing ablation is a one-line swap.

The environment is feature-agnostic: you pass in the state matrix (raw+technical,
batch-VMD, or causal-VMD features) so the same env serves the whole grid.
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except Exception:  # pragma: no cover - gym optional at scaffold stage
    _HAS_GYM = False
    gym = None

from .reward import RewardConfig, compute_reward

_Base = gym.Env if _HAS_GYM else object


class TradingEnv(_Base):
    """Continuous-action single-asset trading environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: np.ndarray,
        features: np.ndarray,
        *,
        initial_balance: float = 100_000.0,
        trade_scale: float = 100.0,
        momentum_lag: int = 20,
        reward_cfg: RewardConfig | None = None,
    ):
        super().__init__()
        assert len(prices) == len(features), "prices and features length mismatch"
        self.prices = np.asarray(prices, dtype=float)
        self.features = np.asarray(features, dtype=float)
        self.initial_balance = initial_balance
        self.trade_scale = trade_scale
        self.momentum_lag = momentum_lag
        self.reward_cfg = reward_cfg or RewardConfig()

        n_feat = self.features.shape[1]
        if _HAS_GYM:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            # state = features + [normalized position, normalized cash]
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(n_feat + 2,), dtype=np.float32
            )
        self.reset()

    # -- gym API ---------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if _HAS_GYM:
            super().reset(seed=seed)
        self.t = self.momentum_lag
        self.balance = self.initial_balance
        self.position = 0.0
        self.asset_max = self.initial_balance
        self.prev_asset = self.initial_balance
        return self._obs(), {}

    def step(self, action):
        a_vol = float(np.clip(np.asarray(action).ravel()[0], -1.0, 1.0))
        price = self.prices[self.t]

        trade_units = self._execute(a_vol, price)
        asset_now = self.balance + self.position * price
        self.asset_max = max(self.asset_max, asset_now)
        drawdown = (self.asset_max - asset_now) / self.asset_max if self.asset_max else 0.0
        r_m = self._momentum()

        reward = compute_reward(
            asset_prev=self.prev_asset,
            asset_now=asset_now,
            trade_units=trade_units,
            price=price,
            drawdown=drawdown,
            a_vol=a_vol,
            r_m=r_m,
            cfg=self.reward_cfg,
        )

        self.prev_asset = asset_now
        self.t += 1
        terminated = self.t >= len(self.prices)
        obs = self._obs() if not terminated else np.zeros(
            self.observation_space.shape if _HAS_GYM else (self.features.shape[1] + 2,),
            dtype=np.float32,
        )
        info = {"asset": asset_now, "drawdown": drawdown, "regime": r_m}
        return obs, float(reward), terminated, False, info

    # -- internals -------------------------------------------------------------
    def _execute(self, a_vol: float, price: float) -> float:
        """Eq. (4): convert a_vol into actual traded units and update account."""
        if a_vol > 0:  # buy
            units = min(self.balance / price, a_vol * self.trade_scale)
            self.balance -= units * price
            self.position += units
            return units
        if a_vol < 0:  # sell
            units = min(self.position, -a_vol * self.trade_scale)
            self.balance += units * price
            self.position -= units
            return units
        return 0.0

    def _momentum(self) -> float:
        """Eq. (9): r_m from closes in [t-L, t-1] (strictly past)."""
        lag = self.momentum_lag
        if self.t - lag < 0:
            return 0.0
        p_now = self.prices[self.t - 1]
        p_past = self.prices[self.t - lag]
        return (p_now - p_past) / lag

    def _obs(self) -> np.ndarray:
        feat = self.features[self.t]
        pos_n = self.position * self.prices[self.t] / self.initial_balance
        cash_n = self.balance / self.initial_balance
        return np.concatenate([feat, [pos_n, cash_n]]).astype(np.float32)
