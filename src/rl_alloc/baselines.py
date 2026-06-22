"""Non-RL baselines for the attribution grid.

If these match PPO, the RL machinery is not where the value comes from.

- buy_and_hold : the floor any strategy must clear to be interesting.
- naive_regime : the paper's 2% momentum switch (Eq. 9-10) used DIRECTLY as a
                 position rule, with no learning at all. Goes long in bull
                 regimes, flat/short in bear, half in range.
"""

from __future__ import annotations

import numpy as np


def buy_and_hold(prices: np.ndarray, initial_balance: float = 100_000.0) -> np.ndarray:
    prices = np.asarray(prices, dtype=float)
    units = initial_balance / prices[0]
    return units * prices


def naive_regime(
    prices: np.ndarray,
    initial_balance: float = 100_000.0,
    momentum_lag: int = 20,
    up: float = 0.02,
    down: float = -0.02,
) -> np.ndarray:
    """Rule-based regime strategy: target exposure set by past-20d momentum.

    Exposure (fraction of equity in the asset):
        bull  (r_m > +2%): 1.0
        range            : 0.5
        bear  (r_m < -2%): 0.0
    Rebalances daily using only past prices for the regime signal (causal).
    """
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    asset = np.empty(n)
    asset[0] = initial_balance
    cash = initial_balance
    units = 0.0

    for t in range(1, n):
        # regime from closes in [t-lag, t-1]
        if t - momentum_lag >= 0:
            r_m = (prices[t - 1] - prices[t - momentum_lag]) / momentum_lag
        else:
            r_m = 0.0
        target = 1.0 if r_m > up else (0.0 if r_m < down else 0.5)

        equity = cash + units * prices[t]
        target_value = target * equity
        units = target_value / prices[t]
        cash = equity - units * prices[t]
        asset[t] = cash + units * prices[t]

    return asset
