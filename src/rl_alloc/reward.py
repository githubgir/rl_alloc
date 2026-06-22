"""Reward functions (paper Section 3.4.3, Eq. 5-12).

Two variants, selected by name so the attribution grid can swap them:

- "static"    : fixed equal weighting of return and risk (the ablation baseline).
- "breathing" : the paper's regime-adaptive weighting driven by a 20-day
                momentum signal r_m (Eq. 9-10).

The regime signal is computed strictly from prices up to t-1 (the paper is
explicit about this for the reward, Eq. 9), so the reward itself is causal.
"""

from __future__ import annotations

from dataclasses import dataclass

ETA = 0.001   # transaction tax rate (Eq. 6)
MU = 0.01     # turnover penalty coefficient (Eq. 11)


def regime_weights(r_m: float, up: float = 0.02, down: float = -0.02):
    """Eq. (10): map momentum r_m -> (return_weight, risk_weight)."""
    if r_m > up:
        return 0.7, 0.3            # bull: chase return
    if r_m < down:
        return 0.3, 0.7            # bear: emphasise risk control
    return 0.5, 0.5                # range: balanced


@dataclass
class RewardConfig:
    kind: str = "breathing"        # "breathing" | "static"
    eta: float = ETA
    mu: float = MU
    up: float = 0.02
    down: float = -0.02


def compute_reward(
    *,
    asset_prev: float,
    asset_now: float,
    trade_units: float,
    price: float,
    drawdown: float,
    a_vol: float,
    r_m: float,
    cfg: RewardConfig,
) -> float:
    """Combined reward, Eq. (12).

    R = w_h * (R_return + R_cost) + lambda_r * R_risk + R_penalty
    """
    r_return = (asset_now - asset_prev) / asset_prev if asset_prev else 0.0   # Eq. 5
    r_cost = -cfg.eta * abs(trade_units) * price                               # Eq. 6
    r_risk = -drawdown                                                          # Eq. 8
    r_penalty = -cfg.mu * abs(a_vol)                                           # Eq. 11

    if cfg.kind == "breathing":
        w_h, lam_r = regime_weights(r_m, cfg.up, cfg.down)
    elif cfg.kind == "static":
        w_h, lam_r = 0.5, 0.5
    else:
        raise ValueError(f"unknown reward kind: {cfg.kind!r}")

    return w_h * (r_return + r_cost) + lam_r * r_risk + r_penalty
