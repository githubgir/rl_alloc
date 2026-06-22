"""Attribution grid driver: Features x Policy x Reward.

Run:
    python -m experiments.grid --asset GC --source synthetic

This scaffold wires up the data -> indicators -> VMD -> env pipeline and runs
the non-RL baselines end-to-end. PPO training is gated behind stable-baselines3
availability (install via requirements.txt). The decisive contrasts to read off
the output table:

  * batch VMD vs causal VMD  -> look-ahead leakage
  * naive_regime vs PPO      -> does RL add value over the hardcoded switch?
  * static vs breathing      -> the paper's headline claim
  * buy_and_hold             -> the floor
"""

from __future__ import annotations

import argparse

import numpy as np

from src.rl_alloc import baselines, data, indicators, metrics, vmd
from src.rl_alloc.env import TradingEnv
from src.rl_alloc.indicators import FEATURE_COLUMNS
from src.rl_alloc.reward import RewardConfig


def build_features(df, mode: str, K: int = 9, causal_step: int = 5):
    """Return (prices, feature_matrix) for one of the three feature modes."""
    base = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    if mode == "raw":
        feats = base
    elif mode == "vmd_batch":
        modes = vmd.vmd_batch(close, K=K)            # (K, n) NON-causal
        feats = np.concatenate([base, modes.T], axis=1)
    elif mode == "vmd_causal":
        modes = vmd.vmd_rolling(close, K=K, window=250, step=causal_step)
        feats = np.concatenate([base, modes.T], axis=1)
    else:
        raise ValueError(f"unknown feature mode: {mode!r}")

    # simple train-set-free normalization placeholder; env handles position/cash.
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return close, feats


def run_ppo(prices, feats, reward_cfg, timesteps=50_000, seed=0):
    """Train PPO on the env and return the test asset curve. Requires sb3."""
    try:
        from stable_baselines3 import PPO
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "stable-baselines3 not installed; `pip install -r requirements.txt`"
        ) from e

    env = TradingEnv(prices, feats, reward_cfg=reward_cfg)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0)
    model.learn(total_timesteps=timesteps)

    obs, _ = env.reset()
    curve = [env.prev_asset]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        curve.append(info["asset"])
    return np.asarray(curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="GC")
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "yfinance", "csv"])
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--with-ppo", action="store_true", help="also run PPO (needs sb3)")
    args = ap.parse_args()

    df = data.load(args.asset, start=args.start, end=args.end, source=args.source)
    df = indicators.add_indicators(df)
    train_df, test_df = data.train_test_split(df)

    print(f"\nAsset={args.asset} source={args.source}  "
          f"train={len(train_df)} test={len(test_df)}\n" + "-" * 96)

    # --- non-RL baselines (on test prices) ---
    test_prices = test_df["close"].to_numpy(dtype=float)
    print(metrics.format_row("buy_and_hold",
                             metrics.from_asset_curve(baselines.buy_and_hold(test_prices))))
    print(metrics.format_row("naive_regime",
                             metrics.from_asset_curve(baselines.naive_regime(test_prices))))

    # --- PPO across the feature x reward grid ---
    if args.with_ppo:
        for fmode in ["raw", "vmd_batch", "vmd_causal"]:
            for rkind in ["static", "breathing"]:
                prices, feats = build_features(test_df, fmode)
                curve = run_ppo(prices, feats, RewardConfig(kind=rkind))
                tag = f"PPO[{fmode}/{rkind}]"
                print(metrics.format_row(tag, metrics.from_asset_curve(curve)))
    else:
        print("\n(run with --with-ppo to add the RL rows; requires stable-baselines3)")


if __name__ == "__main__":
    main()
