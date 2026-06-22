# rl_alloc — Attribution study of "Breathing rewards" (VMD-PPO)

A simplified, **honest** replication of Zhu et al. (2026), *"Breathing rewards:
Dynamic market-aware portfolio optimization"* (Data Science and Management),
built to answer one question:

> **Where does the reported performance actually come from?**

The paper reports results that are very hard to believe for daily trading on
liquid assets — e.g. gold at **578% cumulative return with 3.6% max drawdown**
(Sharpe ≈ 4.8) and ETH at **1,308% return / Sharpe ≈ 9.7**. Those numbers are
in the range where data snooping / look-ahead leakage is the most likely
explanation, not genuine edge.

## The hypothesis being tested

The framework has three parts that the paper bundles together:

1. **VMD** — variational mode decomposition of prices/indicators into frequency
   bands, used as input features.
2. **PPO** — the RL policy optimizer.
3. **"Breathing" reward** — a regime-adaptive reward that re-weights return vs.
   risk based on a 20-day momentum signal (Eq. 9–10):

   | regime | condition | (return weight, risk weight) |
   |--------|-----------|------------------------------|
   | bull   | `r_m > +2%`  | (0.7, 0.3) |
   | bear   | `r_m < −2%`  | (0.3, 0.7) |
   | range  | otherwise    | (0.5, 0.5) |

**Primary suspicion: VMD leakage.** VMD is a *global, non-causal* optimization
(Eq. 1) solved over an entire signal. Decomposing the test block "separately"
(as the paper does, believing it prevents leakage) still makes every feature row
at time `t` a function of the *whole* test window, including `t+1…T`. This is a
well-known flaw in EMD/VMD-forecasting papers and would fully explain the
implausible numbers. The paper's own ablation is consistent with this: remove
VMD and plain PPO collapses to 6.4% return / Sharpe 0.13.

## The attribution grid

We vary three factors independently on the *same* backtest engine:

| Factor    | Levels |
|-----------|--------|
| Features  | raw+technical · **batch VMD** (their way) · **causal VMD** (data ≤ t only) |
| Policy    | buy-and-hold · naive 2% regime rule (no RL) · PPO |
| Reward    | static return-only · breathing regime-adaptive |

Decisive contrasts:

- **batch VMD vs causal VMD** → isolates look-ahead leakage (the smoking gun).
- **naive rule vs PPO** (both regime-aware) → does RL add anything over the
  hardcoded switch?
- **static vs breathing reward** → the paper's actual headline claim, cleanly.
- **buy-and-hold** → the floor any "edge" must clear to matter.

## Status

Scaffold stage. Pipeline runs end-to-end on synthetic data today; switch to real
data via `data.py` once Yahoo Finance hosts are allowlisted (see below).

### Network note

PyPI installs work. Yahoo Finance is currently **blocked** by the environment's
network egress policy (`query1.finance.yahoo.com`, `query2.finance.yahoo.com`).
To use real data, add those hosts to the environment's egress allowlist, then
`data.load(..., source="yfinance")`. Until then, `source="synthetic"` works.

## Layout

```
src/rl_alloc/
  data.py        # pluggable loaders: yfinance | synthetic | csv
  indicators.py  # technical indicators (paper Table 2)
  vmd.py         # self-contained VMD, batch + causal/rolling modes
  env.py         # gym trading environment (continuous position in [-1,1])
  reward.py      # static and breathing regime-adaptive rewards
  baselines.py   # buy-and-hold, naive regime rule
  metrics.py     # CR, AR, MDD, Vol, Sharpe, Sortino, Calmar
experiments/
  grid.py        # the 3x3x2 attribution grid (driver)
tests/
  test_smoke.py
```

## Reference

Zhu, Q., Xie, B., Li, Y., Zhao, J. (2026). Breathing rewards: Dynamic
market-aware portfolio optimization. *Data Science and Management.*
https://doi.org/10.1016/j.dsm.2026.01.003
