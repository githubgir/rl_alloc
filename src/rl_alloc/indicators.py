"""Technical indicators from the paper's Table 2.

All indicators are strictly causal (computed from data up to and including the
current row only), so the indicator block itself introduces no look-ahead. This
is deliberate: we want VMD to be the *only* potential source of leakage in the
feature pipeline, so the batch-vs-causal VMD contrast is clean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append the Table 2 indicators. Returns a new frame (rows with NaN dropped)."""
    out = df.copy()
    c = out["close"]

    out["change_rate"] = c.pct_change()
    out["ma20"] = c.rolling(20).mean()
    out["ma50"] = c.rolling(50).mean()
    out["ema12"] = _ema(c, 12)
    out["ema26"] = _ema(c, 26)
    out["macd"] = out["ema12"] - out["ema26"]
    out["signal_line"] = _ema(out["macd"], 9)
    out["rsi14"] = _rsi(c, 14)
    std20 = c.rolling(20).std()
    out["bb_upper"] = out["ma20"] + 2 * std20
    out["bb_lower"] = out["ma20"] - 2 * std20
    out["vma10"] = out["volume"].rolling(10).mean()
    out["atr14"] = _atr(out, 14)

    return out.dropna()


# Feature columns used as RL state (excludes raw price levels which are
# non-stationary; the paper feeds normalized features, see env.normalize).
FEATURE_COLUMNS = [
    "change_rate", "ma20", "ma50", "ema12", "ema26", "macd",
    "signal_line", "rsi14", "bb_upper", "bb_lower", "vma10", "atr14",
]
