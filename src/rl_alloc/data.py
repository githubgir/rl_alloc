"""Pluggable OHLCV data loaders.

All loaders return a tidy DataFrame indexed by date with columns:
    open, high, low, close, volume

Sources
-------
- "yfinance"  : real market data (needs Yahoo hosts allowlisted in egress).
- "synthetic" : regime-switching geometric Brownian motion with known ground
                truth. Lets us validate the leakage experiment without network.
- "csv"       : a user-supplied CSV (e.g. Wind export).

The paper's assets (Wind codes) map to Yahoo tickers where possible:
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Paper asset -> Yahoo ticker (best-effort; Wind data is not public).
YF_TICKERS = {
    "GC": "GC=F",        # gold futures
    "CL": "CL=F",        # crude oil futures
    "ZS": "ZS=F",        # soybean futures
    "BTC": "BTC-USD",    # bitcoin
    "ETH": "ETH-USD",    # ethereum
    "SPX": "^GSPC",      # S&P 500
    "VNQ": "VNQ",        # real estate ETF
    "000001.sh": "000001.SS",  # Shanghai Composite
}

COLUMNS = ["open", "high", "low", "close", "volume"]


def load(
    asset: str,
    start: str | None = None,
    end: str | None = None,
    source: str = "synthetic",
    **kwargs,
) -> pd.DataFrame:
    """Load OHLCV data for ``asset`` from the chosen ``source``."""
    if source == "yfinance":
        return _load_yfinance(asset, start, end, **kwargs)
    if source == "synthetic":
        return _load_synthetic(start, end, **kwargs)
    if source == "csv":
        return _load_csv(**kwargs)
    raise ValueError(f"unknown source: {source!r}")


def _load_yfinance(asset, start, end, **kwargs) -> pd.DataFrame:
    import yfinance as yf

    ticker = YF_TICKERS.get(asset, asset)
    raw = yf.download(
        ticker, start=start, end=end, progress=False, auto_adjust=True, **kwargs
    )
    if raw.empty:
        raise RuntimeError(
            f"No data for {ticker!r}. If you see a 403/allowlist error, add "
            "query1.finance.yahoo.com and query2.finance.yahoo.com to the "
            "environment network egress allowlist."
        )
    # yfinance may return a MultiIndex column frame for a single ticker.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    return df


def _load_csv(path: str, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=True, index_col=0, **kwargs)
    df.columns = [c.lower() for c in df.columns]
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    return df[COLUMNS]


def _load_synthetic(
    start: str | None = None,
    end: str | None = None,
    n: int = 1500,
    seed: int = 0,
    regime_len: int = 120,
    **_,
) -> pd.DataFrame:
    """Regime-switching GBM with bull/bear/range blocks.

    Annualised drifts cycle through +40% / -30% / ~0% so the breathing-reward
    regime logic and the leakage tests have a real signal to chew on. The
    underlying drift schedule is the "ground truth" a causal model must not see.
    """
    rng = np.random.default_rng(seed)
    drifts = np.array([0.40, -0.30, 0.0]) / 252.0  # daily
    vol = 0.012  # daily vol

    log_ret = np.empty(n)
    for i in range(n):
        regime = (i // regime_len) % len(drifts)
        log_ret[i] = rng.normal(drifts[regime], vol)

    close = 1500.0 * np.exp(np.cumsum(log_ret))
    # Build plausible OHLCV around the close path.
    intraday = np.abs(rng.normal(0, vol, n)) * close
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + intraday
    low = np.minimum(open_, close) - intraday
    volume = rng.lognormal(mean=11.5, sigma=0.4, size=n).round()

    idx = pd.bdate_range(start or "2018-01-01", periods=n, name="date")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    if end is not None:
        df = df.loc[:end]
    return df


def train_test_split(df: pd.DataFrame, train_frac: float = 0.70):
    """Chronological split, matching the paper's 70/30 scheme."""
    k = int(len(df) * train_frac)
    return df.iloc[:k].copy(), df.iloc[k:].copy()
