"""Performance metrics (paper Section 4.2): CR, AR, MDD, Vol, ShR, SoR, CaR."""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def from_asset_curve(asset: np.ndarray, rf: float = 0.0) -> dict:
    """Compute the seven evaluation metrics from an asset-value time series."""
    asset = np.asarray(asset, dtype=float)
    rets = np.diff(asset) / asset[:-1]
    n = len(rets)

    cr = asset[-1] / asset[0] - 1.0
    ar = (1 + cr) ** (TRADING_DAYS / n) - 1.0 if n > 0 else 0.0
    vol = rets.std(ddof=1) * np.sqrt(TRADING_DAYS) if n > 1 else 0.0

    running_max = np.maximum.accumulate(asset)
    mdd = np.max((running_max - asset) / running_max) if len(asset) else 0.0

    excess = rets - rf / TRADING_DAYS
    shr = excess.mean() / rets.std(ddof=1) * np.sqrt(TRADING_DAYS) if rets.std() > 0 else 0.0
    downside = rets[rets < 0]
    dstd = downside.std(ddof=1) if len(downside) > 1 else 0.0
    sor = excess.mean() / dstd * np.sqrt(TRADING_DAYS) if dstd > 0 else 0.0
    car = ar / mdd if mdd > 0 else 0.0

    return {
        "CR": cr, "AR": ar, "MDD": mdd, "Vol": vol,
        "ShR": shr, "SoR": sor, "CaR": car,
    }


def format_row(name: str, m: dict) -> str:
    return (
        f"{name:<24} CR={m['CR']:8.2%} AR={m['AR']:8.2%} MDD={m['MDD']:7.2%} "
        f"Vol={m['Vol']:7.2%} ShR={m['ShR']:6.2f} SoR={m['SoR']:6.2f} CaR={m['CaR']:6.2f}"
    )
