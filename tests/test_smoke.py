"""Smoke tests: the pipeline runs end-to-end on synthetic data without RL deps."""

import numpy as np

from src.rl_alloc import baselines, data, indicators, metrics, vmd


def test_synthetic_data_shape():
    df = data.load("GC", source="synthetic", n=400, seed=1)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 400


def test_indicators_causal_and_clean():
    df = data.load("GC", source="synthetic", n=400, seed=1)
    out = indicators.add_indicators(df)
    assert not out[indicators.FEATURE_COLUMNS].isna().any().any()
    assert len(out) < len(df)  # warm-up rows dropped


def test_vmd_reconstructs_signal():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 256)
    sig = np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.05 * rng.standard_normal(256)
    modes = vmd.vmd_batch(sig, K=4)
    assert modes.shape == (4, 256)
    # modes should approximately sum back to the signal
    recon_err = np.mean((modes.sum(axis=0) - sig) ** 2) / np.var(sig)
    assert recon_err < 0.5


def test_causal_vmd_is_causal():
    """Causal VMD feature at t must not change when the future is altered."""
    rng = np.random.default_rng(0)
    sig = np.cumsum(rng.standard_normal(300)) + 100
    a = vmd.vmd_rolling(sig.copy(), K=3, window=120, step=10)
    sig2 = sig.copy()
    sig2[200:] += 50  # change only the future
    b = vmd.vmd_rolling(sig2, K=3, window=120, step=10)
    # values at t=150 (well before the change, and within one window) match
    assert np.allclose(a[:, 150], b[:, 150], atol=1e-6)


def test_baselines_and_metrics():
    df = data.load("GC", source="synthetic", n=600, seed=2)
    prices = df["close"].to_numpy(dtype=float)
    for curve in (baselines.buy_and_hold(prices), baselines.naive_regime(prices)):
        m = metrics.from_asset_curve(curve)
        assert set(m) == {"CR", "AR", "MDD", "Vol", "ShR", "SoR", "CaR"}
        assert np.isfinite(list(m.values())).all()
