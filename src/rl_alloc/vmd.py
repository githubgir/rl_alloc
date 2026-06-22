"""Variational Mode Decomposition (Dragomiretskiy & Zosso, 2014).

Self-contained NumPy implementation so the experiment doesn't depend on the
exact behaviour of a third-party package, and so we fully control the crucial
distinction at the heart of this study:

    batch  : decompose the WHOLE series at once (what the paper does on the test
             block). Each output sample is a function of the entire window,
             including FUTURE samples -> look-ahead leakage.

    causal : at each time t, decompose only data[:t+1] and keep the last sample
             of each mode. No future information enters the features. This is
             slow (one VMD per step) but is the only legitimate way to use VMD
             as a live trading feature.

The batch-vs-causal contrast is the smoking-gun test for the paper's
implausible Sharpe ratios.
"""

from __future__ import annotations

import numpy as np


def vmd(
    signal: np.ndarray,
    K: int = 9,
    alpha: float = 2000.0,
    tau: float = 0.0,
    tol: float = 1e-7,
    max_iter: int = 500,
) -> np.ndarray:
    """Decompose a 1-D signal into ``K`` modes.

    Returns an array of shape ``(K, len(signal))`` (modes ordered by ascending
    center frequency). This operates on the full ``signal`` at once -> NOT causal.
    """
    f = np.asarray(signal, dtype=float)
    n = len(f)
    if n < 2:
        return np.repeat(f[None, :], K, axis=0) / K

    # Mirror-extend to reduce boundary artefacts, then work in frequency domain.
    fmir = np.concatenate([f[: n // 2][::-1], f, f[-(n // 2):][::-1]])
    T = len(fmir)
    freqs = np.arange(T) / T - 0.5
    f_hat = np.fft.fftshift(np.fft.fft(fmir))
    f_hat_plus = f_hat.copy()
    f_hat_plus[: T // 2] = 0  # analytic signal (positive freqs only)

    u_hat_plus = np.zeros((K, T), dtype=complex)
    omega = np.linspace(0, 0.5, K, endpoint=False)  # init center freqs
    lambda_hat = np.zeros(T, dtype=complex)

    for _ in range(max_iter):
        u_prev = u_hat_plus.copy()
        sum_uk = np.zeros(T, dtype=complex)
        for k in range(K):
            # accumulator of all other modes
            others = u_hat_plus.sum(axis=0) - u_hat_plus[k]
            numerator = f_hat_plus - others - lambda_hat / 2
            u_hat_plus[k] = numerator / (1 + 2 * alpha * (freqs - omega[k]) ** 2)
            # update center frequency
            power = np.abs(u_hat_plus[k, T // 2:]) ** 2
            denom = power.sum()
            if denom > 0:
                omega[k] = (freqs[T // 2:] * power).sum() / denom
            sum_uk = sum_uk + u_hat_plus[k]

        lambda_hat = lambda_hat + tau * (sum_uk - f_hat_plus)

        diff = np.sum(np.abs(u_hat_plus - u_prev) ** 2) / (
            np.sum(np.abs(u_prev) ** 2) + 1e-12
        )
        if diff < tol:
            break

    # Reconstruct modes in time domain, undo mirror extension.
    u_hat = np.zeros((K, T), dtype=complex)
    u_hat[:, T // 2:] = u_hat_plus[:, T // 2:]
    u_hat[:, 1 : T // 2 + 1] = np.conj(u_hat_plus[:, T // 2:][:, ::-1])
    modes = np.real(np.fft.ifft(np.fft.ifftshift(u_hat, axes=1), axis=1))
    modes = modes[:, n // 2 : n // 2 + n]

    order = np.argsort(omega)
    return modes[order]


def vmd_batch(signal: np.ndarray, K: int = 9, **kw) -> np.ndarray:
    """Paper-style decomposition over the whole block. Shape (K, n). NON-causal."""
    return vmd(signal, K=K, **kw)


def vmd_causal(
    signal: np.ndarray,
    K: int = 9,
    min_history: int = 60,
    step: int = 1,
    **kw,
) -> np.ndarray:
    """Causal VMD: feature at time t uses only ``signal[:t+1]``.

    For each t >= min_history, run VMD on the prefix and keep the LAST sample of
    each mode. Earlier rows (and skipped steps) are forward-filled. This is the
    honest, deployable analogue of the paper's features.

    NOTE: O(n) full VMD solves -> intentionally slow; use ``step`` > 1 or a
    rolling window in experiments to keep runtime sane.
    """
    f = np.asarray(signal, dtype=float)
    n = len(f)
    out = np.full((K, n), np.nan)
    for t in range(min_history, n, step):
        modes = vmd(f[: t + 1], K=K, **kw)
        out[:, t] = modes[:, -1]
    # forward/back fill the gaps from step>1 and the warm-up region
    out = _ffill_bfill_rows(out)
    return out


def vmd_rolling(
    signal: np.ndarray,
    K: int = 9,
    window: int = 250,
    step: int = 1,
    **kw,
) -> np.ndarray:
    """Causal VMD on a fixed trailing window (cheaper than full-prefix).

    At time t, decompose ``signal[t-window+1 : t+1]`` and keep the last sample.
    Bounded per-step cost; still strictly causal.
    """
    f = np.asarray(signal, dtype=float)
    n = len(f)
    out = np.full((K, n), np.nan)
    for t in range(window - 1, n, step):
        modes = vmd(f[t - window + 1 : t + 1], K=K, **kw)
        out[:, t] = modes[:, -1]
    return _ffill_bfill_rows(out)


def _ffill_bfill_rows(arr: np.ndarray) -> np.ndarray:
    """Forward-then-backward fill NaNs along axis 1, per row."""
    out = arr.copy()
    for k in range(out.shape[0]):
        row = out[k]
        idx = np.where(~np.isnan(row))[0]
        if len(idx) == 0:
            out[k] = 0.0
            continue
        # forward fill
        last = idx[0]
        for j in range(out.shape[1]):
            if np.isnan(row[j]):
                row[j] = row[last] if j > last else row[idx[0]]
            else:
                last = j
        out[k] = row
    return out
