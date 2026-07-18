"""Fama-MacBeth two-step cross-sectional regression."""

from __future__ import annotations

import numpy as np


def fama_macbeth(y: np.ndarray, X: np.ndarray, time: np.ndarray) -> dict:
    """Fama-MacBeth procedure.

    Step 1: run a cross-sectional OLS of y on X **in each time period** t.
    Step 2: average the per-period coefficient vectors; the standard error of
    the mean (across t) gives the inference.

    Robust to cross-sectional correlation of residuals within a period.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    time = np.asarray(time)
    periods = np.unique(time)

    betas: list[np.ndarray] = []
    for t in periods:
        mask = time == t
        yt = y[mask]
        Xt = np.hstack([np.ones((mask.sum(), 1)), X[mask]])
        # handle singular Xt via pinv
        b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
        betas.append(b)

    betas = np.array(betas)            # (T, k+1)
    mean_beta = betas.mean(axis=0)
    se_beta = betas.std(axis=0, ddof=1) / np.sqrt(len(periods))
    tstat = mean_beta / se_beta

    return {
        "beta": mean_beta,
        "se": se_beta,
        "t_stat": tstat,
        "n_periods": int(len(periods)),
        "per_period_betas": betas,
    }
