"""Pooled OLS, fixed-effects (within) and random-effects (GLS) estimators."""

from __future__ import annotations

import numpy as np


def _add_intercept(X: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((X.shape[0], 1)), X])


def ols(y: np.ndarray, X: np.ndarray) -> dict:
    """Pooled OLS with plain (homoskedastic) standard errors."""
    y = np.asarray(y, dtype=float)
    Xd = _add_intercept(np.asarray(X, dtype=float))
    beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)
    resid = y - Xd @ beta
    n, k = Xd.shape
    sigma2 = (resid @ resid) / (n - k)
    vcov = sigma2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(vcov))
    return {"beta": beta, "se": se, "resid": resid, "n": n, "k": k}


def fixed_effects(y: np.ndarray, X: np.ndarray, entity: np.ndarray) -> dict:
    """Within-transformation (entity-demeaned) fixed-effects estimator.

    Removes time-invariant unobserved heterogeneity correlated with X.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    groups = np.asarray(entity)
    uniq, inv = np.unique(groups, return_inverse=True)

    yd = y.copy()
    Xd = X.copy()
    for g in np.unique(inv):
        mask = inv == g
        yd[mask] = y[mask] - y[mask].mean()
        Xd[mask] = X[mask] - X[mask].mean(axis=0)

    res = ols(yd, Xd)
    return {
        "beta": res["beta"],
        "se": res["se"],
        "resid": res["resid"],
        "n": res["n"],
        "k": X.shape[1],
        "n_entities": int(len(uniq)),
    }


def random_effects(y: np.ndarray, X: np.ndarray, entity: np.ndarray) -> dict:
    """Random-effects (FGLS) estimator.

    Estimates the variance ratio via a between/within decomposition, then
    applies the quasi-demeaning transform.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    groups = np.asarray(entity)
    uniq, inv = np.unique(groups, return_inverse=True)
    n = len(y)

    ols_pool = ols(y, X)
    resid = ols_pool["resid"]
    sigma_e2 = (resid @ resid) / (n - X.shape[1] - 1)

    grand = y.mean()
    Xg = np.array([X[inv == g].mean(0) for g in np.unique(inv)])
    yg = np.array([y[inv == g].mean() for g in np.unique(inv)])
    Xb = _add_intercept(Xg)
    beta_b = np.linalg.solve(Xb.T @ Xb, Xb.T @ yg)
    resid_b = yg - Xb @ beta_b
    sigma_u2 = max(float(np.var(resid_b, ddof=Xg.shape[1] + 1)), 1e-8)

    theta = 1.0 - np.sqrt(sigma_e2) / np.sqrt(sigma_e2 + sigma_u2)
    yq = y.copy()
    Xq = X.copy()
    for g in np.unique(inv):
        mask = inv == g
        yq[mask] = y[mask] - theta * y[mask].mean()
        Xq[mask] = X[mask] - theta * X[mask].mean(axis=0)

    res = ols(yq, Xq)
    return {
        "beta": res["beta"],
        "se": res["se"],
        "theta": float(theta),
        "sigma_u2": float(sigma_u2),
        "sigma_e2": float(sigma_e2),
        "n": n,
        "k": X.shape[1],
    }
