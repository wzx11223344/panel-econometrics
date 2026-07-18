"""Cluster-robust (and heteroskedasticity-robust) standard errors."""

from __future__ import annotations

import numpy as np


def cluster_robust_se(y: np.ndarray, X: np.ndarray, cluster: np.ndarray) -> dict:
    """Compute OLS coefficients with cluster-robust (CR0) standard errors.

    Clusters residuals by ``cluster`` id, allowing arbitrary intra-cluster
    correlation. Uses the standard Liang-Zeger "meat" estimator.
    """
    y = np.asarray(y, dtype=float)
    Xd = np.hstack([np.ones((X.shape[0], 1)), np.asarray(X, dtype=float)])
    n, k = Xd.shape
    beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)
    resid = y - Xd @ beta

    bread = np.linalg.inv(Xd.T @ Xd)
    # meat: sum over clusters of (X_c' e_c)(e_c' X_c)
    clusters = np.unique(cluster)
    meat = np.zeros((k, k))
    for c in clusters:
        mask = cluster == c
        Xc = Xd[mask]
        ec = resid[mask]
        g = Xc.T @ ec
        meat += np.outer(g, g)
    vcov = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    # cluster-adjusted dof
    n_clust = len(clusters)
    dof_correction = (n_clust / (n_clust - 1)) * ((n - 1) / (n - k))
    se = se * np.sqrt(dof_correction)

    return {"beta": beta, "se": se, "n_clusters": int(n_clust), "resid": resid}
