"""Hausman test: FE vs RE specification choice."""

from __future__ import annotations

import numpy as np
from scipy import stats


def hausman_test(fe: dict, re: dict) -> dict:
    """Hausman (1978) test of FE against RE.

    H0: RE is consistent (uncorrelated effects) ⇒ prefer the efficient RE.
    H1: effects correlated with regressors ⇒ prefer FE.

    Uses ``b_FE − b_RE`` with variance ``Var(b_RE) − Var(b_FE)``.
    """
    b_fe = np.asarray(fe["beta"][1:])        # drop intercept (FE has none)
    b_re = np.asarray(re["beta"][1:])
    v_fe = np.diag(np.asarray(fe["se"][1:]) ** 2)
    v_re = np.diag(np.asarray(re["se"][1:]) ** 2)

    d = b_fe - b_re
    # guard against non-positive-definite (numerical) differences
    var_diff = v_re - v_fe
    var_diff = (var_diff + var_diff.T) / 2
    try:
        stat = float(d @ np.linalg.solve(var_diff, d))
    except np.linalg.LinAlgError:
        # fall back to element-wise statistic
        se = np.sqrt(np.maximum(np.diag(v_re - v_fe), 1e-12))
        stat = float(np.sum((d / se) ** 2))
    k = len(d)
    p = float(1.0 - stats.chi2.cdf(stat, k))
    return {"statistic": stat, "df": k, "p_value": p, "reject_re_for_fe": p < 0.05}
