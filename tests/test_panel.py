import numpy as np

from panel_econometrics.models import ols, fixed_effects, random_effects
from panel_econometrics.tests import hausman_test
from panel_econometrics.fm import fama_macbeth
from panel_econometrics.se import cluster_robust_se


def _make_panel(n_ent=50, t=5, seed=0):
    rng = np.random.default_rng(seed)
    entity = np.repeat(np.arange(n_ent), t)
    time = np.tile(np.arange(t), n_ent)
    # entity fixed effect
    alpha = rng.normal(0, 1, n_ent)
    a = alpha[entity]
    x = rng.normal(0, 1, n_ent * t)
    # y = 1.5 x + a + noise  -> FE should recover 1.5
    y = 1.5 * x + a + rng.normal(0, 0.3, n_ent * t)
    return y, x.reshape(-1, 1), entity, time


def test_ols_recovers_coef_no_effect():
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(0, 1, (n, 1))
    y = 2.0 * x.ravel() + rng.normal(0, 0.5, n)
    r = ols(y, x)
    assert abs(r["beta"][1] - 2.0) < 0.2


def test_fixed_effects_recovers_slope_with_entity_effect():
    y, x, entity, _ = _make_panel()
    r = fixed_effects(y, x, entity)
    assert abs(r["beta"][1] - 1.5) < 0.1
    assert r["n_entities"] == 50


def test_random_effects_runs():
    y, x, entity, _ = _make_panel()
    r = random_effects(y, x, entity)
    assert 0.0 <= r["theta"] <= 1.0
    assert abs(r["beta"][1] - 1.5) < 0.3


def test_hausman_favors_fe_when_correlated():
    # Build data where entity effect correlates with X -> FE preferred
    rng = np.random.default_rng(5)
    n_ent, t = 40, 5
    entity = np.repeat(np.arange(n_ent), t)
    time = np.tile(np.arange(t), n_ent)
    alpha = rng.normal(0, 2, n_ent)
    a = alpha[entity]
    # X correlated with alpha (entity mean of X ~ alpha)
    x_base = rng.normal(0, 1, n_ent * t)
    x = x_base + 0.8 * a
    y = 1.2 * x + a + rng.normal(0, 0.3, n_ent * t)
    fe = fixed_effects(y, x.reshape(-1, 1), entity)
    re = random_effects(y, x.reshape(-1, 1), entity)
    h = hausman_test(fe, re)
    assert h["reject_re_for_fe"] is True


def test_hausman_keeps_re_when_clean():
    # No entity effect correlated with X -> RE is fine (don't reject)
    rng = np.random.default_rng(7)
    n_ent, t = 60, 5
    entity = np.repeat(np.arange(n_ent), t)
    time = np.tile(np.arange(t), n_ent)
    x = rng.normal(0, 1, n_ent * t)
    y = 1.0 * x + rng.normal(0, 0.4, n_ent * t)  # no entity fixed effect
    fe = fixed_effects(y, x.reshape(-1, 1), entity)
    re = random_effects(y, x.reshape(-1, 1), entity)
    h = hausman_test(fe, re)
    # With no correlation, FE and RE estimates should be close -> not rejected
    assert h["reject_re_for_fe"] is False


def test_fama_macbeth_recovers_coef():
    rng = np.random.default_rng(9)
    n_ent, t = 50, 8
    entity = np.repeat(np.arange(n_ent), t)
    time = np.tile(np.arange(t), n_ent)
    x = rng.normal(0, 1, n_ent * t)
    # constant risk premium 0.7 per period
    y = 0.7 * x + rng.normal(0, 0.5, n_ent * t)
    r = fama_macbeth(y, x.reshape(-1, 1), time)
    assert abs(r["beta"][1] - 0.7) < 0.25
    assert r["n_periods"] == t


def test_cluster_robust_se_matches_ols_when_no_clusters():
    rng = np.random.default_rng(11)
    n = 300
    x = rng.normal(0, 1, (n, 1))
    y = 1.3 * x.ravel() + rng.normal(0, 0.5, n)
    cluster = np.arange(n)  # each obs its own cluster
    r = cluster_robust_se(y, x, cluster)
    o = ols(y, x)
    assert abs(r["beta"][1] - o["beta"][1]) < 1e-6
