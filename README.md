# panel-econometrics

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

Panel-data (longitudinal) estimators implemented **from scratch** in NumPy +
SciPy — no `linearmodels`, no `statsmodels`. Covers the standard toolkit an
empirical economist reaches for: fixed / random effects, the Hausman spec
test, Fama-MacBeth, and cluster-robust inference.

```
                 panel-econometrics
        ┌──────────┬──────────┬──────────┬──────────────┐
        │   FE     │   RE     │ Hausman  │ Fama-MacBeth │  + cluster-SE
        │ (within) │  (GLS)   │  test    │  (2-step)    │
        └──────────┴──────────┴──────────┴──────────────┘
          controls     efficient    which      cross-section
          unobserved   if effects    one to     risk-premium
          entity EF    exogenous     use?       averaging
```

## Estimators

| Function | Method | Use when |
|----------|--------|----------|
| `ols` | pooled OLS | no unobserved heterogeneity |
| `fixed_effects` | within transform | entity EF correlated with X |
| `random_effects` | FGLS quasi-demean | entity EF **un**correlated with X |
| `hausman_test` | χ² test | choose FE vs RE |
| `fama_macbeth` | 2-step cross-section | asset-pricing risk premia |
| `cluster_robust_se` | CR0 "meat" | arbitrary intra-cluster correlation |

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from panel_econometrics import fixed_effects, random_effects, hausman_test
from panel_econometrics import fama_macbeth, cluster_robust_se

fe = fixed_effects(y, X, entity)
re = random_effects(y, X, entity)
h  = hausman_test(fe, re)        # h["reject_re_for_fe"] -> True => use FE

fm = fama_macbeth(y, X, time)    # fm["beta"], fm["se"], fm["t_stat"]
cr = cluster_robust_se(y, X, cluster_id)
```

## Verified identities (in `tests/`)

- FE on `y = 1.5·x + α_i + ε` recovers slope ≈ 1.5 (entity effect removed)
- OLS on clean data recovers the true slope; cluster-SE == OLS-SE with 1 obs/cluster
- Hausman **rejects** RE when entity effect correlates with X (use FE)
- Hausman **keeps** RE when effects are exogenous (no correlation)
- Fama-MacBeth recovers a constant 0.7 risk premium across periods

## Project layout

```
panel-econometrics/
├── panel_econometrics/
│   ├── __init__.py
│   ├── models.py   # ols, fixed_effects, random_effects
│   ├── tests.py    # hausman_test
│   ├── fm.py       # fama_macbeth
│   └── se.py       # cluster_robust_se
├── tests/test_panel.py
├── conftest.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## License

MIT © wzx11223344
