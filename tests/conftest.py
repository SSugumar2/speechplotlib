import numpy as np
import pandas as pd
import pytest

import speechplotlib as spl
from speechplotlib.result import reset_hints


@pytest.fixture(autouse=True)
def quiet():
    """No printing, default settings and an empty session for every test."""
    spl.config.reset()
    spl.config.autoprint = False
    spl.config.hints = False
    spl.session.clear()
    reset_hints()
    yield
    spl.config.reset()


@pytest.fixture
def rng():
    return np.random.default_rng(20261205)


@pytest.fixture
def shapes(rng):
    """Synthetic data with known shape. Parameters and seed are fixed so anyone can regenerate it."""
    n = 2000
    return {
        "normal": rng.normal(50, 10, n),
        "lognormal": rng.lognormal(3, 0.8, n),
        "left": 100 - rng.lognormal(3, 0.8, n),
        "bimodal": np.concatenate([rng.normal(20, 3, n // 2), rng.normal(60, 3, n // 2)]),
        "exponential": rng.exponential(5, n),
        "uniform": rng.uniform(0, 1, n),
        "student_t3": rng.standard_t(3, n),
    }
