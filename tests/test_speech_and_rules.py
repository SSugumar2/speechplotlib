import math

import pytest

from speechplotlib import rules
from speechplotlib import speech as sp


@pytest.mark.parametrize("x, out", [
    (163245.0, "163,000"), (31.0, "31"), (0.3912, "0.391"), (-0.3912, "minus 0.391"),
    (999.6, "1,000"), (9.996, "10"), (0, "0"), (1234567.8, "1,230,000"), (0.000123456, "0.000123"),
    (float("nan"), "not available"), (float("inf"), "infinity"),
])
def test_num(x, out):
    assert sp.num(x) == out


def test_pct_and_counts():
    assert sp.pct(0.7723) == "77.2%"
    assert sp.pct(0.5) == "50%"
    assert sp.pct(0.0004) == "under 0.1%"
    assert sp.integer(53940) == "53,940"
    assert sp.plural(1, "value") == "1 value"
    assert sp.plural(3, "class", "classes") == "3 classes"


def test_lists():
    assert sp.join(["a", "b", "c"]) == "a, b and c"
    assert sp.capped(list("abcde"), where=".x") == "a, b, c, and 2 more, see .x"


def test_pvalue():
    assert sp.pvalue(0.0001) == "p below 0.001"
    assert sp.pvalue(0.0342) == "p 0.034"


def test_no_symbols_screen_readers_mangle():
    for x in [-1.5, 2e6, 0.12345]:
        text = sp.num(x)
        assert not any(ch in text for ch in "±≈≥≤–")
        assert not text.startswith("-")


@pytest.mark.parametrize("r, band", [
    (0.95, "very strong"), (0.8, "very strong"), (0.78, "strong"), (-0.65, "strong"),
    (0.5, "moderate"), (0.3, "weak"), (0.1, "very weak"), (math.nan, "undefined"),
])
def test_correlation_bands(r, band):
    assert rules.correlation_band(r) == band


@pytest.mark.parametrize("s, words", [
    (0.2, "roughly symmetric"), (0.7, "moderately right-skewed"), (-1.4, "highly left-skewed"),
])
def test_skew_words(s, words):
    assert rules.skew_words(s) == words


def test_missing_and_balance_bands():
    assert rules.missing_band(0) == "none"
    assert rules.missing_band(0.02) == "low"
    assert rules.missing_band(0.2) == "moderate"
    assert rules.missing_band(0.5) == "high"
    assert rules.balance_band(0.4) == "balanced"
    assert rules.balance_band(0.1) == "imbalanced"
    assert rules.balance_band(0.01) == "severely imbalanced"


def test_thresholds_are_configurable():
    import speechplotlib as spl
    spl.config.thresholds["skewness"]["high"] = 2.0
    assert rules.skew_words(1.5) == "moderately right-skewed"
