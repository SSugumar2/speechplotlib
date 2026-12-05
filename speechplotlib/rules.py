"""Turn statistics into labels using the bands in ``config.thresholds``.

Every function returns a short label that templates turn into words. No
function here builds sentences, so the bands can be tested on their own.
"""

from __future__ import annotations

import math

from .config import config


def _t():
    return config.thresholds


def skew_band(skew: float) -> str:
    """``"symmetric"``, ``"moderate"`` or ``"high"``; ``"undefined"`` when not computable."""
    if skew is None or math.isnan(skew):
        return "undefined"
    a = abs(skew)
    t = _t()["skewness"]
    if a >= t["high"]:
        return "high"
    if a >= t["moderate"]:
        return "moderate"
    return "symmetric"


def skew_words(skew: float) -> str:
    """``"highly right-skewed"``, ``"moderately left-skewed"`` or ``"roughly symmetric"``."""
    band = skew_band(skew)
    if band == "undefined":
        return "shape undefined"
    if band == "symmetric":
        return "roughly symmetric"
    side = "right" if skew > 0 else "left"
    lead = "highly" if band == "high" else "moderately"
    return f"{lead} {side}-skewed"


def kurtosis_band(kurt: float) -> str:
    """``"light"``, ``"normal"``, ``"heavy"`` or ``"very heavy"`` tails."""
    if kurt is None or math.isnan(kurt):
        return "undefined"
    t = _t()["kurtosis"]
    if kurt > t["very_heavy"]:
        return "very heavy"
    if kurt > t["heavy"]:
        return "heavy"
    if kurt < t["light"]:
        return "light"
    return "normal"


def kurtosis_words(kurt: float) -> str:
    band = kurtosis_band(kurt)
    return {
        "very heavy": "very heavy tails",
        "heavy": "heavy tails",
        "light": "light tails",
        "normal": "tails close to normal",
        "undefined": "tails undefined",
    }[band]


def correlation_band(r: float) -> str:
    if r is None or math.isnan(r):
        return "undefined"
    a = abs(r)
    for lower, label in _t()["correlation"]:
        if a >= lower:
            return label
    return _t()["correlation"][-1][1]


def missing_band(share: float) -> str:
    """``"none"``, ``"low"``, ``"moderate"`` or ``"high"`` share of missing values."""
    t = _t()["missing"]
    if share <= 0:
        return "none"
    if share < t["low"]:
        return "low"
    if share <= t["high"]:
        return "moderate"
    return "high"


def modality(n_peaks: int) -> str:
    if n_peaks <= 0:
        return "no clear peak"
    if n_peaks == 1:
        return "unimodal"
    if n_peaks == 2:
        return "bimodal"
    return "multimodal"


def normal_verdict(p: float) -> str:
    if p is None or math.isnan(p):
        return "undefined"
    return "departs from normal" if p < _t()["normality_alpha"] else "consistent with normal"


def r2_band(r2: float) -> str:
    """``"weak"``, ``"moderate"`` or ``"strong"`` fit."""
    if r2 is None or math.isnan(r2):
        return "undefined"
    t = _t()["r2"]
    if r2 >= t["strong"]:
        return "strong"
    if r2 >= t["moderate"]:
        return "moderate"
    return "weak"


def auc_band(auc: float) -> str:
    if auc is None or math.isnan(auc):
        return "undefined"
    for lower, label in _t()["auc"]:
        if auc >= lower:
            return label
    return _t()["auc"][-1][1]


def direction(r: float) -> str:
    if r is None or math.isnan(r) or r == 0:
        return "no"
    return "positive" if r > 0 else "negative"


def balance_band(min_share: float) -> str:
    t = _t()
    if min_share < t["severe_imbalance"]:
        return "severely imbalanced"
    if min_share < t["imbalance"]:
        return "imbalanced"
    return "balanced"
