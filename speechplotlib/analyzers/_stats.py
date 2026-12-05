"""Shared statistics for one numeric variable. Numbers only, no words."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal, stats

from ..config import config


def _f(x) -> float:
    return float(x) if x is not None else float("nan")


def summary(x: np.ndarray) -> dict:
    """Centre, spread, shape and Tukey fences of a finite 1-D array."""
    t = config.thresholds
    n = len(x)
    out: dict = {"n": n}
    if n == 0:
        nan = float("nan")
        out.update(dict.fromkeys(
            ["mean", "median", "std", "min", "max", "q1", "q3", "iqr", "p5", "p95",
             "skewness", "kurtosis", "lower_fence", "upper_fence", "whisker_low", "whisker_high"], nan))
        out.update(n_outliers=0, n_low_outliers=0, n_high_outliers=0, n_extreme=0, constant=False)
        return out
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    p5, p95 = np.percentile(x, [5, 95])
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    constant = bool(np.all(x == x[0]))
    iqr = q3 - q1
    k = t["outlier_iqr"]
    ke = t["extreme_iqr"]
    lo, hi = q1 - k * iqr, q3 + k * iqr
    low = x < lo
    high = x > hi
    extreme = (x < q1 - ke * iqr) | (x > q3 + ke * iqr)
    inside = x[(x >= lo) & (x <= hi)]
    skew = float(stats.skew(x, bias=False)) if n > 2 and not constant else float("nan")
    kurt = float(stats.kurtosis(x, fisher=True, bias=False)) if n > 3 and not constant else float("nan")
    out.update(
        mean=float(np.mean(x)),
        median=float(med),
        std=std,
        min=float(np.min(x)),
        max=float(np.max(x)),
        q1=float(q1),
        q3=float(q3),
        iqr=float(iqr),
        p5=float(p5),
        p95=float(p95),
        skewness=skew,
        kurtosis=kurt,
        lower_fence=float(lo),
        upper_fence=float(hi),
        whisker_low=float(inside.min()) if len(inside) else float("nan"),
        whisker_high=float(inside.max()) if len(inside) else float("nan"),
        n_outliers=int(low.sum() + high.sum()),
        n_low_outliers=int(low.sum()),
        n_high_outliers=int(high.sum()),
        n_extreme=int(extreme.sum()),
        constant=constant,
    )
    return out


def outlier_mask(x: np.ndarray, s: dict) -> np.ndarray:
    return (x < s["lower_fence"]) | (x > s["upper_fence"])


def density_peaks(x: np.ndarray) -> dict:
    """Peaks of a Gaussian KDE (Scott's rule), highest first.

    The grid runs three bandwidths past the data on each side, so a peak at the
    edge of the data, as in an exponential shape, is still found.
    """
    n = len(x)
    if n < 5 or np.all(x == x[0]):
        return {"peaks": [], "peak_heights": [], "flat": False, "flatness": float("nan"),
                "bandwidth": float("nan"), "grid": None, "density": None}
    kde = stats.gaussian_kde(x)
    bw = float(kde.factor * np.std(x, ddof=1))
    lo, hi = x.min() - 3 * bw, x.max() + 3 * bw
    grid = np.linspace(lo, hi, 1024)
    dens = kde(grid)
    q1, q3 = np.percentile(x, [25, 75])
    middle = dens[(grid >= q1) & (grid <= q3)]
    flatness = float(middle.min() / dens.max()) if len(middle) else 0.0
    prom = config.thresholds["peak_prominence"] * dens.max()
    idx, _ = signal.find_peaks(dens, prominence=prom)
    if len(idx) == 0:
        idx = np.array([int(np.argmax(dens))])
    # Flat: light tails (as a uniform shape has) and no real drop across the middle half.
    kurt = float(stats.kurtosis(x, fisher=True, bias=False))
    # Small ripples on a flat top can pass the prominence test, so they do not block this;
    # two real modes leave a deep valley inside the middle half and fail the flatness test.
    if kurt < config.thresholds["kurtosis"]["light"] and flatness >= config.thresholds["flat_ratio"]:
        return {"peaks": [], "peak_heights": [], "flat": True, "flatness": flatness,
                "bandwidth": bw, "grid": grid, "density": dens}
    order = idx[np.argsort(-dens[idx])]
    return {
        "peaks": [float(grid[i]) for i in order],
        "peak_heights": [float(dens[i] / dens.max()) for i in order],
        "flat": False,
        "flatness": flatness,
        "bandwidth": bw,
        "grid": grid,
        "density": dens,
    }


def normality(x: np.ndarray) -> dict:
    """Shapiro-Wilk up to ``shapiro_max_n`` values, D'Agostino-Pearson above."""
    n = len(x)
    if n < 3 or np.all(x == x[0]):
        return {"normality_test": None, "normality_p": float("nan")}
    if n <= config.thresholds["shapiro_max_n"]:
        p = float(stats.shapiro(x).pvalue)
        name = "Shapiro-Wilk"
    else:
        p = float(stats.normaltest(x).pvalue)
        name = "D'Agostino-Pearson"
    return {"normality_test": name, "normality_p": p}


def qq_tails(x: np.ndarray) -> dict:
    """Probability plot against the normal, with the mean gap in each tail in SD units."""
    n = len(x)
    if n < 3 or np.all(x == x[0]):
        nan = float("nan")
        return {"qq_r": nan, "qq_slope": nan, "qq_intercept": nan, "low_tail_gap": nan, "high_tail_gap": nan}
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
    resid = osr - (slope * osm + intercept)
    sd = float(np.std(x, ddof=1))
    k = max(1, math.ceil(config.thresholds["qq_tail_share"] * n))
    return {
        "qq_r": float(r),
        "qq_slope": float(slope),
        "qq_intercept": float(intercept),
        "low_tail_gap": float(np.mean(resid[:k]) / sd),
        "high_tail_gap": float(np.mean(resid[-k:]) / sd),
        "_osm": osm,
        "_osr": osr,
    }


def transform_skew(x: np.ndarray, skew: float) -> tuple[str, float] | None:
    """The skewness after the usual fixing transform, when it helps."""
    if math.isnan(skew) or len(x) < 3:
        return None
    try:
        if skew > 0 and x.min() > 0:
            name, y = "a log transform", np.log(x)
        elif skew > 0 and x.min() >= 0:
            name, y = "a log1p transform, log of 1 plus the value,", np.log1p(x)
        else:
            name, y = "a Yeo-Johnson power transform", stats.yeojohnson(x)[0]
        new = float(stats.skew(y, bias=False))
    except Exception:
        return None
    if math.isnan(new) or abs(new) >= abs(skew):
        return None
    return name, new
