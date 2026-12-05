"""Global settings: description level, output behaviour and every threshold.

All bands used to turn numbers into words live in ``THRESHOLDS`` so they can be
read, tested and changed in one place::

    import speechplotlib as spl
    spl.config.level = "standard"
    spl.config.thresholds["skewness"]["high"] = 1.2
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

LEVELS = ("brief", "standard", "full")

DEFAULT_THRESHOLDS = {
    # Absolute correlation coefficient, Evans (1996) five-band scale.
    # Read top down: the first band whose lower bound is reached is used.
    "correlation": [
        (0.8, "very strong"),
        (0.6, "strong"),
        (0.4, "moderate"),
        (0.2, "weak"),
        (0.0, "very weak"),
    ],
    # Absolute sample skewness (bias-corrected, as pandas .skew()). Bulmer's convention.
    "skewness": {"moderate": 0.5, "high": 1.0},
    # Excess kurtosis (bias-corrected Fisher, as pandas .kurt()). Rule of thumb.
    "kurtosis": {"light": -1.0, "heavy": 1.0, "very_heavy": 3.0},
    # Tukey fences: multiples of the IQR beyond the quartiles.
    "outlier_iqr": 1.5,
    "extreme_iqr": 3.0,
    # Normality tests.
    "normality_alpha": 0.05,
    "shapiro_max_n": 5000,
    # A density peak counts when its prominence is at least this share of the highest peak.
    "peak_prominence": 0.10,
    # Flat: light tails (excess kurtosis below kurtosis["light"]) and, across the middle
    # half, the density stays at or above this share of its top.
    "flat_ratio": 0.70,
    # Q-Q tails: mean gap between points and line in the outer 5%, in standard deviations.
    "qq_tail_sd": 0.2,
    "qq_tail_share": 0.05,
    # Share of missing values in a column.
    "missing": {"low": 0.05, "high": 0.30},
    # Dataset overview.
    "high_cardinality": 50,
    "id_unique_ratio": 0.9,
    "near_constant_share": 0.95,
    "max_target_classes": 20,
    # Class balance: share of the smallest class.
    "imbalance": 0.20,
    "severe_imbalance": 0.05,
    # Below this many values the shape is called uncertain.
    "small_sample": 30,
    # ----- relationships -----
    # Pearson and Spearman further apart than this: say the relationship is not simply linear.
    "correlation_gap": 0.2,
    # Two predictors this correlated or more are flagged as multicollinear.
    "multicollinearity": 0.9,
    # A quadratic term that adds at least this much R-squared counts as a curve.
    "curve_r2_gain": 0.05,
    # Points whose residual is beyond this many standard deviations stand apart.
    "residual_z": 3.0,
    # Regression R-squared: below moderate is weak, at or above strong is strong. Rule of thumb.
    "r2": {"moderate": 0.3, "strong": 0.7},
    # ----- categories -----
    # The top category is dominant at this share or more.
    "dominant_share": 0.5,
    # Slices or bars below this share are grouped as small.
    "small_share": 0.02,
    # ----- trends -----
    # Autocorrelation at the seasonal lag needed to call a series seasonal.
    "seasonality_acf": 0.5,
    # Spread of the last third against the first third: at least this ratio means swings grow.
    "volatility_ratio": 1.5,
    # Robust z-score (median and MAD) beyond which a point is called unusual.
    "anomaly_z": 3.5,
    # ----- models -----
    # ROC AUC bands, Hosmer and Lemeshow. Read top down.
    "auc": [(0.9, "outstanding"), (0.8, "excellent"), (0.7, "acceptable"), (0.5, "weak"), (0.0, "worse than chance")],
    # Residual mean smaller than this share of the residual spread counts as centred on zero.
    "residual_bias": 0.1,
    # Feature importance: the features that make up this share of the total are named.
    "importance_cumulative": 0.8,
    # Features below this share of the total importance are near zero.
    "importance_near_zero": 0.01,
    # PCA: report how many components reach each of these shares of variance.
    "pca_targets": [0.8, 0.9, 0.95],
}


@dataclass
class Config:
    """Settings for the session. Change attributes directly on ``spl.config``."""

    #: Default description level: "brief", "standard" or "full".
    level: str = "brief"
    #: Print the description as soon as a result is made.
    #: "auto" prints in scripts and Jupyter, and leaves the plain Python prompt to show it.
    autoprint: str | bool = "auto"
    #: Significant figures for numbers in descriptions.
    sig_figs: int = 3
    #: Most items named in one sentence before "and N more".
    max_items: int = 3
    #: Add a one-line tip to the first result of the session.
    hints: bool = True
    thresholds: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_THRESHOLDS))

    def reset(self) -> None:
        """Restore every setting to its default."""
        fresh = Config()
        self.__dict__.update(fresh.__dict__)

    def check_level(self, level: str | None) -> str:
        level = level or self.level
        if level not in LEVELS:
            raise ValueError(f"level must be one of {', '.join(LEVELS)}; got {level!r}")
        return level


config = Config()
