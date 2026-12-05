"""Haptic variables: declare a column once, then ask it questions.

    price = spl.var(df, "price")
    price.median        # one number, nothing printed
    price.summary()     # a few sentences of key numbers
    price.hist()        # the histogram description
    price.vs("carat")   # scatter of price against another column

A haptic variable knows whether its column holds numbers or categories and offers
the questions that fit. Numbers are computed the first time they are asked for and
then kept, so asking again is instant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import analyzers
from . import rules
from . import speech as sp
from .analyzers import _input, _stats
from .result import Spoken
from .errors import SpeechKeyError

_NUMERIC_CHARTS = ("hist", "kde", "box", "violin", "qq", "ecdf", "line")
_CATEGORY_CHARTS = ("bar", "pie")


class HapticVar:
    """A column held for repeated questions. Create one with ``spl.var(...)``."""

    def __init__(self, data, column=None, name=None) -> None:
        if isinstance(data, pd.DataFrame):
            if column is None:
                raise ValueError("Pass the column too, for example spl.var(df, \"price\").")
            if column not in data.columns:
                raise SpeechKeyError(f"No column named {column!r}. Columns: {', '.join(map(str, data.columns[:15]))}.")
            series = data[column]
            self._frame = data
        else:
            series = data if isinstance(data, pd.Series) else pd.Series(np.asarray(data).ravel())
            self._frame = None
        self._column = column
        self._series = series
        self._name = name or (str(column) if column is not None else (str(series.name) if series.name is not None else "values"))
        numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        self.kind = "numeric" if numeric else "category"
        self._inp = _input.numeric(series, name=self._name) if numeric else None
        self._cache: dict = {}

    # ----- helpers -----------------------------------------------------------------
    def _need(self, kind: str, what: str):
        if self.kind != kind:
            if kind == "numeric":
                raise TypeError(f"{self._name} holds categories, so it cannot give {what}. Ask for .counts, .bar() or .pie().")
            raise TypeError(f"{self._name} holds numbers, so it cannot give {what}. Ask for .hist(), .box() or .median.")

    def _s(self) -> dict:
        self._need("numeric", "statistics")
        if "summary" not in self._cache:
            self._cache["summary"] = _stats.summary(self._inp.values)
        return self._cache["summary"]

    def _counts(self) -> pd.Series:
        if "counts" not in self._cache:
            self._cache["counts"] = self._series.value_counts(dropna=True)
        return self._cache["counts"]

    def _source(self):
        """What to hand to the chart functions: the DataFrame and column, or the Series."""
        if self._frame is not None:
            return self._frame, self._column
        return self._series, None

    # ----- always available ---------------------------------------------------------
    @property
    def name(self) -> str:
        """The column name."""
        return self._name

    @property
    def n(self) -> int:
        """Number of values present, not counting missing ones."""
        return int(self._series.notna().sum()) if self.kind == "category" else self._inp.n

    @property
    def missing(self) -> int:
        """Number of missing values."""
        return int(self._series.isna().sum()) if self.kind == "category" else self._inp.n_missing

    @property
    def missing_share(self) -> float:
        """Share of rows that are missing, from 0 to 1."""
        total = len(self._series)
        return self.missing / total if total else 0.0

    @property
    def data(self) -> pd.Series:
        """The values themselves, missing ones removed."""
        return self._series.dropna() if self.kind == "category" else self._inp.series

    @property
    def unique(self) -> int:
        """Number of distinct values."""
        return int(self._series.nunique(dropna=True))

    # ----- numeric columns ------------------------------------------------------------
    mean = property(lambda self: self._s()["mean"], doc="Average of the values.")
    median = property(lambda self: self._s()["median"], doc="Middle value.")
    std = property(lambda self: self._s()["std"], doc="Standard deviation.")
    min = property(lambda self: self._s()["min"], doc="Smallest value.")
    max = property(lambda self: self._s()["max"], doc="Largest value.")
    q1 = property(lambda self: self._s()["q1"], doc="First quartile: 25% of values are below it.")
    q3 = property(lambda self: self._s()["q3"], doc="Third quartile: 75% of values are below it.")
    iqr = property(lambda self: self._s()["iqr"], doc="Interquartile range, q3 minus q1.")
    skewness = property(lambda self: self._s()["skewness"], doc="Skewness, as pandas skew().")
    kurtosis = property(lambda self: self._s()["kurtosis"], doc="Excess kurtosis, as pandas kurt().")
    n_outliers = property(lambda self: self._s()["n_outliers"], doc="Number of values beyond the 1.5 IQR fences.")
    lower_fence = property(lambda self: self._s()["lower_fence"], doc="Values below this are low outliers.")
    upper_fence = property(lambda self: self._s()["upper_fence"], doc="Values above this are high outliers.")

    @property
    def shape(self) -> str:
        """The shape in words, for example "highly right-skewed"."""
        return rules.skew_words(self._s()["skewness"])

    @property
    def outliers(self) -> pd.Series:
        """The outlier values, largest first, with their row labels."""
        s = self._s()
        mask = _stats.outlier_mask(self._inp.values, s)
        return self._inp.series[mask].sort_values(ascending=False)

    def percentile(self, p: float) -> float:
        """The value with ``p`` percent of values at or below it, for example ``price.percentile(90)``."""
        self._need("numeric", "percentiles")
        return float(np.percentile(self._inp.values, p))

    def share_below(self, value: float) -> float:
        """Share of values at or below ``value``, from 0 to 1."""
        self._need("numeric", "shares below a value")
        return float(np.mean(self._inp.values <= value))

    # ----- category columns ---------------------------------------------------------------
    @property
    def counts(self) -> pd.Series:
        """Count of each category, largest first."""
        self._need("category", "category counts")
        return self._counts()

    @property
    def n_categories(self) -> int:
        """Number of distinct categories."""
        self._need("category", "categories")
        return len(self._counts())

    @property
    def top(self):
        """The most common category."""
        self._need("category", "a most common category")
        c = self._counts()
        return c.index[0] if len(c) else None

    @property
    def top_share(self) -> float:
        """Share of the most common category among present values."""
        self._need("category", "a most common category")
        c = self._counts()
        return float(c.iloc[0] / c.sum()) if len(c) else float("nan")

    # ----- short summary -------------------------------------------------------------------
    def summary(self) -> Spoken:
        """A few sentences of key numbers, without a chart."""
        miss = "none missing" if self.missing == 0 else f"{sp.integer(self.missing)} missing, {sp.pct(self.missing_share)}"
        if self.kind == "category":
            c = self._counts()
            if not len(c):
                return Spoken(f"{self._name}: no values, {miss}.")
            top = sp.join([f"{k} {sp.integer(v)}" for k, v in c.head(3).items()])
            return Spoken(f"{self._name}: categories, {sp.plural(self.n, 'value')}, {miss}. "
                          f"{sp.plural(len(c), 'category', 'categories')}; most common: {top}.")
        s = self._s()
        if s["n"] == 0:
            return Spoken(f"{self._name}: no numeric values, {miss}.")
        return Spoken(
            f"{self._name}: numbers, {sp.plural(s['n'], 'value')}, {miss}. "
            f"Median {sp.num(s['median'])}, mean {sp.num(s['mean'])}, range {sp.range_text(s['min'], s['max'])}. "
            f"{sp.sentence(self.shape)} {sp.plural(s['n_outliers'], 'outlier')}."
        )

    # ----- charts -------------------------------------------------------------------------
    def _numeric_chart(self, fn, **kw):
        self._need("numeric", "this chart")
        data, col = self._source()
        return fn(data, col, **kw) if col is not None else fn(data, name=self._name, **kw)

    def hist(self, **kw):
        """Histogram description. Takes the same options as ``spl.hist``, such as ``bins=`` and ``plot=True``."""
        return self._numeric_chart(analyzers.hist, **kw)

    def kde(self, **kw):
        """Density curve description."""
        return self._numeric_chart(analyzers.kde, **kw)

    def box(self, by=None, **kw):
        """Box plot description; ``by="column"`` gives one box per group."""
        if by is not None:
            self._need("numeric", "a box plot")
            if self._frame is None:
                raise TypeError("by= needs a variable made from a DataFrame: spl.var(df, \"column\").")
            return analyzers.box(self._frame, self._column, by=by, **kw)
        return self._numeric_chart(analyzers.box, **kw)

    def violin(self, by=None, **kw):
        """Violin plot description; ``by="column"`` gives one violin per group."""
        if by is not None:
            self._need("numeric", "a violin plot")
            if self._frame is None:
                raise TypeError("by= needs a variable made from a DataFrame: spl.var(df, \"column\").")
            return analyzers.violin(self._frame, self._column, by=by, **kw)
        return self._numeric_chart(analyzers.violin, **kw)

    def qq(self, **kw):
        """Normal Q-Q plot description."""
        return self._numeric_chart(analyzers.qq, **kw)

    def ecdf(self, **kw):
        """Cumulative distribution description."""
        return self._numeric_chart(analyzers.ecdf, **kw)

    def line(self, x=None, **kw):
        """Line chart over ``x`` (a column name), or over the index or row order."""
        self._need("numeric", "a line chart")
        if self._frame is not None:
            return analyzers.line(self._frame, self._column, x=x, **kw)
        return analyzers.line(self._series, x=x, name=self._name, **kw)

    def vs(self, other, kind="scatter", **kw):
        """Compare with another numeric column: ``price.vs("carat")``.

        ``kind="regression"`` fits a line with this variable as the outcome.
        ``other`` can be a column name of the same DataFrame or another haptic variable.
        """
        self._need("numeric", "a comparison")
        if isinstance(other, HapticVar):
            if other._frame is not None and other._frame is self._frame:
                other = other._column
            else:
                xs, x_name = other._series, other.name
                fn = analyzers.regression if kind == "regression" else analyzers.scatter
                return fn(xs, self._series, x_name=x_name, y_name=self._name, **kw)
        if self._frame is None:
            raise TypeError("Give another haptic variable, or make this one from a DataFrame to compare by column name.")
        fn = {"scatter": analyzers.scatter, "regression": analyzers.regression}.get(kind)
        if fn is None:
            raise ValueError("kind must be scatter or regression.")
        return fn(self._frame, other, self._column, **kw)

    def bar(self, **kw):
        """Bar chart of category counts."""
        self._need("category", "a bar chart")
        data, col = self._source()
        return analyzers.bar(data, col, **kw)

    def pie(self, **kw):
        """Pie chart of category shares."""
        self._need("category", "a pie chart")
        data, col = self._source()
        return analyzers.pie(data, col, **kw)

    # ----- display -----------------------------------------------------------------------------
    def questions(self) -> Spoken:
        """Everything you can ask this variable."""
        if self.kind == "numeric":
            numbers = ("n, missing, missing_share, mean, median, std, min, max, q1, q3, iqr, skewness, kurtosis, "
                       "shape, n_outliers, outliers, lower_fence, upper_fence, unique, data")
            calls = "summary(), percentile(p), share_below(value), hist(), kde(), box(), violin(), qq(), ecdf(), line(x), vs(other)"
        else:
            numbers = "n, missing, missing_share, unique, counts, n_categories, top, top_share, data"
            calls = "summary(), bar(), pie()"
        return Spoken(f"Numbers: {numbers}. Calls: {calls}.")

    def __repr__(self) -> str:
        if self.kind == "numeric":
            charts = ".hist(), .kde(), .box(), .violin(), .qq(), .ecdf(), .line() or .vs(other)"
        else:
            charts = ".bar() or .pie()"
        miss = "none missing" if self.missing == 0 else f"{sp.integer(self.missing)} missing"
        return (f"Haptic variable {self._name}, {'numbers' if self.kind == 'numeric' else 'categories'}: "
                f"{sp.plural(self.n, 'value')}, {miss}. Ask .summary(), {charts}; .questions() lists everything.")

    def _ipython_display_(self):
        print(repr(self))


def var(data, column=None, name=None) -> HapticVar:
    """Declare a haptic variable.

    ``spl.var(df, "price")`` from a DataFrame column (recommended: allows ``by=`` and ``vs("other")``),
    ``spl.var(series)`` from a Series, or ``spl.var([1, 2, 3], name="scores")`` from a list or array.
    """
    return HapticVar(data, column, name)
