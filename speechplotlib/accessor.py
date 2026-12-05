"""``df.spl`` and ``series.spl``: the same calls as the ``spl`` functions, read like ``df.plot``."""

from __future__ import annotations

import pandas as pd

from . import analyzers
from .var import HapticVar


@pd.api.extensions.register_dataframe_accessor("spl")
class DataFrameSpeech:
    """Describe charts of this DataFrame: ``df.spl.hist("price")``."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    # dataset
    def overview(self, target=None, **kw):
        return analyzers.overview(self._df, target=target, **kw)

    # distribution
    def hist(self, column=None, **kw):
        return analyzers.hist(self._df, column, **kw)

    def kde(self, column=None, **kw):
        return analyzers.kde(self._df, column, **kw)

    def box(self, column=None, by=None, **kw):
        return analyzers.box(self._df, column, by=by, **kw)

    def violin(self, column=None, by=None, **kw):
        return analyzers.violin(self._df, column, by=by, **kw)

    def qq(self, column=None, **kw):
        return analyzers.qq(self._df, column, **kw)

    def ecdf(self, column=None, **kw):
        return analyzers.ecdf(self._df, column, **kw)

    # relationship
    def scatter(self, x, y, **kw):
        return analyzers.scatter(self._df, x, y, **kw)

    def regression(self, x, y, **kw):
        return analyzers.regression(self._df, x, y, **kw)

    def corr(self, target=None, method="pearson", **kw):
        return analyzers.corr(self._df, target=target, method=method, **kw)

    # categories
    def bar(self, column, values=None, agg="sum", **kw):
        return analyzers.bar(self._df, column, values=values, agg=agg, **kw)

    def pie(self, column, values=None, agg="sum", **kw):
        return analyzers.pie(self._df, column, values=values, agg=agg, **kw)

    # trend
    def line(self, y, x=None, **kw):
        return analyzers.line(self._df, y, x=x, **kw)

    # haptic variables
    def var(self, column) -> HapticVar:
        return HapticVar(self._df, column)


@pd.api.extensions.register_series_accessor("spl")
class SeriesSpeech:
    """Describe charts of this Series: ``df["price"].spl.hist()``."""

    def __init__(self, s: pd.Series) -> None:
        self._s = s

    def hist(self, **kw):
        return analyzers.hist(self._s, **kw)

    def kde(self, **kw):
        return analyzers.kde(self._s, **kw)

    def box(self, **kw):
        return analyzers.box(self._s, **kw)

    def violin(self, **kw):
        return analyzers.violin(self._s, **kw)

    def qq(self, **kw):
        return analyzers.qq(self._s, **kw)

    def ecdf(self, **kw):
        return analyzers.ecdf(self._s, **kw)

    def bar(self, **kw):
        return analyzers.bar(self._s, **kw)

    def pie(self, **kw):
        return analyzers.pie(self._s, **kw)

    def line(self, x=None, **kw):
        return analyzers.line(self._s, x=x, **kw)

    def var(self) -> HapticVar:
        return HapticVar(self._s)
