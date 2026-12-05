"""speechplotlib: screen-reader-friendly descriptions of data science charts.

    import speechplotlib as spl
    df.spl.overview()
    h = df.spl.hist("price")     # reads the description
    h.skewness                   # every number is kept on the result
    h.detail(); h.explain("skewness"); h.advice()
"""

from . import accessor as _accessor  # noqa: F401  registers df.spl and series.spl
from .analyzers import (bar, box, corr, ecdf, elbow, hist, importance, kde, line, overview, pca, pie, qq,
                        regression, residuals, roc, scatter, violin)
from .config import config
from .result import Result
from .session import session
from .var import HapticVar, var

__version__ = "0.1.0"
__author__ = "Sugumar S"
__email__ = "ssugumar2001@gmail.com"
__license__ = "MIT"


def get(name: str):
    """Bring back a saved result, for example ``spl.get("hist:price")``."""
    return session.get(name)


def __getattr__(attr):
    if attr == "last":
        return session.last
    raise AttributeError(f"module 'speechplotlib' has no attribute {attr!r}")


__all__ = [
    "overview", "hist", "kde", "box", "violin", "qq", "ecdf",
    "scatter", "regression", "corr", "bar", "pie",
    "line", "elbow", "pca", "importance", "roc", "residuals",
    "var", "HapticVar", "Result", "config", "session", "get", "last",
]
