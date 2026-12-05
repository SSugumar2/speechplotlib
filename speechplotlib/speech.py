"""Turn numbers and lists into text a screen reader speaks cleanly.

Rules: a fixed number of significant figures, thousands separators, the word
"minus" instead of a hyphen, no symbols such as plus-minus or approximately
equal, and lists cut to a few items with "and N more".
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .config import config


def is_missing(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except TypeError:
        return False


def num(x, sig: int | None = None) -> str:
    """A number for speech: ``1234567.8`` -> ``"1,230,000"``, ``-0.391`` -> ``"minus 0.391"``."""
    if is_missing(x):
        return "not available"
    x = float(x)
    if math.isinf(x):
        return "infinity" if x > 0 else "minus infinity"
    sig = sig or config.sig_figs
    sign = "minus " if x < 0 else ""
    a = abs(x)
    if a == 0:
        return "0"
    mag = math.floor(math.log10(a))
    decimals = max(0, sig - 1 - mag)
    rounded = round(a, decimals)
    # Rounding can carry into a new magnitude, for example 999.6 -> 1000.
    if decimals == 0:
        rounded = round(a, sig - 1 - mag)
        text = f"{int(round(rounded)):,}"
    else:
        text = f"{rounded:,.{decimals}f}".rstrip("0").rstrip(".")
    return sign + text


def integer(x) -> str:
    """An exact count with thousands separators."""
    if is_missing(x):
        return "not available"
    return f"{int(x):,}"


def pct(fraction, decimals: int = 1) -> str:
    """A share as a percentage: ``0.7723`` -> ``"77.2%"``, ``0.5`` -> ``"50%"``."""
    if is_missing(fraction):
        return "not available"
    value = float(fraction) * 100
    if value != 0 and abs(value) < 0.1:
        return "under 0.1%"
    if abs(value) >= 100:  # three significant figures: 285.7% reads as 286%
        decimals = 0
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{value:.0f}"
    return f"{text}%"


def pvalue(p) -> str:
    """A p-value: ``"p below 0.001"`` or ``"p 0.034"``."""
    if is_missing(p):
        return "p not available"
    if p < 0.001:
        return "p below 0.001"
    return f"p {num(p, 2)}"


def plural(n: int, word: str, plural_word: str | None = None) -> str:
    """``plural(1, "value")`` -> ``"1 value"``; ``plural(3, "value")`` -> ``"3 values"``."""
    form = word if n == 1 else (plural_word or word + "s")
    return f"{integer(n)} {form}"


def join(items: Sequence[str], conj: str = "and") -> str:
    """``["a", "b", "c"]`` -> ``"a, b and c"``."""
    items = [str(i) for i in items]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {conj} {items[-1]}"


def capped(items: Iterable[str], where: str | None = None, limit: int | None = None) -> str:
    """Name at most ``limit`` items, then ``"and N more"`` with where to find the rest."""
    items = list(items)
    limit = limit or config.max_items
    if len(items) <= limit:
        return join(items)
    rest = len(items) - limit
    tail = f"and {integer(rest)} more"
    if where:
        tail += f", see {where}"
    return ", ".join(items[:limit]) + ", " + tail


def sentence(text: str) -> str:
    """Capitalise the first letter and end with a full stop."""
    text = text.strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def range_text(lo, hi) -> str:
    return f"{num(lo)} to {num(hi)}"
