"""Category charts: bar chart (counts or values per category) and pie chart."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import speech as sp
from ..config import config
from ..result import build
from ..errors import SpeechKeyError

_AGG_WORDS = {"sum": "Sum", "mean": "Mean", "median": "Median", "count": "Count", "max": "Maximum", "min": "Minimum"}


def category_values(data, column=None, values=None, agg="sum"):
    """Return (Series of value per category, label, mode, n_missing).

    * DataFrame and column: counts of each category.
    * DataFrame, column and values: ``agg`` of the values column per category.
    * Series of numbers with category labels as its index, or a dict: used as they are.
    * Any other Series, list or array: counts.
    """
    if isinstance(data, dict):
        s = pd.Series(data, dtype=float)
        return s, "values", "given", 0
    if isinstance(data, pd.DataFrame):
        if column is None:
            raise ValueError("Pass the category column, for example df.spl.bar(\"city\").")
        if column not in data.columns:
            raise SpeechKeyError(f"No column named {column!r}.")
        cats = data[column]
        n_missing = int(cats.isna().sum())
        if values is None:
            return cats.value_counts(dropna=True), str(column), "counts", n_missing
        if values not in data.columns:
            raise SpeechKeyError(f"No column named {values!r}.")
        if agg not in _AGG_WORDS:
            raise ValueError(f"agg must be one of {', '.join(_AGG_WORDS)}.")
        s = data.groupby(column, observed=True, dropna=True)[values].agg(agg)
        return s, f"{values} by {column}", agg, n_missing
    s = data if isinstance(data, pd.Series) else pd.Series(np.asarray(data).ravel())
    if (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            and not isinstance(s.index, pd.RangeIndex)):
        return s.dropna(), str(s.name) if s.name is not None else "values", "given", int(s.isna().sum())
    name = str(s.name) if s.name is not None else "values"
    return s.value_counts(dropna=True), name, "counts", int(s.isna().sum())


def _maybe_plot(res, plot, kind, **kw):
    if plot:
        from ..plotting import draw

        res.figure = draw(kind, res.title, **kw)
    return res


def _labeller(s: pd.Series, column):
    """Number-like category labels read badly next to values ("2 20.7"), so prefix the column name."""
    numeric = all(isinstance(k, (int, float, np.integer, np.floating)) and not isinstance(k, bool) for k in s.index)
    if numeric and column is not None:
        return s.rename(index=lambda k: f"{column} {k}")
    return s


def _item(k, v, share=None) -> str:
    text = f"{k} {sp.num(v) if not float(v).is_integer() else sp.integer(v)}"
    if share is not None:
        text += f", {sp.pct(share)}"
    return text


def bar(data, column=None, *, values=None, agg="sum", level=None, plot=False):
    """Describe a bar chart.

    ``df.spl.bar("city")`` counts rows per city. ``df.spl.bar("city", values="sales")`` sums
    sales per city; ``agg="mean"`` averages instead. A Series with category labels as its
    index, or a dict, is described as given.
    """
    s, label, mode, n_missing = category_values(data, column, values, agg)
    s = _labeller(s.astype(float).sort_values(ascending=False, kind="mergesort"), column)
    n = len(s)
    if n == 0:
        return build("bar", label, {"n_categories": 0}, [("brief", f"No categories to describe in {label}.")], level=level)
    non_negative = bool((s >= 0).all())
    total = float(s.sum())
    # Shares of a total only make sense when the values add up: counts and sums.
    additive = mode in ("counts", "sum", "count", "given")
    shares = (s / total) if additive and non_negative and total > 0 else None
    what = "Counts of" if mode == "counts" else (f"{_AGG_WORDS[mode]} of" if mode in _AGG_WORDS else "Bar chart of")
    missing = f", {sp.integer(n_missing)} missing" if n_missing else ""
    L = [("brief", f"{what} {label}, {sp.plural(n, 'category', 'categories')}{missing}.")]
    k0, v0 = s.index[0], s.iloc[0]
    tied = list(s.index[s == v0])
    sh = (lambda k: shares[k]) if shares is not None else (lambda k: None)
    if len(tied) > 1:
        L.append(("brief", f"{sp.join([str(t) for t in tied])} tie for the lead at {_item('', v0).strip()}."))
    else:
        L.append(("brief", f"{k0} leads with {_item('', v0, sh(k0)).strip()}."))
    rest = [(k, v) for k, v in s.iloc[1:].items() if k not in tied]
    if rest:
        shown = rest[: config.max_items - 1]
        listed = sp.join([_item(k, v, sh(k)) for k, v in shown])
        tail = ""
        if len(rest) > len(shown):
            kl, vl = s.index[-1], s.iloc[-1]
            tail = f"; {sp.integer(len(rest) - len(shown))} more, smallest {_item(kl, vl, sh(kl))}"
        L.append(("brief", f"Then {listed}{tail}."))
    if len(tied) == 1 and n > 1:
        k1, v1 = s.index[1], s.iloc[1]
        gap = v0 - v1
        text = f"{k0} is {sp.num(gap)} ahead of {k1}, the next category"
        if v1 > 0:
            text += f", {sp.num(v0 / v1)} times as large"
        L.append(("brief", text + "."))
    if shares is not None and shares.iloc[0] >= config.thresholds["dominant_share"] and len(tied) == 1:
        L.append(("brief", f"{k0} is dominant, {sp.pct(shares.iloc[0])} of the total."))
    if shares is not None and n > 3:
        L.append(("standard", f"Top 3 together make {sp.pct(shares.iloc[:3].sum())}."))
    small = shares[shares < config.thresholds["small_share"]] if shares is not None else pd.Series(dtype=float)
    if len(small):
        L.append(("standard", f"{sp.plural(len(small), 'category', 'categories')} under {sp.pct(config.thresholds['small_share'])} each, "
                              f"together {sp.pct(small.sum())}: {sp.capped([str(k) for k in small.index], where='.table')}."))
    if n > config.max_items:
        listed = "; ".join(_item(k, v, sh(k)) for k, v in s.head(12).items())
        L.append(("standard", f"Full order: {listed}" + ("." if n <= 12 else f"; and {n - 12} more, see .table.")))
    if n > 1:
        L.append(("standard", f"Average per category {sp.num(s.mean())}, median {sp.num(s.median())}."))
    if not non_negative and additive:
        L.append(("standard", "Some values are negative, so shares of the total are not given."))
    if n > 12:
        L.append(("full", "All categories: " + "; ".join(_item(k, v, sh(k)) for k, v in s.items()) + "."))
    if n > config.thresholds["high_cardinality"]:
        L.insert(1, ("brief", f"Many categories, {sp.integer(n)}: a histogram may suit this column better if it is numeric."))
    L = [(lv, t) for lv, t in L if t]
    facts = {"n_categories": n, "n_missing": n_missing, "total": total, "mode": mode,
             "leader": tied[0] if len(tied) == 1 else tied, "leader_value": float(v0),
             "categories": [str(k) for k in s.index], "values_by_category": {str(k): float(v) for k, v in s.items()}}
    if shares is not None:
        facts["shares"] = {str(k): float(v) for k, v in shares.items()}
    if n > 1:
        facts["gap_to_second"] = float(v0 - s.iloc[1])
    advice = []
    if n > config.thresholds["high_cardinality"]:
        advice.append("With this many categories, group the rare ones into an Other category before modelling.")
    if len(small):
        advice.append(f"{sp.plural(len(small), 'small category', 'small categories')}: consider merging them into Other.")
    if mode == "counts" and shares is not None and shares.iloc[-1] < config.thresholds["imbalance"] and n <= config.thresholds["max_target_classes"]:
        advice.append("If this is the target, the classes are uneven: use a stratified split and look beyond accuracy.")
    gloss = {"share": "A category's share is its value divided by the total of all categories.",
             "dominant": f"A category is called dominant at {sp.pct(config.thresholds['dominant_share'])} of the total or more."}
    res = build("bar", label, facts, L, title=f"Bar chart of {label}", level=level, glossary=gloss,
                advice=advice or ["Nothing here needs fixing."], extras={"table": s})
    return _maybe_plot(res, plot, "bar", labels=[str(k) for k in s.index], heights=s.to_numpy())


def pie(data, column=None, *, values=None, agg="sum", level=None, plot=False):
    """Describe a pie chart: each category's share of the whole."""
    s, label, mode, n_missing = category_values(data, column, values, agg)
    s = _labeller(s.astype(float).sort_values(ascending=False, kind="mergesort"), column)
    if mode in ("mean", "median", "max", "min"):
        raise ValueError(f"A pie chart shows parts of a whole, and a {mode} per category does not add up to a whole. "
                         "Use agg='sum', or a bar chart.")
    if (s < 0).any():
        raise ValueError("A pie chart needs values of zero or more; use bar for negative values.")
    total = float(s.sum())
    n = len(s)
    if n == 0 or total == 0:
        return build("pie", label, {"n_slices": n}, [("brief", f"No values to share out in {label}.")], level=level)
    shares = s / total
    missing = f", {sp.integer(n_missing)} missing" if n_missing else ""
    L = [("brief", f"Share of {label}, {sp.plural(n, 'slice')}{missing}.")]
    # Name up to max_items slices; if only one is left over, name it too.
    limit = config.max_items + 1 if n == config.max_items + 1 else config.max_items
    shown = list(shares.items())[:limit]
    listed = sp.join([f"{k} at {sp.pct(v)}" for k, v in shown])
    if n > len(shown):
        others = shares.iloc[len(shown):]
        listed += f"; the other {sp.integer(len(others))} together make {sp.pct(others.sum())}"
    L.append(("brief", listed + "."))
    top_k, top_v = shares.index[0], shares.iloc[0]
    if top_v > 0.5:
        L.append(("brief", f"{top_k} is more than half."))
    elif top_v == 0.5:
        L.append(("brief", f"{top_k} is exactly half."))
    # The two smallest together, as the original post asked; skipped when the sentence above
    # already gave exactly those two as "the other 2".
    if n >= 4 and n - len(shown) != 2:
        two = shares.iloc[-2:]
        L.append(("brief", f"The two smallest, {two.index[0]} and {two.index[1]}, together make {sp.pct(two.sum())}."))
    if n >= 2 and shares.iloc[-1] > 0 and top_v / shares.iloc[-1] <= 1.5:
        L.append(("brief", f"Slices are fairly even: largest {sp.pct(top_v)}, smallest {sp.pct(shares.iloc[-1])}."))
    small = shares[shares < config.thresholds["small_share"]]
    if len(small):
        L.append(("standard", f"{sp.plural(len(small), 'slice')} under {sp.pct(config.thresholds['small_share'])} each, together "
                              f"{sp.pct(small.sum())}: {sp.capped([str(k) for k in small.index], where='.table')}."))
    if n > config.max_items:
        L.append(("standard", "All slices: " + "; ".join(f"{k} {sp.pct(v)}" for k, v in shares.head(12).items())
                  + ("." if n <= 12 else f"; and {n - 12} more, see .table.")))
    L.append(("full", f"Total {sp.num(total)}."))
    facts = {"n_slices": n, "n_missing": n_missing, "total": total, "largest": str(top_k),
             "largest_share": float(top_v), "shares": {str(k): float(v) for k, v in shares.items()}}
    advice = []
    if n > 6:
        advice.append("Pie charts get hard to read past about 6 slices, for anyone; a sorted bar chart says the same thing more clearly.")
    if len(small):
        advice.append("Merge the small slices into Other.")
    res = build("pie", label, facts, L, title=f"Pie chart of {label}", level=level,
                glossary={"share": "Each slice's share is its value divided by the total. All shares add to 100%."},
                advice=advice or ["Nothing here needs fixing."], extras={"table": shares})
    return _maybe_plot(res, plot, "pie", labels=[str(k) for k in s.index], sizes=s.to_numpy())
