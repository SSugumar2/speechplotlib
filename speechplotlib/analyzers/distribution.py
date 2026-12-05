"""Distribution charts: histogram, density, box, violin, Q-Q and cumulative distribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import rules
from .. import speech as sp
from ..config import config
from ..result import build
from . import _input, _stats, _text


def _clean_facts(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_") and k not in ("grid", "density")}


def _outlier_rows(inp: _input.NumericInput, s: dict):
    mask = _stats.outlier_mask(inp.values, s)
    idx = inp.series.index[mask]
    if inp.frame is not None:
        rows = inp.frame.loc[idx]
        return rows.reindex(inp.series[mask].sort_values(ascending=False).index)
    return inp.series[mask].sort_values(ascending=False)


def _maybe_plot(res, plot, kind, **kw):
    if plot:
        from ..plotting import draw

        res.figure = draw(kind, res.title, **kw)
    return res


def _common(inp: _input.NumericInput):
    s = _stats.summary(inp.values)
    pk = _stats.density_peaks(inp.values)
    nt = _stats.normality(inp.values)
    return s, pk, nt


def _empty(kind, inp, level):
    lines = [("brief", f"No numeric values in {inp.name}: {inp.missing_phrase()}.")]
    return build(kind, inp.name, {"n": 0, "n_missing": inp.n_missing}, lines, level=level)


# ----- histogram ---------------------------------------------------------------

def hist(data, column=None, *, bins="auto", name=None, level=None, plot=False):
    """Describe the histogram of one numeric column.

    ``data`` can be a DataFrame with ``column``, a Series, a list or an array.
    """
    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("hist", inp, level)
    x = inp.values
    s, pk, nt = _common(inp)
    edges = np.histogram_bin_edges(x, bins=bins)
    if isinstance(bins, str) and len(edges) > 51:
        edges = np.histogram_bin_edges(x, bins=50)
    counts, edges = np.histogram(x, bins=edges)
    top = int(np.argmax(counts))
    bin_list = [(float(edges[i]), float(edges[i + 1]), int(counts[i])) for i in range(len(counts))]

    L = []
    L.append(("brief", f"Histogram of {inp.name}, {sp.plural(inp.n, 'value')}, {inp.missing_phrase()}."))
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        small = _text.small_sample_sentence(inp.n)
        if small:
            L.append(("brief", small))
        L.append(("brief", _text.shape_sentence(s, pk["peaks"])))
        L.append(("brief", f"Median {sp.num(s['median'])}, mean {sp.num(s['mean'])}."))
        L.append(("brief", f"Middle half lies between {sp.num(s['q1'])} and {sp.num(s['q3'])}."))
        L.append(("brief", _text.outlier_sentence(s, x[_stats.outlier_mask(x, s)])))
        L.append(("standard", f"Range {sp.range_text(s['min'], s['max'])}, standard deviation {sp.num(s['std'])}."))
        L.append(("standard", _text.peaks_sentence(pk["peaks"], pk["flat"])))
        L.append(("standard", _text.tails_sentence(s)))
        width = edges[1] - edges[0]
        L.append((
            "standard",
            f"{sp.plural(len(counts), 'bin')} of width {sp.num(width)}. Tallest bin, {sp.range_text(edges[top], edges[top + 1])}, "
            f"holds {sp.plural(int(counts[top]), 'value')}, {sp.pct(counts[top] / inp.n)}.",
        ))
        if s["n_extreme"]:
            L.append(("standard", f"{sp.integer(s['n_extreme'])} of the outliers are extreme, beyond {sp.num(config.thresholds['extreme_iqr'])} IQR."))
        L.append(("full", f"90% of values lie between {sp.num(s['p5'])} and {sp.num(s['p95'])}."))
        L.append(("full", _text.normality_sentence(nt, inp.n)))
        if len(bin_list) <= 30:
            listed = "; ".join(f"{sp.range_text(a, b)}: {sp.integer(c)}" for a, b, c in bin_list)
            L.append(("full", f"Bin counts: {listed}."))
    L = [(lv, t) for lv, t in L if t]

    facts = {**s, **nt, "peaks": pk["peaks"], "n_peaks": len(pk["peaks"]), "flat": pk["flat"], "n_missing": inp.n_missing,
             "n_total": inp.n_total, "n_bins": len(counts), "bin_width": float(edges[1] - edges[0])}
    res = build(
        "hist", inp.name, facts, L, title=f"Histogram of {inp.name}", level=level,
        glossary=_text.glossary(s),
        advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total, pk["peaks"]),
        extras={"bins": bin_list, "outliers": _outlier_rows(inp, s)},
    )
    return _maybe_plot(res, plot, "hist", x=x, edges=edges)


# ----- density -----------------------------------------------------------------

def kde(data, column=None, *, name=None, level=None, plot=False):
    """Describe the density curve (kernel density estimate) of one numeric column."""
    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("kde", inp, level)
    x = inp.values
    s, pk, nt = _common(inp)
    L = [("brief", f"Density of {inp.name}, {sp.plural(inp.n, 'value')}, {inp.missing_phrase()}.")]
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        L.append(("brief", _text.small_sample_sentence(inp.n)))
        L.append(("brief", _text.peaks_sentence(pk["peaks"], pk["flat"])))
        L.append(("brief", sp.sentence(f"{rules.skew_words(s['skewness'])}, skewness {sp.num(s['skewness'])}")))
        L.append(("brief", _text.tails_sentence(s)))
        L.append(("standard", f"Median {sp.num(s['median'])}, mean {sp.num(s['mean'])}. Middle half between {sp.num(s['q1'])} and {sp.num(s['q3'])}."))
        L.append(("standard", f"Range {sp.range_text(s['min'], s['max'])}. Smoothing bandwidth {sp.num(pk['bandwidth'])}, Scott's rule."))
        L.append(("full", _text.outlier_sentence(s, x[_stats.outlier_mask(x, s)])))
        L.append(("full", _text.normality_sentence(nt, inp.n)))
    L = [(lv, t) for lv, t in L if t]
    facts = {**s, **nt, "peaks": pk["peaks"], "peak_heights": pk["peak_heights"], "n_peaks": len(pk["peaks"]), "flat": pk["flat"],
             "bandwidth": pk["bandwidth"], "n_missing": inp.n_missing, "n_total": inp.n_total}
    res = build(
        "kde", inp.name, facts, L, title=f"Density of {inp.name}", level=level,
        glossary=_text.glossary(s),
        advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total, pk["peaks"]),
        extras={"outliers": _outlier_rows(inp, s)},
    )
    return _maybe_plot(res, plot, "kde", grid=pk["grid"], density=pk["density"])


# ----- groups ------------------------------------------------------------------

def _groups(data, column, by):
    frame, column, by = _input.frame_and_group(data, column, by)
    out = []
    for key, part in frame.groupby(by, sort=True, observed=True, dropna=True):
        key = key[0] if isinstance(key, tuple) and len(key) == 1 else key
        inp = _input.numeric(part, column, name=str(column))
        out.append((key, inp))
    return frame, column, by, out


def _label(by, key) -> str:
    return f"{by} {key}"


def _group_table(by, groups) -> pd.DataFrame:
    rows = []
    for key, inp in groups:
        s = _stats.summary(inp.values)
        pk = _stats.density_peaks(inp.values)
        rows.append({by: key, "n": s["n"], "missing": inp.n_missing, "median": s["median"], "mean": s["mean"],
                     "q1": s["q1"], "q3": s["q3"], "iqr": s["iqr"], "outliers": s["n_outliers"],
                     "n_peaks": len(pk["peaks"]), "flat": pk["flat"], "peaks": pk["peaks"]})
    return pd.DataFrame(rows).set_index(by)


def _grouped_lines(kind_word, column, by, table: pd.DataFrame, groups) -> list:
    t = table[table["n"] > 0]
    L = [("brief", f"{column} by {by}, {sp.plural(len(table), 'group')}.")]
    if len(t) == 0:
        return L + [("brief", "No numeric values in any group.")]
    med = t["median"]
    if len(t) == 1:
        only = t.index[0]
        L.append(("brief", f"Only {_label(by, only)} has values: median {sp.num(med.iloc[0])}."))
    elif med.max() == med.min():
        L.append(("brief", f"Every group has the same median, {sp.num(med.iloc[0])}."))
    else:
        top = [_label(by, k) for k in med.index[med == med.max()]]
        bottom = [_label(by, k) for k in med.index[med == med.min()]]
        L.append(("brief", f"Highest median: {sp.join(top)} at {sp.num(med.max())}. "
                           f"Lowest: {sp.join(bottom)} at {sp.num(med.min())}."))
    if len(t) > 1:
        wide = t["iqr"].idxmax()
        L.append(("brief", f"Widest spread: {_label(by, wide)}, middle half {sp.range_text(t.loc[wide, 'q1'], t.loc[wide, 'q3'])}."))
    for key, row in table.iterrows():
        if row["n"] == 0:
            L.append(("standard", f"{_label(by, key)}: no values."))
            continue
        extra = ""
        if kind_word == "violin":
            pk = row["peaks"]
            extra = ", one peak" if len(pk) == 1 else f", {len(pk)} peaks near {sp.join([sp.num(p) for p in pk[:3]])}"
        L.append(("standard", f"{_label(by, key)}: {sp.plural(int(row['n']), 'value')}, median {sp.num(row['median'])}, "
                              f"middle half {sp.range_text(row['q1'], row['q3'])}, {sp.plural(int(row['outliers']), 'outlier')}{extra}."))
    samples = [inp.values for _, inp in groups if inp.n > 0]
    if len(samples) >= 2:
        try:
            p = float(stats.kruskal(*samples).pvalue)
            verdict = "the groups differ" if p < config.thresholds["normality_alpha"] else "no evidence the groups differ"
            L.append(("full", f"Kruskal-Wallis test, {sp.pvalue(p)}: {verdict}."))
        except ValueError:
            pass
    return L


# ----- box ---------------------------------------------------------------------

def box(data, column=None, *, by=None, name=None, level=None, plot=False):
    """Describe a box plot, optionally one box per group with ``by=``."""
    if by is not None:
        frame, column, by, groups = _groups(data, column, by)
        table = _group_table(by, groups)
        L = _grouped_lines("box", column, by, table, groups)
        res = build("box", f"{column} by {by}", {"n_groups": len(table)}, L,
                    title=f"Box plot of {column} by {by}", level=level,
                    extras={"groups": table.drop(columns=["peaks", "n_peaks", "flat"])})
        return _maybe_plot(res, plot, "box", groups=[(k, g.values) for k, g in groups])

    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("box", inp, level)
    x = inp.values
    s, pk, nt = _common(inp)
    L = [("brief", f"Box plot of {inp.name}, {sp.plural(inp.n, 'value')}, {inp.missing_phrase()}.")]
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        L.append(("brief", _text.small_sample_sentence(inp.n)))
        L.append(("brief", f"Median {sp.num(s['median'])}, middle half {sp.range_text(s['q1'], s['q3'])}."))
        L.append(("brief", f"Whiskers {sp.range_text(s['whisker_low'], s['whisker_high'])}."))
        L.append(("brief", _text.outlier_sentence(s, x[_stats.outlier_mask(x, s)])))
        L.append(("standard", f"IQR {sp.num(s['iqr'])}. Mean {sp.num(s['mean'])}."))
        L.append(("standard", sp.sentence(f"{rules.skew_words(s['skewness'])}, skewness {sp.num(s['skewness'])}")))
        if s["n_extreme"]:
            L.append(("standard", f"{sp.integer(s['n_extreme'])} of the outliers are extreme, beyond {sp.num(config.thresholds['extreme_iqr'])} IQR."))
        L.append(("full", f"Range {sp.range_text(s['min'], s['max'])}."))
        L.append(("full", _text.normality_sentence(nt, inp.n)))
    L = [(lv, t) for lv, t in L if t]
    facts = {**s, **nt, "n_missing": inp.n_missing, "n_total": inp.n_total}
    extra_gloss = {"whiskers": (
        "Whiskers reach from the box to the most extreme values that are not outliers. "
        f"This result: {sp.range_text(s['whisker_low'], s['whisker_high'])}.")}
    res = build("box", inp.name, facts, L, title=f"Box plot of {inp.name}", level=level,
                glossary=_text.glossary(s, extra_gloss),
                advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total),
                extras={"outliers": _outlier_rows(inp, s)})
    return _maybe_plot(res, plot, "box", x=x)


# ----- violin ------------------------------------------------------------------

def violin(data, column=None, *, by=None, name=None, level=None, plot=False):
    """Describe a violin plot: box-plot numbers plus the shape of the density."""
    if by is not None:
        frame, column, by, groups = _groups(data, column, by)
        table = _group_table(by, groups)
        L = _grouped_lines("violin", column, by, table, groups)
        # In brief, also say the peaks of up to max_items groups.
        shown = 0
        for key, row in table.iterrows():
            if row["n"] == 0 or shown >= config.max_items:
                continue
            pk = row["peaks"]
            if len(pk) == 1:
                txt = f"{_label(by, key)}: one peak near {sp.num(pk[0])}."
            elif pk:
                txt = f"{_label(by, key)}: {len(pk)} peaks, near {sp.join([sp.num(p) for p in pk[:3]])}."
            else:
                txt = ""
            if txt:
                L.insert(1 + shown, ("brief", txt))
                shown += 1
        res = build("violin", f"{column} by {by}", {"n_groups": len(table)}, L,
                    title=f"Violin plot of {column} by {by}", level=level, extras={"groups": table})
        return _maybe_plot(res, plot, "violin", groups=[(k, g.values) for k, g in groups])

    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("violin", inp, level)
    x = inp.values
    s, pk, nt = _common(inp)
    L = [("brief", f"Violin plot of {inp.name}, {sp.plural(inp.n, 'value')}, {inp.missing_phrase()}.")]
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        L.append(("brief", _text.small_sample_sentence(inp.n)))
        L.append(("brief", _text.peaks_sentence(pk["peaks"], pk["flat"])))
        L.append(("brief", f"Median {sp.num(s['median'])}, middle half {sp.range_text(s['q1'], s['q3'])}."))
        L.append(("brief", sp.sentence(f"{rules.skew_words(s['skewness'])}, skewness {sp.num(s['skewness'])}")))
        L.append(("standard", _text.tails_sentence(s)))
        L.append(("standard", f"Range {sp.range_text(s['min'], s['max'])}."))
        L.append(("standard", _text.outlier_sentence(s, x[_stats.outlier_mask(x, s)])))
        L.append(("full", _text.normality_sentence(nt, inp.n)))
    L = [(lv, t) for lv, t in L if t]
    facts = {**s, **nt, "peaks": pk["peaks"], "n_peaks": len(pk["peaks"]), "flat": pk["flat"], "n_missing": inp.n_missing, "n_total": inp.n_total}
    res = build("violin", inp.name, facts, L, title=f"Violin plot of {inp.name}", level=level,
                glossary=_text.glossary(s),
                advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total, pk["peaks"]),
                extras={"outliers": _outlier_rows(inp, s)})
    return _maybe_plot(res, plot, "violin", x=x)


# ----- Q-Q ---------------------------------------------------------------------

def _tail_sentences(q: dict) -> list[str]:
    t = config.thresholds["qq_tail_sd"]
    out = []
    hg, lg = q["high_tail_gap"], q["low_tail_gap"]
    if hg > t:
        out.append("At the high end, points rise above the line: the upper tail is longer than normal.")
    elif hg < -t:
        out.append("At the high end, points fall below the line: the upper tail is shorter than normal.")
    if lg < -t:
        out.append("At the low end, points fall below the line: the lower tail is longer than normal.")
    elif lg > t:
        out.append("At the low end, points sit above the line: the lower tail is shorter than normal.")
    if not out:
        out.append("Points follow the line closely at both ends.")
    return out


def qq(data, column=None, *, name=None, level=None, plot=False):
    """Describe a normal Q-Q plot: where the points leave the straight line."""
    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("qq", inp, level)
    x = inp.values
    s = _stats.summary(x)
    nt = _stats.normality(x)
    q = _stats.qq_tails(x)
    L = [("brief", f"Q-Q plot of {inp.name} against the normal distribution, {sp.plural(inp.n, 'value')}.")]
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        L.append(("brief", _text.small_sample_sentence(inp.n)))
        for t in _tail_sentences(q):
            L.append(("brief", t))
        L.append(("brief", _text.normality_sentence(nt, inp.n)))
        L.append(("standard", f"Straightness of the points, correlation with the line: {sp.num(q['qq_r'], 4)}."))
        L.append(("standard", sp.sentence(f"{rules.skew_words(s['skewness'])}, skewness {sp.num(s['skewness'])}; "
                                          f"{rules.kurtosis_words(s['kurtosis'])}, excess kurtosis {sp.num(s['kurtosis'])}")))
        L.append(("full", f"Mean gap from the line in the outer {sp.pct(config.thresholds['qq_tail_share'])} of points, "
                          f"in standard deviations: low end {sp.num(q['low_tail_gap'])}, high end {sp.num(q['high_tail_gap'])}."))
        if inp.n_missing:
            L.append(("full", f"{inp.missing_phrase().capitalize()} were left out."))
    L = [(lv, t) for lv, t in L if t]
    facts = {**s, **nt, **{k: v for k, v in q.items() if not k.startswith("_")},
             "n_missing": inp.n_missing, "n_total": inp.n_total}
    gloss = _text.glossary(s, {"q-q plot": (
        "A Q-Q plot puts each sorted value against where it would sit if the data were normal. "
        "Normal data falls on a straight line. Points above the line at the high end mean a longer "
        "upper tail; points below the line at the low end mean a longer lower tail. "
        f"A tail is called different when its points sit more than {sp.num(config.thresholds['qq_tail_sd'])} "
        "standard deviations from the line on average.")})
    res = build("qq", inp.name, facts, L, title=f"Q-Q plot of {inp.name}", level=level, glossary=gloss,
                advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total))
    return _maybe_plot(res, plot, "qq", osm=q.get("_osm"), osr=q.get("_osr"),
                       slope=q["qq_slope"], intercept=q["qq_intercept"])


# ----- cumulative distribution -------------------------------------------------

def ecdf(data, column=None, *, name=None, level=None, plot=False):
    """Describe the cumulative distribution (cumulative histogram) of one numeric column.

    The result answers follow-up questions: ``r.at(100)`` gives the share of values
    at or below 100, and ``r.quantile(0.9)`` the value with 90% at or below it.
    """
    inp = _input.numeric(data, column, name)
    if inp.n == 0:
        return _empty("ecdf", inp, level)
    x = np.sort(inp.values)
    s = _stats.summary(x)
    pk = _stats.density_peaks(x)
    probs = [0.10, 0.25, 0.50, 0.75, 0.90]
    qs = {p: float(np.percentile(x, p * 100)) for p in probs}

    def at(value) -> float:
        """Share of values at or below ``value``."""
        return float(np.searchsorted(x, value, side="right") / len(x))

    def quantile(p: float) -> float:
        """The value with share ``p`` of values at or below it."""
        return float(np.percentile(x, p * 100))

    L = [("brief", f"Cumulative distribution of {inp.name}, {sp.plural(inp.n, 'value')}, {inp.missing_phrase()}.")]
    if s["constant"]:
        L.append(("brief", _text.shape_sentence(s)))
    else:
        L.append(("brief", f"25% of values are at or below {sp.num(qs[0.25])}, 50% at or below {sp.num(qs[0.5])}, "
                           f"90% at or below {sp.num(qs[0.9])}."))
        if pk["peaks"]:
            L.append(("brief", f"Steepest rise near {sp.num(pk['peaks'][0])}."))
        L.append(("standard", f"10% at or below {sp.num(qs[0.1])}, 75% at or below {sp.num(qs[0.75])}."))
        L.append(("standard", f"Starts at {sp.num(s['min'])} and reaches 100% at {sp.num(s['max'])}."))
        L.append(("full", "Use .at(value) for the share at or below a value, and .quantile(share) for the reverse."))
    facts = {**s, "quantiles": {f"{int(p * 100)}%": v for p, v in qs.items()},
             "steepest_near": pk["peaks"][0] if pk["peaks"] else float("nan"),
             "n_missing": inp.n_missing, "n_total": inp.n_total}
    gloss = _text.glossary(s, {"ecdf": (
        "The empirical cumulative distribution shows, for each value, the share of data at or below it. "
        "It rises from 0 to 100%. It rises fastest where values are most crowded.")})
    res = build("ecdf", inp.name, facts, L, title=f"Cumulative distribution of {inp.name}", level=level,
                glossary=gloss, advice=_text.numeric_advice(x, s, inp.n_missing, inp.n_total),
                extras={"at": at, "quantile": quantile})
    return _maybe_plot(res, plot, "ecdf", x=x)
