"""Relationship charts: scatter plot, regression line and correlation matrix."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .. import rules
from .. import speech as sp
from ..config import config
from ..result import build
from ..errors import SpeechKeyError


# ----- input -------------------------------------------------------------------------

def _pair(data, x, y, x_name=None, y_name=None):
    """Two numeric columns, rows with a missing value in either dropped."""
    if isinstance(data, pd.DataFrame):
        for col in (x, y):
            if col not in data.columns:
                raise SpeechKeyError(f"No column named {col!r}.")
        xs, ys = data[x], data[y]
        x_name, y_name = x_name or str(x), y_name or str(y)
        frame = data
    else:
        # spl.scatter(x_values, y_values)
        xs, ys = pd.Series(np.asarray(data).ravel()), pd.Series(np.asarray(x).ravel())
        if len(xs) != len(ys):
            raise ValueError(f"x has {len(xs)} values and y has {len(ys)}; they must match.")
        x_name = x_name or (str(data.name) if isinstance(data, pd.Series) and data.name is not None else "x")
        y_name = y_name or (str(x.name) if isinstance(x, pd.Series) and x.name is not None else "y")
        frame = None
    for name, s in ((x_name, xs), (y_name, ys)):
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            if pd.to_numeric(s, errors="coerce").notna().sum() < s.notna().sum():
                raise TypeError(f"{name} is not numeric. For a category against a number, use box or violin with by=.")
    xs = pd.to_numeric(xs, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    ys = pd.to_numeric(ys, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    keep = xs.notna() & ys.notna()
    return {
        "x": xs[keep].to_numpy(), "y": ys[keep].to_numpy(), "index": xs.index[keep],
        "x_name": x_name, "y_name": y_name, "n_total": len(xs), "n_dropped": int((~keep).sum()),
        "frame": frame,
    }


def _dropped_phrase(p) -> str:
    if p["n_dropped"] == 0:
        return ""
    return f", {sp.integer(p['n_dropped'])} dropped for missing values"


# ----- shared numbers ----------------------------------------------------------------

def _fit(x, y) -> dict:
    """Least-squares line, quadratic check and residual diagnostics for y on x."""
    n = len(x)
    lr = stats.linregress(x, y)
    pred = lr.intercept + lr.slope * x
    resid = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(lr.rvalue ** 2)
    out = {"slope": float(lr.slope), "intercept": float(lr.intercept), "r2": r2,
           "slope_p": float(lr.pvalue), "slope_stderr": float(lr.stderr)}
    # Curve check: does a squared term add real R-squared?
    if n >= 5 and np.ptp(x) > 0:
        coef = np.polyfit(x, y, 2)
        qpred = np.polyval(coef, x)
        r2q = 1 - float(np.sum((y - qpred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
        out.update(r2_quadratic=r2q, quadratic_coef=float(coef[0]))
    else:
        out.update(r2_quadratic=float("nan"), quadratic_coef=float("nan"))
    # Residual spread against x (Breusch-Pagan, Koenker form: n times R-squared of e^2 on x).
    if n >= 5 and np.ptp(x) > 0:
        e2 = resid ** 2
        r_e2 = np.corrcoef(x, e2)[0, 1] if np.std(e2) > 0 else 0.0
        lm = n * r_e2 ** 2
        out["bp_p"] = float(stats.chi2.sf(lm, 1))
        out["spread_trend"] = float(stats.spearmanr(x, np.abs(resid))[0]) if np.std(resid) > 0 else 0.0
    else:
        out["bp_p"] = float("nan")
        out["spread_trend"] = float("nan")
    sd = float(np.std(resid, ddof=2)) if n > 2 else float("nan")
    z = resid / sd if sd and sd > 0 else np.zeros(n)
    out["residual_sd"] = sd
    out["_resid"] = resid
    out["_z"] = z
    # Cook's distance for one predictor.
    if n > 2 and np.ptp(x) > 0 and sd > 0:
        sxx = np.sum((x - x.mean()) ** 2)
        h = 1 / n + (x - x.mean()) ** 2 / sxx
        mse = np.sum(resid ** 2) / (n - 2)
        out["_cooks"] = (resid ** 2 / (2 * mse)) * h / (1 - h) ** 2
    else:
        out["_cooks"] = np.zeros(n)
    return out


def _apart_points(p, f, limit=None):
    """Points far from the line, largest gap first."""
    zlim = config.thresholds["residual_z"]
    idx = np.where(np.abs(f["_z"]) > zlim)[0]
    idx = idx[np.argsort(-np.abs(f["_z"][idx]))]
    return idx


def _point(p, i) -> str:
    return f"{p['x_name']} {sp.num(p['x'][i])} with {p['y_name']} {sp.num(p['y'][i])}"


def _relationship_sentence(r, r_p, rho) -> str:
    band = rules.correlation_band(r)
    if band == "undefined":
        return "Relationship undefined: one of the columns is constant."
    if band == "very weak":
        text = f"No clear linear relationship, Pearson r {sp.num(r)}, Spearman {sp.num(rho)}"
    else:
        text = f"{band} {rules.direction(r)} relationship, Pearson r {sp.num(r)}, Spearman {sp.num(rho)}"
    if not math.isnan(r_p) and r_p >= config.thresholds["normality_alpha"]:
        text += f"; not statistically significant, {sp.pvalue(r_p)}"
    return sp.sentence(text)


def _gap_sentence(r, rho) -> str:
    gap = config.thresholds["correlation_gap"]
    if math.isnan(r) or math.isnan(rho):
        return ""
    if abs(rho) - abs(r) > gap:
        return ("Rank correlation is clearly stronger than Pearson: the relationship is steady in direction "
                "but curved, or a few points pull the straight-line fit down.")
    if abs(r) - abs(rho) > gap:
        return "Pearson is clearly stronger than rank correlation: a few extreme points may be driving it."
    return ""


def _spread_sentence(p, f) -> str:
    t = f.get("spread_trend", float("nan"))
    if math.isnan(t) or math.isnan(f["bp_p"]) or f["bp_p"] >= config.thresholds["normality_alpha"]:
        return ""
    if t >= 0.2:
        return f"Spread around the trend widens as {p['x_name']} grows."
    if t <= -0.2:
        return f"Spread around the trend narrows as {p['x_name']} grows."
    return "Spread around the trend is uneven."


def _curve_sentence(f) -> str:
    gain = f["r2_quadratic"] - f["r2"]
    if math.isnan(gain) or gain < config.thresholds["curve_r2_gain"]:
        return ""
    convex = f["quadratic_coef"] > 0
    if f["slope"] < 0:
        shape = "falling fast at first, then levelling off" if convex else "falling slowly at first, then faster"
    else:
        shape = "rising slowly at first, then faster" if convex else "rising fast at first, then levelling off"
    return (f"A curve fits better than a straight line, {shape}: R-squared rises from {sp.num(f['r2'])} to "
            f"{sp.num(f['r2_quadratic'])} with a squared term.")


def _maybe_plot(res, plot, kind, **kw):
    if plot:
        from ..plotting import draw

        res.figure = draw(kind, res.title, **kw)
    return res


_REL_GLOSSARY = {
    "pearson": ("Pearson's r measures how close the points are to a straight line, from minus 1 to 1. "
                "0 means no straight-line relationship. It is sensitive to extreme points."),
    "spearman": ("Spearman's rank correlation compares the order of the values instead of the values. It "
                 "measures whether one column tends to rise as the other rises, in a straight line or not, "
                 "and is less affected by extreme points."),
    "correlation bands": ("Bands for the size of a correlation, Evans 1996: 0.8 or more very strong, 0.6 strong, "
                          "0.4 moderate, 0.2 weak, below 0.2 very weak. Change them in spl.config.thresholds."),
    "p-value": ("The p-value is the chance of seeing a correlation at least this large if there were truly none. "
                "Below 0.05 is called statistically significant. With many rows, tiny correlations can be significant."),
}


# ----- scatter -----------------------------------------------------------------------

def scatter(data, x=None, y=None, *, x_name=None, y_name=None, level=None, plot=False):
    """Describe a scatter plot of y against x.

    ``spl.scatter(df, "x_col", "y_col")`` or ``spl.scatter(x_values, y_values)``.
    """
    p = _pair(data, x, y, x_name, y_name)
    xv, yv = p["x"], p["y"]
    n = len(xv)
    head = f"Scatter of {p['y_name']} against {p['x_name']}, {sp.plural(n, 'point')}{_dropped_phrase(p)}."
    if n < 3:
        return build("scatter", f"{p['y_name']} vs {p['x_name']}", {"n": n}, [("brief", head), ("brief", "Too few points to describe.")], level=level)
    constant = np.ptp(xv) == 0 or np.ptp(yv) == 0
    if constant:
        r = r_p = rho = rho_p = float("nan")
    else:
        pr = stats.pearsonr(xv, yv)
        sr = stats.spearmanr(xv, yv)
        r, r_p, rho, rho_p = float(pr[0]), float(pr[1]), float(sr[0]), float(sr[1])  # index form works on every SciPy version
    f = _fit(xv, yv) if not constant else None
    L = [("brief", head), ("brief", _relationship_sentence(r, r_p, rho))]
    if f:
        L.append(("brief", _gap_sentence(r, rho)))
        L.append(("brief", _spread_sentence(p, f)))
        apart = _apart_points(p, f)
        if len(apart):
            zlim = sp.num(config.thresholds["residual_z"])
            if len(apart) <= config.max_items:
                named = sp.join([_point(p, i) for i in apart])
                L.append(("brief", f"{sp.plural(len(apart), 'point stands', 'points stand')} apart, more than {zlim} standard deviations from the trend: {named}."))
            else:
                far = sp.join([_point(p, i) for i in apart[: config.max_items]])
                L.append(("brief", f"{sp.integer(len(apart))} points, {sp.pct(len(apart) / n)}, lie more than {zlim} standard deviations "
                                   f"from the trend; farthest: {far}. See .apart for all."))
        L.append(("brief", _curve_sentence(f)))
        L.append(("standard", f"{p['x_name']} runs {sp.range_text(xv.min(), xv.max())}; {p['y_name']} runs {sp.range_text(yv.min(), yv.max())}."))
        L.append(("full", f"Pearson {sp.pvalue(r_p)}; Spearman {sp.pvalue(rho_p)}."))
        L.append(("full", f"Straight-line fit: slope {sp.num(f['slope'])}, R-squared {sp.num(f['r2'])}."))
    L = [(lv, t) for lv, t in L if t]
    facts = {"n": n, "n_dropped": p["n_dropped"], "pearson": r, "pearson_p": r_p, "spearman": rho,
             "spearman_p": rho_p, "band": rules.correlation_band(r), "direction": rules.direction(r)}
    extras = {}
    if f:
        facts.update({k: v for k, v in f.items() if not k.startswith("_")})
        apart = _apart_points(p, f)
        rows = p["index"][apart]
        extras["apart"] = p["frame"].loc[rows] if p["frame"] is not None else pd.DataFrame(
            {p["x_name"]: xv[apart], p["y_name"]: yv[apart]})
    advice = []
    if f and len(_apart_points(p, f)):
        advice.append("Check the points that stand apart: errors, or a different kind of case. Refit without them to see how much they move the line.")
    if f and _gap_sentence(r, rho):
        advice.append("When Pearson and Spearman disagree, prefer Spearman for describing the link, and try a log transform of a skewed column.")
    if f and _curve_sentence(f):
        advice.append("The link is curved: a squared term, a log transform or a tree-based model will capture it better than a straight line.")
    res = build("scatter", f"{p['y_name']} vs {p['x_name']}", facts, L,
                title=f"Scatter of {p['y_name']} against {p['x_name']}", level=level,
                glossary=_REL_GLOSSARY, advice=advice or ["Nothing in this relationship needs fixing."], extras=extras)
    return _maybe_plot(res, plot, "scatter", x=xv, y=yv, x_name=p["x_name"], y_name=p["y_name"])


# ----- regression --------------------------------------------------------------------

def regression(data, x=None, y=None, *, x_name=None, y_name=None, level=None, plot=False):
    """Describe a straight-line regression of y on x: slope, fit, and what the residuals show."""
    p = _pair(data, x, y, x_name, y_name)
    xv, yv = p["x"], p["y"]
    n = len(xv)
    name = f"{p['y_name']} on {p['x_name']}"
    if n < 3 or np.ptp(xv) == 0:
        return build("regression", name, {"n": n},
                     [("brief", f"Linear fit of {name}: needs at least 3 points and more than one value of {p['x_name']}.")], level=level)
    f = _fit(xv, yv)
    band = rules.r2_band(f["r2"])
    sign = "plus" if f["slope"] >= 0 else "minus"
    L = [
        ("brief", f"Linear fit of {name}, {sp.plural(n, 'point')}{_dropped_phrase(p)}."),
        ("brief", f"{p['y_name']} is about {sp.num(f['intercept'])} {sign} {sp.num(abs(f['slope']))} times {p['x_name']}."),
        ("brief", f"Slope {sp.num(f['slope'])}: each 1 unit more of {p['x_name']} goes with {sp.num(abs(f['slope']))} "
                  f"{'more' if f['slope'] >= 0 else 'less'} {p['y_name']}."),
        ("brief", f"R-squared {sp.num(f['r2'])}, {band} fit: the line explains {sp.pct(f['r2'])} of the variation in {p['y_name']}."),
    ]
    if f["slope_p"] >= config.thresholds["normality_alpha"]:
        L.append(("brief", f"The slope is not statistically significant, {sp.pvalue(f['slope_p'])}."))
    if not math.isnan(f["bp_p"]) and f["bp_p"] < config.thresholds["normality_alpha"]:
        direction = "grows" if f["spread_trend"] > 0 else "shrinks"
        L.append(("brief", f"Residual spread {direction} with {p['x_name']}, Breusch-Pagan {sp.pvalue(f['bp_p'])}: heteroscedastic."))
    else:
        L.append(("brief", f"Residual spread is steady, Breusch-Pagan {sp.pvalue(f['bp_p'])}."))
    L.append(("standard", _curve_sentence(f)))
    apart = _apart_points(p, f)
    if len(apart):
        L.append(("standard", f"{sp.plural(len(apart), 'residual')} beyond {sp.num(config.thresholds['residual_z'])} standard deviations: "
                              f"{sp.capped([_point(p, i) for i in apart], where='.apart')}."))
    cooks = f["_cooks"]
    influential = np.where(cooks > 4 / n)[0]
    if len(influential):
        top = influential[np.argsort(-cooks[influential])]
        L.append(("standard", f"{sp.plural(len(influential), 'influential point')} by Cook's distance above 4 over n; strongest: "
                              f"{sp.capped([_point(p, i) for i in top], where='.influential')}."))
    L.append(("full", f"Slope standard error {sp.num(f['slope_stderr'])}, {sp.pvalue(f['slope_p'])}. Residual standard deviation {sp.num(f['residual_sd'])}."))
    resid = f["_resid"]
    if 3 <= n <= config.thresholds["shapiro_max_n"] and np.std(resid) > 0:
        sp_p = float(stats.shapiro(resid).pvalue)
        L.append(("full", f"Residuals, Shapiro-Wilk {sp.pvalue(sp_p)}: {rules.normal_verdict(sp_p)}."))
    L = [(lv, t) for lv, t in L if t]
    facts = {"n": n, "n_dropped": p["n_dropped"], **{k: v for k, v in f.items() if not k.startswith("_")},
             "fit": band, "n_influential": int(len(influential))}
    frame_rows = lambda idx: (p["frame"].loc[p["index"][idx]] if p["frame"] is not None
                              else pd.DataFrame({p["x_name"]: xv[idx], p["y_name"]: yv[idx]}))
    advice = []
    if facts["bp_p"] < config.thresholds["normality_alpha"]:
        advice.append(f"Uneven residual spread: try a log transform of {p['y_name']}, or use robust standard errors before trusting p-values.")
    if _curve_sentence(f):
        advice.append(f"The relationship is curved: add a squared term of {p['x_name']}, or transform it.")
    if len(influential):
        advice.append("Refit without the most influential points and compare the slope; if it moves a lot, report both.")
    if band == "weak":
        advice.append(f"A weak fit: {p['x_name']} alone explains little of {p['y_name']}. Add other predictors.")
    gloss = {
        "slope": f"The slope is how much {p['y_name']} changes, on average, for each 1 unit more of {p['x_name']}.",
        "r-squared": ("R-squared is the share of the variation in the outcome that the line explains, from 0 to 1. "
                      f"Bands used: below {sp.num(config.thresholds['r2']['moderate'])} weak, below "
                      f"{sp.num(config.thresholds['r2']['strong'])} moderate, above that strong. What counts as good depends on the field."),
        "heteroscedastic": ("Heteroscedastic means the residual spread is not the same everywhere, for example wider "
                            "for large values. The Breusch-Pagan test checks this; p below 0.05 means uneven spread."),
        "cook's distance": ("Cook's distance measures how much the fitted line would move if one point were removed. "
                            "Points above 4 divided by the number of points are called influential."),
        **_REL_GLOSSARY,
    }
    res = build("regression", name, facts, L, title=f"Linear fit of {name}", level=level, glossary=gloss,
                advice=advice or ["The straight-line fit shows no warning signs."],
                extras={"apart": frame_rows(apart), "influential": frame_rows(influential),
                        "residuals": pd.Series(resid, index=p["index"], name="residual")})
    return _maybe_plot(res, plot, "regression", x=xv, y=yv, slope=f["slope"], intercept=f["intercept"],
                       x_name=p["x_name"], y_name=p["y_name"])


# ----- correlation matrix ------------------------------------------------------------

def corr(df, *, method="pearson", target=None, columns=None, level=None, plot=False):
    """Describe a correlation matrix (heatmap) of the numeric columns of a DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("corr needs a pandas DataFrame.")
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError("method must be pearson, spearman or kendall.")
    data = df[columns] if columns is not None else df
    num = data.select_dtypes(include="number").select_dtypes(exclude="bool")
    if target is not None and target not in num.columns:
        raise SpeechKeyError(f"{target!r} is not a numeric column of this DataFrame.")
    constant = [c for c in num.columns if num[c].nunique(dropna=True) <= 1]
    num = num.drop(columns=constant)
    if num.shape[1] < 2:
        return build("corr", "matrix", {"n_columns": num.shape[1]},
                     [("brief", "A correlation matrix needs at least two numeric columns that are not constant.")], level=level)
    m = num.corr(method=method)
    cols = list(m.columns)
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = float(m.loc[a, b])
            rows.append({"a": a, "b": b, "r": r, "abs": abs(r), "band": rules.correlation_band(r)})
    pairs = pd.DataFrame(rows).sort_values("abs", ascending=False).reset_index(drop=True)
    t = config.thresholds
    label = method.capitalize()

    def pair_text(row):
        return f"{row['a']} and {row['b']} {sp.num(row['r'])}"

    L = [("brief", f"Correlation matrix, {label}, {sp.plural(len(cols), 'numeric column')}, {sp.plural(len(pairs), 'pair')}.")]
    strong = pairs[pairs["abs"] >= 0.6]
    if target is None:
        if len(strong):
            very = int((pairs["abs"] >= 0.8).sum())
            lead = f"{sp.plural(len(strong), 'pair')} strong or very strong, {sp.integer(very)} of them very strong"
            L.append(("brief", f"{lead}: {sp.capped([pair_text(r) for _, r in strong.iterrows()], where='.pairs')}."))
        else:
            top = pairs.iloc[0]
            L.append(("brief", f"No pair is strong; the largest is {pair_text(top)}, {top['band']}."))
        neg = pairs[pairs["r"] < 0]
        if len(neg) and neg.iloc[0]["abs"] >= 0.4:
            L.append(("brief", f"Strongest negative: {pair_text(neg.iloc[0])}, {neg.iloc[0]['band']}."))
        elif len(neg) == 0 or neg.iloc[0]["abs"] < 0.2:
            L.append(("brief", "No notable negative pairs."))
    else:
        with_t = m[target].drop(target).sort_values(key=np.abs, ascending=False)
        named = sp.capped([f"{k} {sp.num(v)}" for k, v in with_t.items()], where=".with_target")
        L.append(("brief", f"Strongest with {target}: {named}."))
        L.append(("brief", f"Weakest with {target}: {with_t.index[-1]} {sp.num(with_t.iloc[-1])}."))
        others = pairs[(pairs["a"] != target) & (pairs["b"] != target)]
        multi_t = others[others["abs"] >= t["multicollinearity"]]
        if len(multi_t):
            L.append(("brief", f"Multicollinear predictors, at least {sp.num(t['multicollinearity'])}: "
                               f"{sp.capped([pair_text(r) for _, r in multi_t.iterrows()], where='.multicollinear')}."))
    counts = pairs["band"].value_counts()
    order = ["very strong", "strong", "moderate", "weak", "very weak"]
    L.append(("standard", "Pairs by band: " + sp.join([f"{sp.integer(counts.get(b, 0))} {b}" for b in order]) + "."))
    multi = pairs[pairs["abs"] >= t["multicollinearity"]]
    if target is None and len(multi):
        L.append(("standard", f"Possible multicollinearity, {sp.num(t['multicollinearity'])} or more: "
                              f"{sp.capped([pair_text(r) for _, r in multi.iterrows()], where='.multicollinear')}."))
    if constant:
        L.append(("standard", f"Left out because constant: {sp.join(constant)}."))
    shown = pairs.head(45)
    L.append(("full", "All pairs, largest first: " + "; ".join(pair_text(r) for _, r in shown.iterrows())
              + ("." if len(pairs) <= 45 else f"; and {len(pairs) - 45} more, see .pairs.")))
    facts = {"method": method, "n_columns": len(cols), "n_pairs": len(pairs), "constant_left_out": constant,
             "strongest_pair": (pairs.iloc[0]["a"], pairs.iloc[0]["b"], float(pairs.iloc[0]["r"]))}
    extras = {"matrix": m, "pairs": pairs.drop(columns="abs"), "multicollinear": multi.drop(columns="abs"),
              "pair": lambda a, b: float(m.loc[a, b])}
    if target is not None:
        with_t = m[target].drop(target).sort_values(key=np.abs, ascending=False)
        extras["with_target"] = with_t
        facts["target"] = target
    advice = []
    if len(multi):
        advice.append("Multicollinear pairs: keep one of each pair, combine them, or use ridge regression or PCA, "
                      "so coefficients stay stable. Tree models mind this less.")
    if target is not None:
        weak = [k for k, v in m[target].drop(target).items() if abs(v) < 0.2]
        if weak:
            advice.append(f"Very weak correlation with {target} for {sp.capped(weak)}. Correlation sees only straight-line "
                          "links, so check them with a tree model's feature importance before dropping them.")
    if method == "pearson":
        advice.append("For skewed columns or curved links, compare with method='spearman'.")
    res = build("corr", target or "matrix", facts, L, title=f"Correlation matrix, {label}", level=level,
                glossary=_REL_GLOSSARY, advice=advice, extras=extras)
    return _maybe_plot(res, plot, "corr", matrix=m)
