"""Line charts and time series: trend, growth, peaks, seasonality and unusual points."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .. import speech as sp
from ..config import config
from ..result import build
from ..errors import SpeechKeyError

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# frequency name, seasonal lag, word for one step
_FREQ = {"yearly": (None, "year"), "quarterly": (4, "quarter"), "monthly": (12, "month"),
         "weekly": (52, "week"), "daily": (7, "day"), "hourly": (24, "hour")}


def _frequency(idx: pd.DatetimeIndex) -> str | None:
    """Name the spacing of the dates from the typical gap between them.

    This works the same on every pandas version (pd.infer_freq changes its return type in
    pandas 4) and also handles gaps such as weekends in business-day data.
    """
    if len(idx) < 3:
        return None
    # Convert to seconds explicitly: pandas may store dates in nanoseconds or microseconds.
    seconds = np.diff(idx.values.astype("datetime64[s]")).astype("int64")
    days = float(np.median(seconds)) / 86400
    for name, lo, hi in (("hourly", 0.03, 0.06), ("daily", 0.9, 1.1), ("weekly", 6.5, 7.5),
                         ("monthly", 27, 32), ("quarterly", 88, 93), ("yearly", 360, 370)):
        if lo <= days <= hi:
            return name
    return None


def _when(t, freq: str | None) -> str:
    """A point on the x axis in words."""
    if isinstance(t, pd.Timestamp):
        if freq == "yearly":
            return f"{t.year}"
        if freq == "quarterly":
            return f"quarter {t.quarter} of {t.year}"
        if freq == "monthly":
            return f"{_MONTHS[t.month - 1]} {t.year}"
        if freq == "hourly":
            return f"{t.day} {_MONTHS[t.month - 1]} {t.year}, {t.hour}:{t.minute:02d}"
        return f"{t.day} {_MONTHS[t.month - 1]} {t.year}"
    if isinstance(t, (int, float, np.integer, np.floating)):
        return sp.num(t)
    return str(t)


def _mann_kendall(y: np.ndarray):
    """Trend test: Kendall's tau between time order and value (the Mann-Kendall test), with Sen's slope."""
    n = len(y)
    t = np.arange(n)
    tau, p = stats.kendalltau(t, y)
    if n > 3000:  # Sen's slope on an evenly spaced subsample keeps memory small
        keep = np.linspace(0, n - 1, 3000).round().astype(int)
        sen = stats.theilslopes(y[keep], t[keep])[0]
    else:
        sen = stats.theilslopes(y, t)[0]
    return float(tau), float(p), float(sen)


def _maybe_plot(res, plot, kind, **kw):
    if plot:
        from ..plotting import draw

        res.figure = draw(kind, res.title, **kw)
    return res


def line(data, y=None, x=None, *, name=None, level=None, plot=False):
    """Describe a line chart or time series of one column.

    ``df.spl.line("sales", x="date")`` uses the date column as the x axis. Without ``x``,
    a DatetimeIndex is used if the DataFrame or Series has one, otherwise the row order.
    """
    if isinstance(data, pd.DataFrame):
        if y is None:
            raise ValueError("Pass the column to follow, for example df.spl.line(\"sales\", x=\"date\").")
        if y not in data.columns:
            raise SpeechKeyError(f"No column named {y!r}.")
        ys = data[y]
        if x is not None:
            if x not in data.columns:
                raise SpeechKeyError(f"No column named {x!r}.")
            xs = data[x]
            x_name = str(x)
        else:
            xs = pd.Series(data.index, index=data.index)
            x_name = str(data.index.name) if data.index.name else "position"
        y_name = name or str(y)
    else:
        ys = data if isinstance(data, pd.Series) else pd.Series(np.asarray(data).ravel())
        xs = pd.Series(ys.index, index=ys.index) if x is None else pd.Series(np.asarray(x), index=ys.index)
        x_name = str(ys.index.name) if x is None and ys.index.name else ("x" if x is not None else "position")
        y_name = name or (str(ys.name) if ys.name is not None else "values")

    ys = pd.to_numeric(ys, errors="coerce").astype(float)
    # Turn date-like x values into timestamps.
    if not pd.api.types.is_datetime64_any_dtype(xs) and xs.dtype == object:
        parsed = pd.to_datetime(xs, errors="coerce")
        if parsed.notna().mean() > 0.9:
            xs = parsed
    is_time = pd.api.types.is_datetime64_any_dtype(xs)
    frame = pd.DataFrame({"x": xs.to_numpy(), "y": ys.to_numpy()})
    n_total = len(frame)
    frame = frame.dropna()
    n_missing = n_total - len(frame)
    if is_time or pd.api.types.is_numeric_dtype(frame["x"]):
        frame = frame.sort_values("x", kind="mergesort")
    frame = frame.reset_index(drop=True)
    n = len(frame)
    if n < 3:
        return build("line", y_name, {"n": n}, [("brief", f"Line of {y_name}: too few points to describe, {sp.integer(n)}.")], level=level)

    yv = frame["y"].to_numpy()
    xv = frame["x"]
    freq = _frequency(pd.DatetimeIndex(xv)) if is_time else None
    when = lambda i: _when(xv.iloc[i], freq)
    t = config.thresholds

    tau, mk_p, sen = _mann_kendall(yv)
    start, end = yv[0], yv[-1]
    change = end - start
    pct_change = change / abs(start) if start != 0 else float("nan")
    if mk_p < t["normality_alpha"]:
        direction = "rising" if tau > 0 else "falling"
    else:
        direction = "no clear"

    # Growth per year (time) or per step, from first to last value, only for positive values.
    growth = float("nan")
    growth_unit = None
    if start > 0 and end > 0:
        if is_time:
            years = (xv.iloc[-1] - xv.iloc[0]).days / 365.25
            if years >= 1.5:
                growth, growth_unit = (end / start) ** (1 / years) - 1, "a year"
        if growth_unit is None:
            unit = _FREQ[freq][1] if freq else "step"
            growth, growth_unit = (end / start) ** (1 / (n - 1)) - 1, f"per {unit}"

    # Seasonality: autocorrelation at the seasonal lag after removing a moving-average trend.
    season = {"seasonal": False}
    lag = _FREQ[freq][0] if freq else None
    detrended = None
    if lag and n >= 2 * lag + 2:
        trend = pd.Series(yv).rolling(lag, center=True, min_periods=lag).mean()
        detrended = (pd.Series(yv) - trend).to_numpy()
        ok = ~np.isnan(detrended)
        d = detrended[ok]
        if len(d) > lag + 2 and np.std(d) > 0:
            acf = float(np.corrcoef(d[:-lag], d[lag:])[0, 1])
            season["acf"] = acf
            if acf >= t["seasonality_acf"]:
                pos = pd.DatetimeIndex(xv)[ok]
                if freq == "monthly":
                    key, names = pos.month, lambda k: _MONTHS[k - 1]
                elif freq == "daily":
                    key, names = pos.day_of_week, lambda k: _DAYS[k]
                elif freq == "quarterly":
                    key, names = pos.quarter, lambda k: f"quarter {k}"
                elif freq == "hourly":
                    key, names = pos.hour, lambda k: f"{k}:00"
                else:
                    key, names = pos.isocalendar().week.to_numpy(), lambda k: f"week {k}"
                profile = pd.Series(d).groupby(np.asarray(key)).mean().sort_values(ascending=False)
                season.update(seasonal=True, high=[names(k) for k in profile.index[:2]],
                              low=[names(k) for k in profile.index[-1:]], profile={str(names(k)): float(v) for k, v in profile.items()})
    if detrended is None:
        w = max(3, n // 10)
        trend = pd.Series(yv).rolling(w, center=True, min_periods=1).mean()
        detrended = (pd.Series(yv) - trend).to_numpy()
    d = detrended[~np.isnan(detrended)]
    third = len(d) // 3
    swing = float("nan")
    if third >= 4:
        a, b = np.std(d[:third]), np.std(d[-third:])
        swing = float(b / a) if a > 0 else float("nan")

    # Biggest single steps.
    steps = np.diff(yv)
    up, down = int(np.argmax(steps)), int(np.argmin(steps))
    # Unusual points: what is left after removing the trend and the seasonal pattern,
    # measured against the local spread, so growing seasonal swings are not flagged.
    rest = pd.Series(detrended)
    if season.get("seasonal"):
        pos_key = {"monthly": pd.DatetimeIndex(xv).month, "daily": pd.DatetimeIndex(xv).day_of_week,
                   "quarterly": pd.DatetimeIndex(xv).quarter, "hourly": pd.DatetimeIndex(xv).hour}.get(freq)
        if pos_key is not None:
            keyed = pd.Series(np.asarray(pos_key))
            rest = rest - rest.groupby(keyed).transform("mean")
    w = max(2 * (lag or 0), n // 10, 10)
    centre = rest.rolling(w, center=True, min_periods=5).median()
    mad = (rest - centre).abs().rolling(w, center=True, min_periods=5).median() * 1.4826
    z = ((rest - centre) / mad.replace(0, np.nan)).to_numpy()
    z = np.nan_to_num(z, nan=0.0)
    unusual = np.where(np.abs(z) > t["anomaly_z"])[0]
    hi_i, lo_i = int(np.argmax(yv)), int(np.argmin(yv))

    span = f"{when(0)} to {when(n - 1)}"
    head = f"{freq.capitalize() + ' ' if freq else ''}{y_name}{' over ' + x_name if not is_time and x_name != 'position' else ''}, {span}, {sp.plural(n, 'point')}"
    if n_missing:
        head += f", {sp.integer(n_missing)} missing"
    L = [("brief", head + ".")]
    move = f"from {sp.num(start)} to {sp.num(end)}"
    if not math.isnan(pct_change) and start > 0:
        move += f", {'up' if change >= 0 else 'down'} {sp.pct(abs(pct_change))}"
    if growth_unit and not math.isnan(growth) and direction != "no clear":
        move += f", about {sp.pct(growth)} {growth_unit} on average"
    if direction == "no clear":
        L.append(("brief", f"No clear trend, Mann-Kendall {sp.pvalue(mk_p)}; it goes {move}."))
    else:
        L.append(("brief", f"{direction.capitalize()} trend, {move}."))
    if season.get("seasonal"):
        period = {"monthly": "Yearly", "daily": "Weekly", "quarterly": "Yearly", "hourly": "Daily", "weekly": "Yearly"}[freq]
        L.append(("brief", f"{period} seasonality: highest in {sp.join(season['high'])}, lowest in {sp.join(season['low'])}."))
    if not math.isnan(swing):
        if swing >= t["volatility_ratio"]:
            L.append(("brief", "Swings grow over time."))
        elif swing <= 1 / t["volatility_ratio"]:
            L.append(("brief", "Swings shrink over time."))
    L.append(("brief", f"Highest {sp.num(yv[hi_i])} in {when(hi_i)}; lowest {sp.num(yv[lo_i])} in {when(lo_i)}."))
    L.append(("standard", f"Largest rise: {sp.num(steps[up])}, from {when(up)} to {when(up + 1)}. "
                          f"Largest fall: {sp.num(abs(steps[down]))}, from {when(down)} to {when(down + 1)}."))
    step_word = _FREQ[freq][1] if freq else "step"
    L.append(("standard", f"Typical change {sp.num(sen)} per {step_word}, Sen's slope; Mann-Kendall {sp.pvalue(mk_p)}."))
    if len(unusual):
        named = sp.capped([f"{when(i)} at {sp.num(yv[i])}" for i in unusual], where=".unusual")
        L.append(("standard", f"{sp.plural(len(unusual), 'unusual point')}, far from the local pattern: {named}."))
    if "acf" in season:
        L.append(("full", f"Autocorrelation at a lag of {lag} {step_word}s after removing the trend: {sp.num(season['acf'])}."))
    if not math.isnan(swing):
        L.append(("full", f"Spread of the last third against the first third: {sp.num(swing)} times."))
    L = [(lv, txt) for lv, txt in L if txt]

    facts = {"n": n, "n_missing": n_missing, "start": float(start), "end": float(end), "change": float(change),
             "pct_change": float(pct_change), "trend": direction, "mann_kendall_tau": tau, "mann_kendall_p": mk_p,
             "sens_slope": sen, "growth": float(growth), "growth_unit": growth_unit, "frequency": freq,
             "highest": float(yv[hi_i]), "highest_at": xv.iloc[hi_i], "lowest": float(yv[lo_i]), "lowest_at": xv.iloc[lo_i],
             "seasonal": season.get("seasonal", False), "seasonal_acf": season.get("acf", float("nan")),
             "swing_ratio": swing, "n_unusual": int(len(unusual))}
    if season.get("seasonal"):
        facts["seasonal_profile"] = season["profile"]
    advice = []
    if direction != "no clear":
        advice.append("The series has a trend: models that assume a steady level, such as plain ARIMA without differencing, need it removed first.")
    if season.get("seasonal"):
        advice.append("Seasonality is strong: use a seasonal model, or add month or weekday as a feature.")
    if not math.isnan(swing) and swing >= t["volatility_ratio"]:
        advice.append("Swings grow with the level: a log transform usually makes them steady.")
    if len(unusual):
        advice.append("Check the unusual points: real events, or data errors.")
    if not is_time and x is None:
        advice.append("No dates were given, so the row order was used. Pass x= with a date column for dates in the description.")
    gloss = {
        "mann-kendall": ("The Mann-Kendall test checks whether values tend to go up or down over time, without assuming a "
                         "straight line. p below 0.05 means a trend."),
        "sen's slope": "Sen's slope is the median change per step across all pairs of points; extreme points barely move it.",
        "seasonality": ("Seasonality is a pattern that repeats each year, week or day. It is called seasonal when the "
                        f"autocorrelation at the seasonal lag, after removing the trend, is at least {sp.num(t['seasonality_acf'])}."),
        "growth": "Average growth is the steady rate that would take the first value to the last value over the same time.",
        "unusual points": ("A point is unusual when, after removing the trend and any seasonal pattern, it is more than "
                           f"{sp.num(t['anomaly_z'])} robust standard deviations from its neighbours, measured with the "
                           "local median and median absolute deviation."),
    }
    res = build("line", y_name, facts, L, title=f"Line chart of {y_name}", level=level, glossary=gloss,
                advice=advice or ["Nothing in this series needs fixing."],
                extras={"unusual": frame.iloc[unusual].rename(columns={"x": x_name, "y": y_name}),
                        "points": frame.rename(columns={"x": x_name, "y": y_name})})
    return _maybe_plot(res, plot, "line", x=xv.to_numpy(), y=yv, x_name=x_name, y_name=y_name)
