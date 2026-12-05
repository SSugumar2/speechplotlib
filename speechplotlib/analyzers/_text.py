"""Sentences, glossary entries and advice shared by the distribution charts."""

from __future__ import annotations

import math

from .. import rules
from .. import speech as sp
from ..config import config


def shape_sentence(s: dict, peaks: list[float] | None = None) -> str:
    if s["constant"]:
        return sp.sentence(f"every value is {sp.num(s['min'])}")
    shape = rules.skew_words(s["skewness"])
    if peaks is not None and len(peaks) >= 2:
        shape = f"{rules.modality(len(peaks))}, {shape}"
    return sp.sentence(f"{shape}, skewness {sp.num(s['skewness'])}")


def outlier_sentence(s: dict, values=None) -> str:
    """For example: ``61 high outliers above 340,000; largest 755,000.``"""
    lo_n, hi_n = s["n_low_outliers"], s["n_high_outliers"]
    if lo_n == 0 and hi_n == 0:
        return "No outliers by the 1.5 IQR rule."
    parts = []
    if hi_n and not lo_n:
        text = f"{sp.plural(hi_n, 'high outlier')} above {sp.num(s['upper_fence'])}"
        if values is not None:
            text += f"; largest {sp.num(values.max())}"
        return sp.sentence(text)
    if lo_n and not hi_n:
        text = f"{sp.plural(lo_n, 'low outlier')} below {sp.num(s['lower_fence'])}"
        if values is not None:
            text += f"; smallest {sp.num(values.min())}"
        return sp.sentence(text)
    parts.append(f"{sp.plural(lo_n, 'low outlier')} below {sp.num(s['lower_fence'])}")
    parts.append(f"{sp.integer(hi_n)} high above {sp.num(s['upper_fence'])}")
    return sp.sentence("; ".join(parts))


def peaks_sentence(peaks: list[float], flat: bool = False) -> str:
    if flat:
        return "Flat, no single peak: values are spread evenly across the middle."
    if not peaks:
        return "No clear peak."
    if len(peaks) == 1:
        return f"One peak near {sp.num(peaks[0])}."
    if len(peaks) == 2:
        return f"Bimodal: main peak near {sp.num(peaks[0])}, smaller peak near {sp.num(peaks[1])}."
    named = sp.capped([sp.num(p) for p in peaks], where=".peaks")
    return f"Multimodal, {len(peaks)} peaks, highest first: near {named}."


def tails_sentence(s: dict) -> str:
    if math.isnan(s["kurtosis"]):
        return ""
    return sp.sentence(f"{rules.kurtosis_words(s['kurtosis'])}, excess kurtosis {sp.num(s['kurtosis'])}")


def normality_sentence(nt: dict, n: int) -> str:
    if nt["normality_test"] is None:
        return ""
    text = f"{nt['normality_test']} {sp.pvalue(nt['normality_p'])}: {rules.normal_verdict(nt['normality_p'])}."
    if n > config.thresholds["shapiro_max_n"] and nt["normality_p"] < config.thresholds["normality_alpha"]:
        text += " With this many values, tests flag even small departures; judge by skewness and kurtosis too."
    return text


def small_sample_sentence(n: int) -> str:
    if 0 < n < config.thresholds["small_sample"]:
        return f"Small sample, {sp.plural(n, 'value')}, so the shape is uncertain."
    return ""


# ----- glossary --------------------------------------------------------------

def glossary(s: dict, extra: dict | None = None) -> dict[str, str]:
    t = config.thresholds
    sk, ku = t["skewness"], t["kurtosis"]
    g = {
        "skewness": (
            "Skewness measures how lopsided the values are. 0 means symmetric. Positive means a longer "
            "tail to the right, toward high values; negative means a longer tail to the left. "
            f"Bands used: size below {sp.num(sk['moderate'])} is roughly symmetric, "
            f"{sp.num(sk['moderate'])} to {sp.num(sk['high'])} moderately skewed, "
            f"{sp.num(sk['high'])} or more highly skewed. This is the bias-corrected sample skewness, "
            "the same as pandas skew. "
            f"This result: {sp.num(s['skewness'])}, {rules.skew_words(s['skewness'])}."
        ),
        "kurtosis": (
            "Excess kurtosis compares how heavy the tails are with a normal distribution, which scores 0. "
            "Positive means more extreme values than a normal distribution; negative means fewer. "
            f"Bands used: below minus {sp.num(abs(ku['light']))} light tails, up to {sp.num(ku['heavy'])} "
            f"close to normal, above {sp.num(ku['heavy'])} heavy, above {sp.num(ku['very_heavy'])} very heavy. "
            f"This result: {sp.num(s['kurtosis'])}, {rules.kurtosis_words(s['kurtosis'])}."
        ),
        "median": (
            "The median is the middle value: half the values are below it and half above. "
            "Unlike the mean, it is not pulled by outliers or a long tail. "
            f"This result: {sp.num(s['median'])}, against a mean of {sp.num(s['mean'])}."
        ),
        "mean": (
            "The mean is the average: the sum divided by the count. A long tail pulls it toward the tail. "
            f"This result: {sp.num(s['mean'])}."
        ),
        "standard deviation": (
            "The standard deviation is the typical distance of values from the mean, in the same unit as "
            f"the data. This result: {sp.num(s['std'])}."
        ),
        "quartiles": (
            "Quartiles cut the sorted values into four equal parts. The first quartile has 25% of values "
            "below it, the third quartile 75%. The middle half of the values lies between them. "
            f"This result: first quartile {sp.num(s['q1'])}, third quartile {sp.num(s['q3'])}."
        ),
        "iqr": (
            "The interquartile range, IQR, is the third quartile minus the first: the width of the middle "
            f"half of the values. This result: {sp.num(s['iqr'])}."
        ),
        "outliers": (
            f"Outliers here use Tukey's rule: values more than {sp.num(t['outlier_iqr'])} IQR below the first "
            f"quartile or above the third. Beyond {sp.num(t['extreme_iqr'])} IQR they are called extreme. "
            f"This result: fences at {sp.num(s['lower_fence'])} and {sp.num(s['upper_fence'])}, "
            f"{sp.plural(s['n_outliers'], 'outlier')}, {sp.integer(s['n_extreme'])} extreme. "
            "The outliers attribute holds the rows."
        ),
        "peaks": (
            "Peaks are the high points of a smoothed density curve, a kernel density estimate with Scott's "
            f"bandwidth. A peak counts when it rises at least {sp.pct(t['peak_prominence'])} of the highest "
            "peak above its surroundings. One peak is unimodal, two bimodal, more multimodal."
        ),
        "normality test": (
            f"Shapiro-Wilk is used up to {sp.integer(t['shapiro_max_n'])} values, D'Agostino-Pearson above. "
            f"A p-value below {sp.num(t['normality_alpha'])} means the data departs from a normal distribution. "
            "With large samples, tiny departures give small p-values, so read it with skewness and kurtosis."
        ),
    }
    if extra:
        g.update(extra)
    return g


# ----- advice ----------------------------------------------------------------

def numeric_advice(x, s: dict, n_missing: int, n_total: int, peaks=None) -> list[str]:
    from ._stats import transform_skew

    out: list[str] = []
    if s["n"] == 0:
        return ["No values to work with."]
    if s["constant"]:
        return ["Every value is the same, so this column carries no information for a model; it can be dropped."]
    band = rules.skew_band(s["skewness"])
    if band in ("moderate", "high"):
        fix = transform_skew(x, s["skewness"])
        if fix:
            name, new = fix
            out.append(f"Skewness {sp.num(s['skewness'])}: {name} brings it to {sp.num(new)}.")
        else:
            out.append(f"Skewness {sp.num(s['skewness'])}: a power transform may reduce it.")
    if s["n_outliers"]:
        caps = []
        if s["n_low_outliers"]:
            caps.append(sp.num(s["lower_fence"]))
        if s["n_high_outliers"]:
            caps.append(sp.num(s["upper_fence"]))
        out.append(
            f"{sp.plural(s['n_outliers'], 'outlier')}: check them before removing; they may be real. "
            "Tree-based models are less sensitive to them. For linear models, consider capping at "
            f"{sp.join(caps)}."
        )
    if n_missing:
        share = n_missing / n_total
        mband = rules.missing_band(share)
        if band != "symmetric":
            stat, why = "the median", ", since the data is skewed"
        else:
            stat, why = "the mean or median", ""
        if mband == "low":
            out.append(f"{sp.pct(share)} missing: filling the gaps with {stat} is usually enough{why}.")
        elif mband == "moderate":
            out.append(f"{sp.pct(share)} missing: fill the gaps with {stat}{why}, and add a column marking which rows were missing.")
        else:
            out.append(f"{sp.pct(share)} missing: consider dropping the column, or model the missingness itself.")
    if peaks is not None and len(peaks) >= 2:
        out.append(
            "More than one peak can mean mixed groups. Look for a column that separates them, "
            "then describe each group with by=."
        )
    if 0 < s["n"] < config.thresholds["small_sample"]:
        out.append("With so few values, collect more data before trusting the shape.")
    return out or ["Nothing stands out that needs fixing."]
