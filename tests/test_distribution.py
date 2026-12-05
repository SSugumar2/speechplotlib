import numpy as np
import pandas as pd
import pytest
from scipy import stats

import speechplotlib as spl
from speechplotlib import speech as sp


# ----- known shapes give the right labels ------------------------------------------

def test_normal_is_symmetric_unimodal_and_passes(shapes):
    h = spl.hist(shapes["normal"])
    assert "roughly symmetric" in h.text().lower()
    assert h.n_peaks == 1
    assert h.normality_p > 0.05
    assert "consistent with normal" in h.full()


def test_lognormal_is_highly_right_skewed(shapes):
    h = spl.hist(shapes["lognormal"])
    assert "highly right-skewed" in h.text().lower()
    assert h.n_high_outliers > 0
    assert "log transform" in h.advice()


def test_left_skew(shapes):
    h = spl.hist(shapes["left"])
    assert "left-skewed" in h.text().lower()


def test_bimodal_found_with_both_peaks(shapes):
    k = spl.kde(shapes["bimodal"])
    assert k.n_peaks == 2
    assert sorted(round(p) for p in k.peaks) == pytest.approx([20, 60], abs=2)
    assert "Bimodal" in k.text()


def test_edge_peak_of_exponential_is_found(shapes):
    k = spl.kde(shapes["exponential"])
    assert k.n_peaks == 1
    assert k.peaks[0] < 3


def test_uniform_has_light_tails(shapes):
    k = spl.kde(shapes["uniform"])
    assert "light tails" in k.text().lower()
    assert k.flat and "no single peak" in k.text()


def test_t3_has_heavy_tails_on_qq(shapes):
    q = spl.qq(shapes["student_t3"])
    assert "upper tail is longer" in q.text()
    assert "lower tail is longer" in q.text()


def test_qq_normal_follows_line(shapes):
    q = spl.qq(shapes["normal"])
    assert "follow the line closely" in q.text()


def test_qq_lognormal_tails(shapes):
    q = spl.qq(shapes["lognormal"])
    assert "upper tail is longer" in q.text()
    assert "lower tail is shorter" in q.text()


# ----- numbers match SciPy and pandas ------------------------------------------------

def test_numbers_match_reference_libraries(shapes):
    x = shapes["lognormal"]
    s = pd.Series(x)
    h = spl.hist(x)
    assert h.mean == pytest.approx(s.mean())
    assert h.median == pytest.approx(s.median())
    assert h.std == pytest.approx(s.std())
    assert h.q1 == pytest.approx(s.quantile(0.25))
    assert h.q3 == pytest.approx(s.quantile(0.75))
    assert h.skewness == pytest.approx(s.skew())
    assert h.kurtosis == pytest.approx(s.kurt())
    assert h.normality_p == pytest.approx(stats.shapiro(x).pvalue)
    iqr = h.q3 - h.q1
    manual = int(((x < h.q1 - 1.5 * iqr) | (x > h.q3 + 1.5 * iqr)).sum())
    assert h.n_outliers == manual
    assert len(h.outliers) == manual


def test_text_states_the_stored_numbers(shapes):
    h = spl.hist(shapes["lognormal"])
    text = h.text()
    for key in ["median", "mean", "q1", "q3", "skewness"]:
        assert sp.num(getattr(h, key)) in text


def test_bins_sum_to_n(shapes):
    h = spl.hist(shapes["normal"])
    assert sum(c for _, _, c in h.bins) == len(shapes["normal"])


def test_ecdf_follow_up_questions(shapes):
    x = shapes["normal"]
    e = spl.ecdf(x)
    assert e.at(np.median(x)) == pytest.approx(0.5, abs=0.001)
    assert e.quantile(0.9) == pytest.approx(np.percentile(x, 90))


def test_box_whiskers_inside_fences(shapes):
    b = spl.box(shapes["lognormal"])
    assert b.lower_fence <= b.whisker_low <= b.q1
    assert b.q3 <= b.whisker_high <= b.upper_fence


# ----- input handling and edge cases ---------------------------------------------

def test_missing_and_infinite_values_are_counted():
    s = pd.Series([1.0, 2.0, np.nan, np.inf, 3.0, 4.0, 5.0], name="v")
    h = spl.hist(s)
    assert h.n == 5 and h.n_missing == 2
    assert "2 missing" in h.text() and "1 infinite" in h.text()


def test_constant_column():
    h = spl.hist([7, 7, 7, 7])
    assert "Every value is 7" in h.text()
    assert "no information" in h.advice()


def test_empty_column():
    h = spl.hist(pd.Series([np.nan, np.nan], name="empty"))
    assert "No numeric values" in h.text()


def test_small_sample_is_hedged():
    h = spl.hist([1, 2, 3, 4, 5, 6, 8, 9, 12, 20])
    assert "Small sample" in h.text()


def test_text_column_is_refused():
    with pytest.raises(TypeError, match="not numeric"):
        spl.hist(pd.Series(["a", "b"], name="letters"))


def test_dataframe_needs_column():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="Pass the column"):
        spl.hist(df)


def test_grouped_box_and_ties():
    df = pd.DataFrame({"v": [1, 2, 3, 4, 1, 2, 3, 4], "g": list("aaaabbbb")})
    b = df.spl.box("v", by="g")
    assert "same median" in b.text()
    assert list(b.groups.index) == ["a", "b"]


def test_grouped_box_orders_medians():
    df = pd.DataFrame({"v": [1, 2, 3, 10, 11, 12], "g": list("aaabbb")})
    b = df.spl.box("v", by="g")
    assert "Highest median: g b at 11" in b.text()
    assert "Kruskal-Wallis" in b.full()


# ----- result object, levels, session, accessor and haptic variables --------------

def test_levels_grow(shapes):
    h = spl.hist(shapes["normal"])
    assert len(h.text("brief")) < len(h.detail()) < len(h.full())


def test_session_and_get(shapes):
    df = pd.DataFrame({"x": shapes["normal"]})
    df.spl.hist("x")
    df.spl.box("x")
    assert spl.session.list() == ["hist:x", "box:x"]
    assert spl.get("hist:x").kind == "hist"
    assert spl.last.kind == "box"


def test_session_save(tmp_path, shapes):
    spl.hist(pd.Series(shapes["normal"], name="x"))
    path = spl.session.save(tmp_path / "notes.md")
    assert "Histogram of x" in path.read_text()


def test_haptic_variable(shapes):
    df = pd.DataFrame({"price": shapes["lognormal"]})
    v = spl.var(df, "price")
    assert v.median == pytest.approx(np.median(shapes["lognormal"]))
    h = v.hist()
    assert h.name == "price"
    assert "Haptic variable price" in repr(v)


def test_explain_lists_terms(shapes):
    h = spl.hist(shapes["normal"])
    assert "skewness" in h.explain()
    assert "Tukey" in h.explain("outliers")
    assert "No entry" in h.explain("nonsense")


def test_unknown_attribute_message(shapes):
    h = spl.hist(shapes["normal"])
    with pytest.raises(AttributeError, match="Available"):
        h.nonsense


def test_autoprint(capsys, shapes):
    spl.config.autoprint = True
    spl.hist(pd.Series(shapes["normal"], name="x"))
    assert "Histogram of x" in capsys.readouterr().out


def test_plot_option_draws_every_chart(shapes):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame({"v": shapes["lognormal"][:300], "g": ["a", "b", "c"] * 100})
    results = [
        df.spl.hist("v", plot=True), df.spl.kde("v", plot=True), df.spl.box("v", plot=True),
        df.spl.box("v", by="g", plot=True), df.spl.violin("v", plot=True),
        df.spl.violin("v", by="g", plot=True), df.spl.qq("v", plot=True), df.spl.ecdf("v", plot=True),
    ]
    for r in results:
        assert r.figure is not None, r.kind
    plt.close("all")
