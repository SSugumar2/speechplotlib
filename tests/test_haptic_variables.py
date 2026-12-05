import numpy as np
import pandas as pd
import pytest

import speechplotlib as spl


@pytest.fixture
def df(rng):
    n = 300
    carat = rng.uniform(0.2, 3, n)
    return pd.DataFrame({
        "carat": carat,
        "price": 4000 * carat + rng.normal(0, 500, n),
        "cut": rng.choice(["Ideal", "Premium", "Good"], n, p=[0.5, 0.3, 0.2]),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    })


def test_numeric_numbers_match_pandas(df):
    v = spl.var(df, "price")
    assert v.kind == "numeric"
    assert v.median == pytest.approx(df.price.median())
    assert v.mean == pytest.approx(df.price.mean())
    assert v.skewness == pytest.approx(df.price.skew())
    assert v.percentile(90) == pytest.approx(np.percentile(df.price, 90))
    assert v.share_below(v.median) == pytest.approx(0.5, abs=0.01)
    assert v.n == 300 and v.missing == 0


def test_numbers_print_nothing(df, capsys):
    spl.config.autoprint = True
    v = spl.var(df, "price")
    _ = v.median, v.skewness, v.n_outliers
    assert capsys.readouterr().out == ""


def test_charts_from_a_variable(df):
    v = spl.var(df, "price")
    assert v.hist().kind == "hist"
    assert v.box(by="cut").kind == "box"
    assert v.vs("carat").kind == "scatter"
    assert v.vs("carat", kind="regression").name == "price on carat"
    assert v.line(x="date").kind == "line"
    assert spl.session.list()[-1] == "line:price"


def test_vs_another_variable(df):
    price, carat = spl.var(df, "price"), spl.var(df, "carat")
    s = price.vs(carat)
    assert s.name == "price vs carat"


def test_category_variable(df):
    cut = spl.var(df, "cut")
    assert cut.kind == "category"
    assert cut.top == "Ideal"
    assert cut.n_categories == 3
    assert cut.counts.sum() == 300
    assert cut.bar().kind == "bar"
    assert "categories" in repr(cut)
    with pytest.raises(TypeError, match="holds categories, so it cannot give"):
        cut.median
    with pytest.raises(TypeError, match="holds numbers"):
        spl.var(df, "price").bar()


def test_summary_and_questions(df):
    v = spl.var(df, "price")
    assert v.summary().startswith("price: numbers, 300 values, none missing.")
    assert "vs(other)" in v.questions()
    assert "bar()" in spl.var(df, "cut").questions()


def test_from_series_and_list():
    v = spl.var(pd.Series([1.0, 2.0, 3.0, np.nan], name="s"))
    assert v.n == 3 and v.missing == 1 and v.name == "s"
    w = spl.var([5, 6, 7, 8], name="scores")
    assert w.name == "scores"
    assert w.hist().name == "scores"
    with pytest.raises(TypeError, match="by= needs"):
        w.box(by="x")


def test_helpful_errors(df):
    with pytest.raises(ValueError, match="Pass the column"):
        spl.var(df)
    with pytest.raises(KeyError, match="No column named"):
        spl.var(df, "nope")


def test_accessor_var(df):
    assert df.spl.var("price").median == pytest.approx(df.price.median())
    assert df["price"].spl.var().n == 300
