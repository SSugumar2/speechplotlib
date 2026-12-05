import numpy as np
import pandas as pd
import pytest
from scipy import stats

import speechplotlib as spl


@pytest.fixture
def linear(rng):
    x = rng.uniform(0, 10, 400)
    y = 3 + 2 * x + rng.normal(0, 1, 400)
    return pd.DataFrame({"x": x, "y": y})


# ----- scatter -------------------------------------------------------------------------

def test_scatter_numbers_match_scipy(linear):
    s = linear.spl.scatter("x", "y")
    assert s.pearson == pytest.approx(stats.pearsonr(linear.x, linear.y)[0])
    assert s.spearman == pytest.approx(stats.spearmanr(linear.x, linear.y)[0])
    assert s.band == "very strong" and s.direction == "positive"
    assert "Very strong positive relationship" in s.text()


def test_scatter_no_relationship(rng):
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    s = df.spl.scatter("a", "b")
    assert "No clear linear relationship" in s.text()


def test_scatter_drops_missing_pairs():
    df = pd.DataFrame({"x": [1, 2, 3, np.nan, 5, 6], "y": [2, 4, 6, 8, np.nan, 12.5]})
    s = df.spl.scatter("x", "y")
    assert s.n == 4 and s.n_dropped == 2
    assert "2 dropped for missing values" in s.text()


def test_scatter_flags_far_points(linear):
    df = linear.copy()
    df.loc[0, "y"] = 200
    s = df.spl.scatter("x", "y")
    assert 0 in s.apart.index
    assert "stands apart" in s.text()


def test_scatter_curve_and_rank_gap(rng):
    x = rng.uniform(0, 5, 300)
    df = pd.DataFrame({"x": x, "y": np.exp(2 * x) + rng.normal(0, 1, 300)})
    s = df.spl.scatter("x", "y")
    assert "curve fits better than a straight line, rising slowly at first, then faster" in s.text()
    assert "Rank correlation is clearly stronger" in s.text()


def test_scatter_with_two_arrays():
    s = spl.scatter([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
    assert s.name == "y vs x"


# ----- regression ----------------------------------------------------------------------

def test_regression_matches_statsmodels(linear):
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.stats.diagnostic import het_breuschpagan

    r = linear.spl.regression("x", "y")
    X = sm.add_constant(linear.x)
    ols = sm.OLS(linear.y, X).fit()
    assert r.slope == pytest.approx(ols.params["x"])
    assert r.intercept == pytest.approx(ols.params["const"])
    assert r.r2 == pytest.approx(ols.rsquared)
    assert r.slope_p == pytest.approx(ols.pvalues["x"], abs=1e-12)
    bp = het_breuschpagan(ols.resid, X)
    assert r.bp_p == pytest.approx(bp[1])
    cooks = ols.get_influence().cooks_distance[0]
    assert r.n_influential == int((cooks > 4 / len(linear)).sum())


def test_regression_detects_uneven_spread(rng):
    x = rng.uniform(1, 10, 500)
    y = 2 * x + rng.normal(0, 1, 500) * x
    r = spl.regression(pd.DataFrame({"x": x, "y": y}), "x", "y")
    assert "heteroscedastic" in r.text()
    assert "Residual spread grows" in r.text()


def test_regression_sentence(linear):
    r = linear.spl.regression("x", "y")
    assert "y is about" in r.text() and "plus" in r.text()
    assert "strong fit" in r.text()


# ----- correlation matrix --------------------------------------------------------------

def test_corr_matches_pandas_and_flags_multicollinearity(rng):
    a = rng.normal(size=500)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.1, 500), "c": rng.normal(size=500),
                       "const": 1.0, "label": ["x"] * 500})
    c = df.spl.corr()
    assert c.pair("a", "b") == pytest.approx(df["a"].corr(df["b"]))
    assert list(c.multicollinear[["a", "b"]].iloc[0]) == ["a", "b"]
    assert "const" in c.constant_left_out
    assert c.n_columns == 3


def test_corr_with_target(rng):
    x = rng.normal(size=300)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=300), "y": 2 * x + rng.normal(0, 0.5, 300)})
    c = df.spl.corr(target="y")
    assert c.with_target.index[0] == "x"
    assert "Strongest with y: x" in c.text()


def test_corr_spearman(rng):
    df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    c = df.spl.corr(method="spearman")
    assert c.pair("a", "b") == pytest.approx(stats.spearmanr(df.a, df.b)[0])


# ----- bar and pie ---------------------------------------------------------------------

def test_bar_counts_and_labels_keep_case():
    s = pd.Series(["usa"] * 6 + ["japan"] * 3 + ["Europe"] * 1, name="origin")
    b = s.spl.bar()
    assert b.text().startswith("Counts of origin, 3 categories.")
    assert "usa leads with 6, 60%." in b.text()
    assert "Usa" not in b.text()
    assert b.gap_to_second == 3


def test_bar_numeric_labels_are_prefixed():
    df = pd.DataFrame({"pclass": [1, 1, 2, 3, 3, 3]})
    b = df.spl.bar("pclass")
    assert "pclass 3 leads" in b.text()


def test_bar_mean_has_no_shares():
    df = pd.DataFrame({"g": list("aabb"), "v": [1.0, 3.0, 10.0, 20.0]})
    b = df.spl.bar("g", values="v", agg="mean")
    assert "Mean of v by g" in b.text()
    assert "%" not in b.text()
    assert b.values_by_category == {"b": 15.0, "a": 2.0}


def test_bar_ties():
    b = spl.bar({"a": 5, "b": 5, "c": 1})
    assert "a and b tie for the lead at 5." in b.text()


def test_bar_from_series_of_values():
    s = pd.Series({"north": 120.0, "south": 80.0}, name="sales")
    b = spl.bar(s)
    assert "north leads with 120" in b.text()


def test_pie_shares_and_two_smallest():
    p = spl.pie({"A": 40, "B": 25, "C": 20, "D": 15})
    assert "A at 40%, B at 25%, C at 20% and D at 15%." in p.text()
    assert "The two smallest, C and D, together make 35%." in p.text()
    assert sum(p.shares.values()) == pytest.approx(1.0)


def test_pie_refuses_means_and_negatives():
    df = pd.DataFrame({"g": list("ab"), "v": [1.0, 2.0]})
    with pytest.raises(ValueError, match="parts of a whole"):
        df.spl.pie("g", values="v", agg="mean")
    with pytest.raises(ValueError, match="zero or more"):
        spl.pie({"a": 1, "b": -1})
