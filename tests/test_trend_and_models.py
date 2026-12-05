import numpy as np
import pandas as pd
import pytest
from scipy import stats

import speechplotlib as spl
from speechplotlib.analyzers.model import kneedle


def monthly(rng, years=8, trend=1.0, season=10.0, noise=1.0):
    n = years * 12
    dates = pd.date_range("2015-01-01", periods=n, freq="MS")
    month = dates.month.to_numpy()
    seasonal = season * np.sin((month - 4) / 12 * 2 * np.pi)  # highest around July
    y = 100 + trend * np.arange(n) + seasonal + rng.normal(0, noise, n)
    return pd.DataFrame({"date": dates, "sales": y})


# ----- line ----------------------------------------------------------------------------

def test_line_trend_and_seasonality(rng):
    df = monthly(rng)
    l = df.spl.line("sales", x="date")
    assert l.frequency == "monthly"
    assert l.trend == "rising"
    assert l.seasonal
    assert "Yearly seasonality: highest in July" in l.text() or "highest in June" in l.text()
    tau, p = stats.kendalltau(np.arange(len(df)), df.sales)
    assert l.mann_kendall_tau == pytest.approx(tau)
    assert l.sens_slope == pytest.approx(stats.theilslopes(df.sales, np.arange(len(df)))[0])


def test_line_noise_has_no_trend_or_season(rng):
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=96, freq="MS"), "v": rng.normal(50, 5, 96)})
    l = df.spl.line("v", x="date")
    assert l.trend == "no clear"
    assert not l.seasonal
    assert "No clear trend" in l.text()


def test_line_catches_a_real_spike_but_not_seasonal_peaks(rng):
    df = monthly(rng, noise=0.5)
    assert df.spl.line("sales", x="date").n_unusual == 0
    df.loc[50, "sales"] += 40
    l = df.spl.line("sales", x="date")
    assert l.n_unusual >= 1
    assert df.loc[50, "date"] in set(l.unusual["date"])


def test_line_growth_per_year():
    dates = pd.date_range("2000-01-01", periods=11, freq="YS")
    df = pd.DataFrame({"d": dates, "v": 100 * 1.1 ** np.arange(11)})
    l = df.spl.line("v", x="d")
    assert l.growth == pytest.approx(0.1, abs=0.002)
    assert "10% a year" in l.text()


def test_line_without_dates_uses_order():
    l = spl.line(pd.Series([1, 3, 2, 5, 4, 6, 8, 7, 9, 10], name="score"))
    assert l.trend == "rising"
    assert "row order" in l.advice()


# ----- elbow ---------------------------------------------------------------------------

def test_kneedle_known_curve():
    assert kneedle([1, 2, 3, 4, 5, 6], [100, 50, 15, 12, 10, 9]) == 2  # k = 3


def test_elbow_clear():
    e = spl.elbow(inertias=[100, 50, 15, 12, 10, 9], k=range(1, 7))
    assert e.elbow_k == 3 and e.elbow_candidates == [3]
    assert "Elbow at k 3" in e.text()
    assert e.drops[0] == pytest.approx(50)


def test_elbow_near_tie_is_said():
    # Iris k-means inertias: k 2 and k 3 score almost the same.
    e = spl.elbow(inertias=[681.4, 152.3, 78.9, 57.3, 46.5, 39.0, 34.4, 30.1, 28.4, 26.0], k=range(1, 11))
    assert e.elbow_candidates == [2, 3]
    assert "not clear-cut: k 2 or 3" in e.text()


def test_elbow_with_data(rng):
    pytest.importorskip("sklearn")
    centres = [(0, 0), (10, 10), (0, 10), (10, 0)]
    X = np.vstack([rng.normal(c, 0.5, (100, 2)) for c in centres])
    e = spl.elbow(X, k=range(1, 9))
    assert e.elbow_k == 4 and e.elbow_candidates == [4]


# ----- PCA -----------------------------------------------------------------------------

def test_pca_reach_counts():
    p = spl.pca(explained=[0.5, 0.25, 0.1, 0.05, 0.05, 0.05])
    assert p.components_for == {"80%": 3, "90%": 4, "95%": 5}
    assert "First component explains 50%, first two 75%" in p.text()


def test_pca_from_sklearn(rng):
    pytest.importorskip("sklearn")
    from sklearn.decomposition import PCA

    X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
    model = PCA().fit(X)
    p = spl.pca(model)
    assert p.explained == pytest.approx(model.explained_variance_ratio_.tolist())


# ----- feature importance ----------------------------------------------------------------

def test_importance_from_values():
    imp = spl.importance(values={"a": 0.5, "b": 0.3, "c": 0.15, "d": 0.045, "e": 0.005})
    assert imp.top == ["a", "b", "c"]
    assert imp.features_for_80pct == 2
    assert imp.near_zero == ["e"]


def test_importance_from_models(rng):
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"strong": rng.normal(size=300), "noise": rng.normal(size=300)})
    y = 3 * X["strong"] + rng.normal(0, 0.1, 300)
    rf = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
    assert spl.importance(rf).top[0] == "strong"
    lin = LinearRegression().fit(X, -y)
    c = spl.importance(lin)
    assert c.source == "coefficient"
    assert "strong minus" in c.text()


# ----- ROC -----------------------------------------------------------------------------

def test_roc_matches_sklearn(rng):
    pytest.importorskip("sklearn")
    from sklearn.metrics import roc_auc_score, roc_curve

    y = rng.integers(0, 2, 400)
    score = y * 0.8 + rng.normal(0, 0.6, 400)
    score[:20] = np.round(score[:20], 1)  # some ties
    r = spl.roc(y, score)
    assert r.auc == pytest.approx(roc_auc_score(y, score))
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    assert r.curve["fpr"].to_numpy() == pytest.approx(fpr)
    assert r.curve["tpr"].to_numpy() == pytest.approx(tpr)


def test_roc_reversed_scores(rng):
    y = rng.integers(0, 2, 200)
    r = spl.roc(y, -y + rng.normal(0, 0.1, 200))
    assert r.auc < 0.5
    assert "Below chance" in r.text()


def test_roc_needs_two_classes():
    with pytest.raises(ValueError, match="exactly two classes"):
        spl.roc([0, 1, 2], [0.1, 0.5, 0.9])


# ----- residuals -----------------------------------------------------------------------

def test_residuals_match_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson

    pred = rng.uniform(1, 10, 300)
    actual = pred + rng.normal(0, 1, 300) * pred
    r = spl.residuals(actual, pred)
    e = actual - pred
    bp = het_breuschpagan(e, sm.add_constant(pred))
    assert r.bp_p == pytest.approx(bp[1])
    assert r.durbin_watson == pytest.approx(durbin_watson(e))
    z = (pred - pred.mean()) / pred.std()
    ols = sm.OLS(e, np.column_stack([np.ones(300), z, z ** 2])).fit()
    assert r.curve_p == pytest.approx(ols.pvalues[2])
    assert "heteroscedastic" in r.text()


def test_residuals_bias_and_curve(rng):
    pred = rng.uniform(-3, 3, 300)
    actual = pred + pred ** 2 + rng.normal(0, 0.2, 300)
    r = spl.residuals(actual, pred)
    assert "Not centred on zero" in r.text()
    assert "Residuals curve" in r.text()


def test_residuals_clean_model(rng):
    pred = rng.uniform(0, 10, 300)
    r = spl.residuals(pred + rng.normal(0, 1, 300), pred)
    assert "Centred on zero" in r.text()
    assert "No curve left" in r.text()


# ----- drawings ------------------------------------------------------------------------

def test_every_new_chart_draws(rng):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = monthly(rng)
    df["x2"] = rng.normal(size=len(df))
    df["cat"] = ["a", "b", "c"] * (len(df) // 3)
    out = [
        df.spl.scatter("x2", "sales", plot=True), df.spl.regression("x2", "sales", plot=True),
        df.spl.corr(plot=True), df.spl.bar("cat", plot=True), df.spl.pie("cat", plot=True),
        df.spl.line("sales", x="date", plot=True),
        spl.elbow(inertias=[10, 5, 3, 2.5, 2.2], k=range(1, 6), plot=True),
        spl.pca(explained=[0.6, 0.3, 0.1], plot=True),
        spl.importance(values={"a": 0.6, "b": 0.4}, plot=True),
        spl.roc([0, 1, 0, 1, 1, 0], [0.1, 0.8, 0.3, 0.6, 0.9, 0.2], plot=True),
        spl.residuals([1, 2, 3, 4, 5], [1.1, 1.9, 3.2, 3.8, 5.1], plot=True),
    ]
    for r in out:
        assert r.figure is not None, r.kind
    plt.close("all")
