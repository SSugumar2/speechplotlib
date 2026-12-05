import numpy as np
import pandas as pd

import speechplotlib as spl


def make_df():
    n = 200
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "id": np.arange(1, n + 1),
        "age": np.where(rng.uniform(size=n) < 0.1, np.nan, rng.normal(40, 10, n)),
        "city": rng.choice(["Chennai", "Bengaluru", "Delhi"], n),
        "mostly_empty": np.where(rng.uniform(size=n) < 0.8, np.nan, 1.0),
        "flag": ["yes"] * n,
        "almost": ["a"] * 197 + ["b"] * 3,
        "label": rng.choice([0, 1], n, p=[0.92, 0.08]),
    })


def test_overview_finds_problems():
    df = make_df()
    o = df.spl.overview(target="label")
    assert o.n_rows == 200 and o.n_columns == 7
    assert o.id_like == ["id"]
    assert o.constant == ["mostly_empty", "flag"]  # one distinct value once missing values are set aside
    assert o.near_constant == ["almost"]
    assert o.columns_with_missing[0] == "mostly_empty"
    assert o.target_balance == "imbalanced"
    text = o.text()
    assert "Identifier-like: id" in text
    assert "imbalanced" in text
    advice = o.advice()
    assert "stratified" in advice and "Drop identifier-like" in advice


def test_duplicates_counted():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    o = spl.overview(df)
    assert o.n_duplicates == 1
    assert len(o.duplicates) == 1


def test_clean_dataset():
    df = pd.DataFrame({"a": [1.5, 2.5, 3.5], "b": ["x", "y", "z"]})
    o = spl.overview(df)
    assert "No missing values" in o.text()
    assert "No duplicate rows" in o.text()
