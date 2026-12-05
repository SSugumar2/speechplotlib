"""Dataset overview: what a sighted analyst gets from a glance at a profile report."""

from __future__ import annotations

import pandas as pd

from .. import rules
from .. import speech as sp
from ..config import config
from ..result import build
from ..errors import SpeechKeyError


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "true-false"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "text or category"


def _id_like(s: pd.Series, n_rows: int) -> bool:
    non_null = s.dropna()
    if len(non_null) < 20:
        return False
    ratio = non_null.nunique() / len(non_null)
    if ratio < config.thresholds["id_unique_ratio"]:
        return False
    if pd.api.types.is_integer_dtype(s):
        span = non_null.max() - non_null.min() + 1
        return bool(non_null.is_monotonic_increasing or span <= 1.1 * len(non_null))
    return _kind(s) == "text or category"


def overview(df: pd.DataFrame, *, target=None, level=None):
    """Describe a whole DataFrame: size, column types, missing values, duplicates and odd columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("overview needs a pandas DataFrame.")
    t = config.thresholds
    n_rows, n_cols = df.shape
    rows = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        try:
            unique = int(s.nunique(dropna=True))
        except TypeError:  # unhashable values such as lists
            unique = int(s.astype(str).nunique(dropna=True))
        non_null = n_rows - missing
        top_share = float(s.value_counts(dropna=True).iloc[0] / non_null) if non_null and unique else float("nan")
        rows.append({"column": str(col), "dtype": str(s.dtype), "kind": _kind(s), "missing": missing,
                     "missing_share": missing / n_rows if n_rows else 0.0, "unique": unique,
                     "top_share": top_share, "id_like": _id_like(s, n_rows)})
    cols = pd.DataFrame(rows).set_index("column")

    kinds = cols["kind"].value_counts()
    missing = cols[cols["missing"] > 0].sort_values("missing_share", ascending=False)
    try:
        dup_mask = df.duplicated()
    except TypeError:
        dup_mask = df.astype(str).duplicated()
    n_dup = int(dup_mask.sum())
    constant = list(cols.index[cols["unique"] <= 1])
    near_constant = list(cols.index[(cols["unique"] > 1) & (cols["top_share"] >= t["near_constant_share"])])
    id_like = list(cols.index[cols["id_like"]])
    high_card = list(cols.index[(cols["kind"] == "text or category") & (cols["unique"] > t["high_cardinality"]) & ~cols["id_like"]])
    total_missing = float(cols["missing"].sum() / (n_rows * n_cols)) if n_rows and n_cols else 0.0

    order = ["numeric", "text or category", "true-false", "date"]
    kind_text = sp.join([f"{sp.integer(kinds[k])} {k}" for k in order if k in kinds])
    L = [("brief", f"Dataset: {sp.plural(n_rows, 'row')}, {sp.plural(n_cols, 'column')}: {kind_text}.")]
    if missing.empty:
        L.append(("brief", "No missing values."))
    else:
        named = sp.capped([f"{c} {sp.pct(r['missing_share'])}" for c, r in missing.iterrows()], where=".columns")
        L.append(("brief", f"{sp.plural(len(missing), 'column')} {'has' if len(missing) == 1 else 'have'} missing values; most missing: {named}."))
    L.append(("brief", "No duplicate rows." if n_dup == 0 else f"{sp.plural(n_dup, 'duplicate row')}, {sp.pct(n_dup / n_rows)}."))
    if id_like:
        L.append(("brief", f"Identifier-like: {sp.capped(id_like)}."))
    if constant:
        L.append(("brief", f"Constant: {sp.capped(constant)}."))
    if near_constant:
        L.append(("brief", f"Nearly constant, one value in {sp.pct(t['near_constant_share'])} or more of rows: {sp.capped(near_constant)}."))

    facts = {"n_rows": n_rows, "n_columns": n_cols, "n_duplicates": n_dup, "missing_cell_share": total_missing,
             "columns_with_missing": list(missing.index), "constant": constant, "near_constant": near_constant,
             "id_like": id_like, "high_cardinality": high_card,
             **{f"n_{k.replace(' ', '_').replace('-', '_')}": int(kinds.get(k, 0)) for k in order}}

    advice = []
    if target is not None:
        if target not in df.columns:
            raise SpeechKeyError(f"No column named {target!r} for target.")
        ts = df[target].dropna()
        if _kind(df[target]) == "numeric" and ts.nunique() > t["max_target_classes"]:
            skew = float(ts.skew())
            L.append(("brief", f"Target {target}: numeric, {rules.skew_words(skew)}, skewness {sp.num(skew)}."))
            facts["target_skewness"] = skew
        else:
            shares = ts.value_counts(normalize=True)
            band = rules.balance_band(float(shares.min()))
            parts = sp.capped([f"{k} at {sp.pct(v)}" for k, v in shares.items()], where=".target_shares")
            L.append(("brief", f"Target {target}: {sp.plural(len(shares), 'class', 'classes')}, {parts}; {band}."))
            facts["target_shares"] = {str(k): float(v) for k, v in shares.items()}
            facts["target_balance"] = band
            if band != "balanced":
                advice.append(f"The target is {band}: use a stratified split, class weights or resampling, and judge the model "
                              "with precision, recall or F1 rather than accuracy alone.")

    for k in order:
        names = list(cols.index[cols["kind"] == k])
        if names:
            L.append(("standard", f"{k.capitalize()} columns: {sp.capped(names, where='.columns', limit=10)}."))
    if high_card:
        L.append(("standard", f"High cardinality, more than {t['high_cardinality']} categories: {sp.capped(high_card)}."))
    if not missing.empty:
        L.append(("standard", f"{sp.pct(total_missing)} of all cells are missing."))
    for c, r in cols.iterrows():
        L.append(("full", f"{c}: {r['kind']}, {sp.integer(r['missing'])} missing, {sp.plural(r['unique'], 'unique value')}."))

    for c, r in missing.iterrows():
        band = rules.missing_band(r["missing_share"])
        if band == "high":
            advice.append(f"{c} is {sp.pct(r['missing_share'])} missing: consider dropping it or keeping only a missing-or-not flag.")
    moderate = [c for c, r in missing.iterrows() if rules.missing_band(r["missing_share"]) == "moderate"]
    if moderate:
        advice.append(f"Moderate missing values in {sp.join(moderate)}: impute, and add a column marking which rows were missing.")
    if id_like:
        advice.append(f"Drop identifier-like columns before modelling: {sp.join(id_like)}.")
    if constant:
        advice.append(f"Drop constant columns; they carry no information: {sp.join(constant)}.")
    if n_dup:
        advice.append(f"Check the {sp.plural(n_dup, 'duplicate row')}; drop them if they are repeated records, not real repeats.")
    if high_card:
        advice.append(f"For high-cardinality columns such as {sp.join(high_card[:3])}, prefer frequency or target encoding over one-hot encoding.")

    gloss = {
        "identifier-like": (
            f"A column is identifier-like when at least {sp.pct(t['id_unique_ratio'])} of its values are unique and it is text, "
            "or whole numbers that count up or fill a range, such as a row ID. It names rows rather than describing them."),
        "nearly constant": (
            f"A column is nearly constant when one value fills {sp.pct(t['near_constant_share'])} or more of its non-missing rows."),
        "high cardinality": (f"A text or category column with more than {t['high_cardinality']} distinct values."),
        "duplicate rows": "Rows identical to an earlier row in every column.",
        "missing values": (
            f"Bands used per column: below {sp.pct(t['missing']['low'])} low, up to {sp.pct(t['missing']['high'])} moderate, above that high."),
    }
    if target is not None:
        gloss["class balance"] = (
            f"Balance is judged by the smallest class: below {sp.pct(t['imbalance'])} imbalanced, "
            f"below {sp.pct(t['severe_imbalance'])} severely imbalanced.")

    return build("overview", "dataset", facts, L, title="Dataset overview", level=level, glossary=gloss,
                 advice=advice or ["Nothing in the overview needs fixing."],
                 extras={"columns": cols, "duplicates": df[dup_mask]})
