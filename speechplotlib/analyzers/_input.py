"""Bring user input into a clean numeric Series and record what was dropped."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import speech as sp
from ..errors import SpeechKeyError


@dataclass
class NumericInput:
    values: np.ndarray  # finite values only, original order
    series: pd.Series  # finite values with the original index
    name: str
    n_total: int
    n_missing: int  # NaN, None and infinite
    n_infinite: int
    frame: pd.DataFrame | None

    @property
    def n(self) -> int:
        return len(self.values)

    def missing_phrase(self) -> str:
        if self.n_missing == 0:
            return "none missing"
        text = f"{sp.integer(self.n_missing)} missing, {sp.pct(self.n_missing / self.n_total)}"
        if self.n_infinite:
            text += f", including {sp.integer(self.n_infinite)} infinite"
        return text


def _pick_column(data: pd.DataFrame, column):
    if column is None:
        if data.shape[1] == 1:
            return data.columns[0]
        cols = ", ".join(map(str, data.columns[:10]))
        more = "" if data.shape[1] <= 10 else f" and {data.shape[1] - 10} more"
        raise ValueError(f"Pass the column to describe. This DataFrame has {data.shape[1]} columns: {cols}{more}.")
    if column not in data.columns:
        raise SpeechKeyError(f"No column named {column!r}.")
    return column


def numeric(data, column=None, name: str | None = None) -> NumericInput:
    frame = None
    if isinstance(data, pd.DataFrame):
        column = _pick_column(data, column)
        s = data[column]
        frame = data
    elif isinstance(data, pd.Series):
        s = data
    else:
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = arr.ravel()
        s = pd.Series(arr)
    label = name or (str(s.name) if s.name is not None else "values")

    if pd.api.types.is_bool_dtype(s):
        s = s.astype(float)
    if not pd.api.types.is_numeric_dtype(s):
        converted = pd.to_numeric(s, errors="coerce")
        if converted.notna().sum() < s.notna().sum():
            raise TypeError(
                f"{label} is not numeric. It holds text or categories; "
                "describe it with bar or pie instead."
            )
        s = converted
    s = s.astype(float)
    n_total = len(s)
    infinite = np.isinf(s.to_numpy())
    n_inf = int(infinite.sum())
    clean = s[~infinite].dropna()
    return NumericInput(
        values=clean.to_numpy(),
        series=clean,
        name=label,
        n_total=n_total,
        n_missing=n_total - len(clean),
        n_infinite=n_inf,
        frame=frame,
    )


def frame_and_group(data, column, by):
    """Return (frame, value column, group column) for grouped charts."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Grouping with by= needs a DataFrame and a column name.")
    column = _pick_column(data, column)
    if by not in data.columns:
        raise SpeechKeyError(f"No column named {by!r} to group by.")
    return data, column, by
