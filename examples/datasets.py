"""Load the example datasets in the repo's datasets folder by name.

    from datasets import load
    penguins = load("penguins")

Sources and licences are in datasets/README.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "datasets"
NAMES = ("penguins", "mpg", "iris", "diamonds", "flights")


def load(name: str) -> pd.DataFrame:
    """Return one dataset as a DataFrame: penguins, mpg, iris, diamonds or flights.

    flights gets an extra column, date, made from its year and month.
    """
    if name not in NAMES:
        raise ValueError(f"No dataset called {name!r}. Available: {', '.join(NAMES)}.")
    path = DATA / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. It comes with the repository; download or clone it again.")
    df = pd.read_csv(path)
    if name == "flights":
        df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"], format="%Y-%B")
    return df
