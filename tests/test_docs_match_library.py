"""The README and the docs must say exactly what the library says today."""

import sys
from pathlib import Path

import pandas as pd
import pytest

import speechplotlib as spl  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


def test_datasets_are_present():
    for name in ["penguins", "mpg", "iris", "diamonds", "flights"]:
        assert (DATA / f"{name}.csv").exists(), name


def test_readme_example_is_current():
    h = pd.read_csv(DATA / "diamonds.csv").spl.hist("price")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert h.text("brief") in readme


def test_docs_are_current():
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(ROOT / "docs_src"))
    import build_docs

    stale = build_docs.main(check_only=True)
    assert stale == [], f"These docs no longer match the library; run python docs_src/build_docs.py: {stale}"
