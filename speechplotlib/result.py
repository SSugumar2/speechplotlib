"""The object every speechplotlib call returns.

A ``Result`` holds three things:

* ``facts``: every computed number, also reachable as attributes (``h.skewness``).
* ``lines``: the description, as sentences tagged with the level they belong to.
* extras such as ``outliers`` or ``bins`` for follow-up questions.

Displaying a result reads its description. In Jupyter it is printed once when
the call runs; typing the variable again later reads it again.
"""

from __future__ import annotations

import sys
from typing import Any, Callable

from .config import LEVELS, config

_LEVEL_RANK = {name: i for i, name in enumerate(LEVELS)}

_seen_kinds: set[str] = set()


def _in_ipython() -> bool:
    try:
        from IPython import get_ipython  # type: ignore
    except Exception:
        return False
    return get_ipython() is not None


def _execution_count():
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        return getattr(ip, "execution_count", None) if ip is not None else None
    except Exception:
        return None


def _plain_prompt() -> bool:
    return hasattr(sys, "ps1") and not _in_ipython()


class Result:
    """A described chart. See ``detail()``, ``explain()``, ``advice()`` and ``values()``."""

    def __init__(
        self,
        kind: str,
        name: str,
        facts: dict[str, Any],
        lines: list[tuple[str, str]],
        *,
        title: str | None = None,
        glossary: dict[str, str] | None = None,
        advice: list[str] | None = None,
        extras: dict[str, Any] | None = None,
        level: str | None = None,
    ) -> None:
        self.kind = kind
        self.name = name
        self.title = title or f"{kind} of {name}"
        self.facts = dict(facts)
        self.lines = list(lines)
        self._glossary = glossary or {}
        self._advice = advice or []
        self._extras = extras or {}
        self.level = config.check_level(level)
        self.figure = None
        self._announced_at = None
        self._hint = None
        # The tip is given once per session, on the first result.
        if config.hints and not _seen_kinds:
            _seen_kinds.add(kind)
            self._hint = (
                "Tip: .detail() for more, .explain() for terms, .advice() for next steps, "
                ".values() for every number."
            )

    # ----- text -----------------------------------------------------------
    def text(self, level: str | None = None) -> str:
        """The description at ``level`` ("brief", "standard" or "full")."""
        level = config.check_level(level or self.level)
        rank = _LEVEL_RANK[level]
        body = " ".join(s for lv, s in self.lines if _LEVEL_RANK[lv] <= rank)
        return body

    def detail(self) -> "Spoken":
        """The standard-level description."""
        return Spoken(self.text("standard"))

    def full(self) -> "Spoken":
        """Everything computed, in words."""
        return Spoken(self.text("full"))

    def explain(self, term: str | None = None) -> "Spoken":
        """What a term means and which bands were used. Call with no term to list the terms."""
        if not self._glossary:
            return Spoken("No terms to explain for this result.")
        if term is None:
            terms = ", ".join(sorted(self._glossary))
            return Spoken(f"Terms for this result: {terms}. Call explain with one of them.")
        key = term.lower().strip()
        if key not in self._glossary:
            terms = ", ".join(sorted(self._glossary))
            return Spoken(f"No entry for {term}. Terms for this result: {terms}.")
        return Spoken(self._glossary[key])

    def advice(self) -> "Spoken":
        """Suggested next steps, kept apart from the facts."""
        if not self._advice:
            return Spoken("No suggestions for this result.")
        return Spoken(" ".join(self._advice))

    def values(self) -> dict[str, Any]:
        """Every computed number, as a plain dict."""
        return dict(self.facts)

    # ----- attribute access ---------------------------------------------
    def __getattr__(self, item: str):
        if item.startswith("_"):
            raise AttributeError(item)
        facts = self.__dict__.get("facts", {})
        if item in facts:
            return facts[item]
        extras = self.__dict__.get("_extras", {})
        if item in extras:
            return extras[item]
        raise AttributeError(
            f"{item!r} is not part of this result. Available: "
            + ", ".join(sorted(list(facts) + list(extras)))
        )

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.facts) | set(self._extras))

    # ----- display ------------------------------------------------------
    def _spoken(self) -> str:
        out = self.text()
        if self._hint:
            out += "\n" + self._hint
        return out

    def __str__(self) -> str:
        return self.text()

    def __repr__(self) -> str:
        return self._spoken()

    def _announce(self) -> None:
        mode = config.autoprint
        if mode is False:
            return
        if mode == "auto" and _plain_prompt():
            return  # the prompt shows the repr itself
        print(self._spoken())
        self._hint = None
        self._announced_at = _execution_count()

    def _ipython_display_(self):
        # Skip the automatic display in the same cell that already printed the result.
        if self._announced_at is not None and self._announced_at == _execution_count():
            return
        print(self._spoken())
        self._hint = None


class Spoken(str):
    """A string that displays as plain text without quotes."""

    def __repr__(self) -> str:
        return str(self)

    def _ipython_display_(self):
        print(str(self))


def build(
    kind: str,
    name: str,
    facts: dict,
    lines: list[tuple[str, str]],
    *,
    register: bool = True,
    announce: bool = True,
    **kwargs,
) -> Result:
    """Create a result, store it in the session and print it."""
    from .session import session

    res = Result(kind, name, facts, lines, **kwargs)
    if register:
        session.add(res)
    if announce:
        res._announce()
    return res


def reset_hints() -> None:
    _seen_kinds.clear()


Line = tuple[str, str]
Renderer = Callable[..., list[Line]]
