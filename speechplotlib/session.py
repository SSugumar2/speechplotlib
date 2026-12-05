"""The session store: every result made in this Python session, by name."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from .errors import SpeechKeyError


class Session:
    """Keeps results in the order they were made. The newest result with a name wins."""

    def __init__(self) -> None:
        self._results: "OrderedDict[str, object]" = OrderedDict()
        self._history: list = []

    @staticmethod
    def key(result) -> str:
        return f"{result.kind}:{result.name}"

    def add(self, result) -> None:
        k = self.key(result)
        self._results.pop(k, None)
        self._results[k] = result
        self._history.append(result)

    def list(self) -> list[str]:
        """Names of saved results, oldest first, for example ``"hist:price"``."""
        return list(self._results)

    def get(self, name: str):
        """Bring back a saved result by name, for example ``spl.get("hist:price")``."""
        if name in self._results:
            return self._results[name]
        matches = [k for k in self._results if k.split(":", 1)[-1] == name]
        if len(matches) == 1:
            return self._results[matches[0]]
        if matches:
            raise SpeechKeyError(f"{name!r} matches several results: {', '.join(matches)}")
        raise SpeechKeyError(f"No result named {name!r}. Saved: {', '.join(self._results) or 'none'}")

    @property
    def last(self):
        """The most recent result, or None."""
        return self._history[-1] if self._history else None

    def clear(self) -> None:
        self._results.clear()
        self._history.clear()

    def save(self, path: str | Path, level: str = "standard") -> Path:
        """Write every saved description to one plain-text Markdown file."""
        path = Path(path)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        parts = [f"# speechplotlib session notes\n\nSaved {stamp}.\n"]
        for k, res in self._results.items():
            parts.append(f"## {res.title}\n\n{res.text(level)}\n")
        path.write_text("\n".join(parts), encoding="utf-8")
        return path

    def __len__(self) -> int:
        return len(self._results)

    def __repr__(self) -> str:
        names = self.list()
        if not names:
            return "Session: no results yet."
        return f"Session: {len(names)} results. " + ", ".join(names) + "."


session = Session()
