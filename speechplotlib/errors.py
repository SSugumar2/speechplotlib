"""Exceptions with messages that read cleanly aloud."""


class SpeechKeyError(KeyError):
    """A KeyError whose message prints without the quote marks Python's KeyError adds."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""
